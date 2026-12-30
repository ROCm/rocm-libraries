################################################################################
#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

from .ExecutionPolicy import isStreamKSpatialCluster, isPersistent, isPersistentDataParallel, isStreamK, hasStaticAssignment, hasDynamicAssignment, hasHybridAssignment
from .CostModel import CostModel
from .CustomKernels import magicSizeSemantic
from .AsmMemoryHelpers import isTensorLoadNoopAtomic, tensorLoadNoopAtomic
from rocisa import rocIsa, countInstruction, countGlobalRead, \
            countLocalRead, countLocalWrite, countWeightedLocalRead, countWeightedLocalWrite, countMFMA, getMFMAs
from .ir import SBitcmp1B32
from .ir import SAndB64, SAndSaveExecB32, SAndSaveExecB64, SOrSaveExecB32, \
  SOrSaveExecB64, VCmpXEqU32, VCmpXGeU32, VCmpXGtU32, VCmpXInstruction, VCmpXLeU32, \
  VCmpXLtI32, VCmpXLtU32, VCmpXNeU16, VCmpXNeU32

from rocisa.code import Module, TextBlock, StructuredModule, KernelBody, RegSet, Label
from rocisa.container import RegisterContainer, RegName, replaceHolder, HWRegContainer, VCC, MemTokenData, sgpr, vgpr
from rocisa.label import LabelManager
from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from .ir import BranchInstruction, BufferLoadB128, BufferLoadB192, BufferLoadB32, BufferLoadB64, BufferLoadB96, \
  BufferLoadD16B16, BufferLoadD16U8, DSLoad2B32, DSLoad2B64, DSLoadB128, \
  DSLoadB32, DSLoadB64, DSLoadB192, DSStoreB192, DSLoadB64TrB16, DSLoadB128TrB16, \
  DSLoadB64TrB8, DSLoadB64TrB4, DSLoadB96TrB6, DSLoadInstruction, DSLoadU16, \
  DSLoadU8, DSStore2B32, DSStore2B64, DSStoreB128, DSStoreB16, DSStoreB96, DSStoreB256, \
  DSStoreB32, DSStoreB64, DSStoreB8, DSStoreInstruction, FlatLoadB128, FlatLoadB192, FlatLoadB32, \
  FlatLoadB64, GlobalLoadB128, GlobalLoadB192, GlobalLoadB32, \
  GlobalLoadB64, GlobalLoadB96, GlobalLoadD16B16, GlobalLoadD16U8, \
  GlobalStoreB128, GlobalStoreB32, GlobalStoreB64, Instruction, MacroInstruction, \
  MFMAInstruction, MXMFMAInstruction, SAddU32, SAndB32, SBarrier, SBranch, SCBranchSCC0, SCBranchSCC1, SCBranchVCCNZ, SCmpEQU32, SCmpEQU64, SCmpGeU32, SCmpLeU32, \
  SMovMask, SAndMask, SCMovMask, SAndSaveExecMask, SOrSaveExecMask, \
  SCSelectB32, SLShiftLeftB32, SLShiftRightB32, SMFMAInstruction, SMovB32, SMovB64, SNop, SEndpgm, SOrB32, SSetPrior, SSetRegIMM32B32, SSubU32, SWaitCnt, SWaitAlu, \
  SLongBranchPositive, VMixMacF32, VMovB32, VAndB32, VCmpEQU32, VCndMaskB32, VMovB64, VNop, VReadfirstlaneB32, TensorLoadToLds, TensorStoreFromLds, SCMovB32, SCMovB64, t16
from .ir import sched_is_mfma, sched_is_smfma, sched_is_mxmfma, sched_is_tensor_load_to_lds
from .ir import sched_is_ds_load, sched_is_ds_load_b128, sched_is_ds_store, sched_is_waitcnt, sched_is_barrier
from .ir import sched_is_nop, sched_is_instruction, sched_is_module, sched_is_register_container
from .ir import sched_rocisa_view, sched_src_regs
from .ir import logical_region, maybe_logical_leaf
from .ir import SSchedulingFence
from .ir import set_active_version as _set_active_ir_version
from .ir import set_active_arch_name as _set_active_ir_arch_name
from .ir import set_kernel_logical_disabled as _set_kernel_logical_disabled
from rocisa.register import RegisterPool
from rocisa.enum import RegisterType, HighBitSel

from .KernelWriterModules import *
from .KernelWriterModules import workgroupBarrier

from .Component import Component, LraTileProperties
from .Components.SwizzledTdmLayout import SwizzledTdmGeometry
from .Components.Signature import UserArgumentsInfo
from .Components.PersistentLoop import PersistentKernelState
from .Components.StreamK import StreamKKernelState
from .Components.CustomSchedule import customMainLoopSchedule
from .Components.ClusterLoad import ClusterLoadTDM
from .Components.TDMFuse import (tdmFusedGroups, tdmGroupWaveRanges, tdmGrouping,
                                 tdmLiveScales, tdmStashedMembers, TDM_GROUPING_DEFAULT)
from .Components.Subtile.Kernel import *
from .Components.Subtile.Kernel import (
    localReadDTLInitCommonSwapVgpr, lraTileAssignment, lraTileAssignmentScaleSwizzled)
from .Components.Subtile.SubtileLdsLayout import applyLdsLayout
from .Components.Subtile.SubtileDTVEmit import initDtvOffsets
from .Components.Subtile.SubtileGREmit import (graTileAssignmentSplit, supportsDeferredBGRTileAssignment,
                                               supportsGRTileAssignmentSplit)
from .Components.Subtile.SubtileLdsBuffers import rotatesLdsBuffers, rotationSgprNames
from .Components.Subtile.SubtileLsu import emitLsuTileReduction, releaseLsuTileReduction, lsuEnabled
from .Components.Subtile.SubtileScaleEmit import (globalReadScaleSwizzledDTLInitCommonSgpr, graTileAssignmentScaleSwizzled,
                                                   isOddScaleDim, modTileDim, oddScaleSchemes)
from .Components.DecouplePGR import decouplePGRBlocks, decoupledSingleBuffered, dcpLdsSide, dcpLateFillIncrements
from .Components.DecouplePGR import tdmWaveIssueOrder, decoupledThickGateRelaxation, dcpThickGateFromTokenPasses, dcpThickGateUncoveredSites, dcpIsFillLabel, DCP_TENSORCNT_RE, DCP_THICK_GATE_TEXT, DCP_THICK_GATE_TOKENS
from .Components.TDMFuse import tdmWavePartition, tdmPairedSwapMask, tdmPairedSwapOwners
from .Components import TDMSplit as _tdm_split
from .Components.LoopModel.Emit import (
    loopModelDrainIter, loopModelPrologue, loopModelSteadyBlocks, loopModelSteadyIter)
from .Components.LoopModel.Program import (
    attachFrameContract, early_exit_label)
from .Components.LoopModel.Registers import loopModelRegBuffers, \
    loopModelRegisterLayout, loopModelValuRegs, operandValuPuVaVg
from .GirContract import girFrameApplies, finalizeGirContract, girNamesStorage
from .SolutionStructs import Solution, isPackedIndex
from .SolutionStructs.Problem import isFusedA2A
from .SolutionStructs.Utilities import getMiInputType, isSubtileIterateMode
from .SolutionStructs.segment_interleave import num_components as segNumComponents, \
  read_immediate_component_reach as segReadImmediateReach, b_rotate_mid_group as segBRotateMidGroup, \
  a_rotate_mid_group as segARotateMidGroup
from .SolutionStructs.mxs_interleave_extra import LOCAL_READ_SELECTION_TABLE
from .AsmMemoryInstruction import MemoryInstruction
from .Activation import ActivationModule
from .Common import printWarning, roundUp, print2, DebugConfig, DataDirection, \
  INDEX_CHARS, IsaVersion, log2, clusterEnabled, persistentSpatialCluster, \
  swizzleGeometry, isMxf4SubtilePath, isMxf8SubtilePath, isPow2
from .Common.GlobalParameters import globalParameters
from .Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar, scaleAlphaVectorMode
from .Common.Capabilities import archCapOverrides
from .Common.MxScaleLayout import mxFreePhase, mxFreeTile, mxHostScaleRowsPerGroup, mxsaRotateMidGroup, mxsaRotateSplit, mxsbRotateMidGroup, mxsbRotateSplit, splatFirst
from .Common.ValidParameters import resolveSwInstructionPrefetch, \
  parseStinkyTofuRegisterAllocation, SW_INSTRUCTION_PREFETCH_AUTO, \
  SW_INSTRUCTION_PREFETCH_ENTRY_WINDOW_BYTES
from .Common.LdsReadPlan import effective_lrvw_tile, effective_lrvw_unroll, \
  force_lrvw_tile_one
from .SolutionStructs.Naming import getKernelFileBase, getKernelNameMin
from .SgprHazards import insertSgprHazardWaits
from .Toolchain.Component import Assembler

import contextlib
import rocisa
import math
import abc
import sys
import os
import re
import time
import collections
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional,Tuple, Type
from math import ceil, prod


def _needsPreLoopLocalReadDrain(kernel, numItersPLR, preLoopLocalReadDrainEmitted):
  # CMS schedules the loop body independently of the prologue. Any effective
  # local prefetch therefore needs an explicit drain unless an earlier path
  # already emitted one; ForceUnrollSubIter does not change that dependency.
  return bool(numItersPLR and kernel["UseCustomMainLoopSchedule"]
              and not preLoopLocalReadDrainEmitted)


def _loopReadsFeedOwnTrip(kernel, numItersPLR):
  # Without local-read prefetch (numItersPLR == 0) every ds_load of a loop trip feeds the WMMAs
  # of that trip: there is no next trip's read to hide behind them. CMS prefetches half of the
  # reads before the loop even then, so it is left out.
  return not numItersPLR and not kernel["UseCustomMainLoopSchedule"]


def _commentText(textBlock):
  """The words of a block comment, without its /* */ or // framing."""
  lines = (line.strip().removeprefix("//").removeprefix("/*").removesuffix("*/").strip(" *")
           for line in str(textBlock).splitlines())
  return " ".join(line for line in lines if line)


def _blockCommentsOnInstructions(modules):
  """Move the block comments of `modules` onto the comment of the instruction after them.

  The prologue from setupNewTile on is scheduled by StinkyTofu, which re-emits its
  instructions and drops the block comments between them but keeps each instruction's
  comment. Setup moved into that region (deferSetupPastFirstTdm) keeps its headers and
  sub-headings this way. Headings after the last instruction (a block that emits no
  instruction, such as the TDM local write addresses) go on that last instruction.
  """
  pending, last = [], None
  for module in modules:
    module.setParent()
    for item in module.flatitems():
      if isinstance(item, TextBlock):
        text = _commentText(item)
        if text:
          pending.append(text)
        item.parent.removeItem(item)
      elif isinstance(item, Instruction):
        if pending:
          item.comment = "; ".join(pending + ([item.comment] if item.comment else []))
          pending = []
        last = item
  if pending and last is not None:
    last.comment = "; ".join(([last.comment] if last.comment else []) + pending)
  return modules


def noDsSpreadModule(body):
  # StinkyTofu's DsSpread does not pace a region whose ds_loads are all inside this module
  # (kNoDsSpreadGroupName); the credit queue alone does.
  noDsSpread = Module("noDsSpread")
  noDsSpread.add(body)
  return noDsSpread


def moveIntoNoDsSpread(module):
  # As noDsSpreadModule, but the module keeps its name and place: the StinkyTofu conversion
  # finds the unroll loop by its top-level Module("loopBody") (the loopWithPrefetch group).
  noDsSpread = Module("noDsSpread")
  for item in module.items():
    noDsSpread.add(item)
  module.setItems([])
  module.add(noDsSpread)


def subtileOverflowIsFatal(kernel):
  """Whether a register overflow of this kernel must be reported instead of dropping the kernel.

  A subtile kernel with PostLoopStoreInNll, DirectToVgprA, PrefetchGlobalRead 3 or PrefetchLocalRead
  >= 2 must exit (library builds) or raise (tuning) on a register overflow, not be emitted as an
  empty shell and silently dropped from a library.
  """
  return bool(kernel["UseSubtileImpl"]
              and (kernel["PostLoopStoreInNll"] or kernel["DirectToVgprA"] or kernel["PrefetchGlobalRead"] >= 3
                   or kernel["PrefetchLocalRead"] >= 2))


def clusterBarrierSplitWaveLoop(kernel):
  # InitCIterWmma clones every chain head and skips v_mov, so the wave-split
  # loop has to stay off or that clone cannot cover the accumulators.
  return bool(kernel.get("_HalfPLR", 0) and kernel.get("ClusterBarrier", False)
              and kernel.get("InitCIterWmma", 0) != 1)


def applyStinkyTofuOverrides(options, *overrideSets):
  """Apply the StinkyTofu module option overrides to options, later sets winning.

  A PrefetchLeadCycles > 0 replaces PrefetchLeadWmmas, so a set that gives PrefetchLeadWmmas
  without PrefetchLeadCycles also clears PrefetchLeadCycles: the explicit lead in WMMAs then
  takes effect instead of the lead KernelWriter computed in cycles.
  """
  for overrides in overrideSets:
    options.update(overrides)
    if "PrefetchLeadWmmas" in overrides and "PrefetchLeadCycles" not in overrides:
      options["PrefetchLeadCycles"] = 0
  return options


def duplicateLabels(module):
  """Names of the labels module defines more than once, in first-seen order."""
  seen, duplicates = set(), []
  for item in module.flatitems():
    if isinstance(item, Label):
      name = item.getLabelName()
      if name in seen and name not in duplicates:
        duplicates.append(name)
      seen.add(name)
  return duplicates


# Make const values immutable
@dataclass(frozen=True)
class ConstValues():
  initLdsValue:int  = 0xFFFFFFFF  # Value to use for LDS Init, if enabled
  initSgprValue:int = 0x0  # Value to use for Sgpr Init, if enabled
  initVgprValue:int = 0xFFFFFFFF  # Value to use for Vgpr Init, if enabled

  ldsOOB: int       = 0xF00000

@dataclass
class MatrixInfo:
  numVgprValu: int               = -1
  numVgprValuPack: int           = -1
  startVgprValu: int             = -1
  startVgprValuPack: int         = -1
  startVgprValuPackTemp: int     = -1

  numSgprStrides: int            = -1
  tileInfo: object = field(init=False)  # TileInfo for all tile types


@dataclass
class ABMatrixInfo(MatrixInfo):
  numVgprValuPerBlock: int       = -1
  numVgprG2L: int                = -1
  numVgprG2LAllocated: int       = -1
  numVgprG2LTailLoopAllocated: int= -1
  startVgprG2L: Optional[int]    = None
  numVgprLocalReadAddr:int       = -1
  startVgprLocalReadAddr: int    = -1
  startVgprLocalReadAddrOrig: int= -1
  numVgprLocalWriteAddr: int     = -1
  startVgprLocalWriteAddr: int   = -1
  numVgprLocalWriteAddrTailLoop: int= -1
  numVgprGlobalReadOffsets: int  = -1
  startVgprGlobalReadOffset: int = -1
  numVgprLocalReadSwapAddr: int  = -1
  startVgprLocalReadSwapAddr: int= -1
  numVgprLocalWriteSwapAddr: int  = -1
  startVgprLocalWriteSwapAddr: int= -1
  numSgprGlobalReadIncs: int     = -1
  useConstSgprGlobalReadIncs: bool = False
  numPackCvt: int                = 0
  useTransposeCodeThis: bool     = False
  useTransposeCodeNext: bool     = False
  TF32EmuInterleaveTreg: bool    = False
  useDirect32XEmulationThis: bool = False
  useDirect32XEmulationNext: bool = False
  numVgprEmu: int                = -1
  startVgprCvt: int              = -1
  tmpVgprCvtSub: int             = -1  # per-tensor temp VGPR for XF32 cvt+sub residual

  gNLCPermBlock: int             = -1
  gNLCPerpStride: int            = -1
  gRDtlSwizzlePerpBlockSize: int    = -1
  gRDtlSwizzleParaBlockSize: int    = -1
  startVgprGL2PrefetchAddr: int = -1
  startVgprGL2PrefetchRow: int = -1

# States
@dataclass(frozen=True)
class TileProcessingSettings:
  """Snapshot of variant feature flags for the kernel being emitted.
  Populated once at _initKernel time from the StreamK* variant class.
  Frozen so consumers cannot mutate it mid-codegen."""
  emitsParallelReductionSgprAliases: bool = False
  borrowsSrdWsInEpilogue: bool = False
  emitsWorkspaceReductionBpe: bool = False
  requiresWorkspaceReductionStorePath: bool = False
  keepsConstantsInSgpr: bool = False
  supportsSubtileImpl: bool = False


#: The per-operand Valu ring-depth fields of a states record, by tensorChar.
_NUM_VGPR_BUFFER_FIELD = {"A": "numVgprBufferA", "B": "numVgprBufferB",
                          "MXSA": "numVgprBufferMXSA", "MXSB": "numVgprBufferMXSB",
                          "Metadata": "numVgprBufferMetadata"}


def numVgprBufferFor(states, tc: str) -> int:
  """Valu ring depth of one operand, read off a states record.

  A zero per-operand field means allocation has not run, so the shared scaffold count
  still applies.  A free function, not a method: ``StateValues`` is a data record, and
  every caller that builds a states-like object -- tests included -- must be able to ask
  this without also carrying behaviour.
  """
  field = _NUM_VGPR_BUFFER_FIELD[tc]
  return int(getattr(states, field, 0) or states.numVgprBuffer)


@dataclass
class StateValues:
  version: Tuple[int, int, int]
  kernel: dict
  kernelName: str
  language: str  = "ASM"
  asmCaps: dict  = field(init=False)
  archCaps: dict = field(init=False)
  regCaps: dict  = field(init=False)
  laneSGPRCount: int = field(init=False)

  # These values may differ between platforms, so put them here.
  # registers per global address
  rpga = 2 # 64-bit
  # registers per local address
  rpla = 1 # 32-bit
  # registers per global 32-bit offset (some intructions only support 32-bit offset)
  rpgo = 1 # 32-bit
  # registers per element
  bpr: int = 4 # all registers are 32bit
  # default setup
  # A(B)=MacDataTypeA(B) / Cexternal=DestDataType / Cinternal=Accumulation (MAC or MFMA)
  bpeA: float = field(init=False)
  bpeB: float = field(init=False)
  bpeE: int = field(init=False)
  bpeGate: int = field(init=False, default=0)
  # Cexternal = the "current" kernel output type,
  # - default: the "current" kernel is a non-GSU-kernel,
  #     Cexternal (= DestDataType) and is the final gemm result
  #
  # - For GSU: the "current" kernel is a GSU-kernel,
  #     this kernel returns a temp buffer with same type as Cinternal.
  #     Later, another kernel will accumulate this buffer
  #     and convert the final result to Cexternal (= DestDataType) as the gemm result
  bpeCexternalGSU1: int = field(init=False)
  bpeCexternal: int     = field(init=False)
  # already covers: dgemm, cgemm, zgemm, sgemm
  #               : hgemm  + !HPA ([H/H/H] compute = internal = f16)
  #               : hgemm  +  HPA ([H/H/S] or [H/S/S] compute = internal = f32)
  #               : bfgemm +  HPA ([B/B/S] or [H/S/S] compute = internal = f32)
  #               : int8x4-gemm   (internal = i32)
  bpeCinternal: int = field(init=False)

  # KernelWriter
  invalidLSUCode: bool                   = False
  inTailLoop: bool                       = False
  overflowedResources: int               = 0
  # The overflow code reopened for register allocation to settle, or 0 once
  # resolveDeferredRegisterOverflow has ruled on it.
  overflowPendingRA: int                 = 0
  ## Schedule
  scheduleGlobalRead: int                = 0
  scheduleLocalWrite: int                = 0
  scheduleIterAlg: int                   = 0
  ## ShadowInit
  doShadowInit: int                      = 0
  # LocalReadAddr/LocalWriteAddr emitted at ShadowInitStart, not in the prologue (deferLdsAddrsPastFirstTdm)
  deferLdsAddrs: bool                    = False
  ## Loop
  actualSummationLoops: int              = 0
  otherSummationLoops: int               = 0
  otherSummations: int                   = 0

  indexChars: List[int]                  = field(init=False)
  unrollIdx: int                         = -1
  unrollChar: str                        = ""
  tileChar0: str                         = ""
  tileChar1: str                         = ""

  numItersPLR: int                       = 0
  numVgprBuffer: int                     = 0
  # Per-operand Valu ring depth.  vgprAllocationImplClassic fills these; 0 means
  # "not set, use numVgprBuffer".  Under the loop model each operand keeps its own
  # θ width instead of the max across operands.
  numVgprBufferA: int                    = 0
  numVgprBufferB: int                    = 0
  numVgprBufferMXSA: int                 = 0
  numVgprBufferMXSB: int                 = 0
  numVgprBufferMetadata: int             = 0

  # ReuseAcrossPersistent: which resident k-tile the section being emitted owns.
  # Lives in states (not on the writer) so it is covered by the emitter-state
  # snapshot taken around a second emission of the compute section.
  rapKTileIdx: int                       = 0
  # True while RAP emits the first copy of the compute section. An UNDEF ends a
  # symbol's textual scope, and the second copy sits after the first in the file,
  # so the first copy must hold its UNDEFs back and let the second emit them.
  rapDeferSgprUndef: bool                = False
  # True while RAP emits the reuse copy, which must not move the resident operand
  # and its scales at all: the data it needs is already sitting in the resident
  # registers. rapSkipsResidentLoads says which tensors that covers.
  rapDropResidentLoads: bool             = False
  # True while PAP's next-tile prefetch is being emitted, which is the one window
  # where WorkGroup2 names the next tile rather than the current one. The A
  # silencing above has to relax there: the next tile may be in another batch, and
  # then it runs the fill copy, which expects A to have been prefetched.
  rapInPapNextTilePrefetch: bool         = False
  # MXFP8 subtile: the scale prologue (see KernelWriter.deferScalePrologue) is emitted in the
  # preloop, so the prologue must not emit it and the static grid must not advance NextTile.
  deferScalePrologue: bool               = False
  # MXFP8 subtile (see KernelWriter.earlyWeightLoads): the first A tile's loads issue before
  # the kernarg wait, so the prologue sinks the wait and the alpha short circuit into the
  # persistent loop. The module is filled by the preloop scheduler with those loads.
  earlyWeightLoads: bool                 = False
  earlyWeightLoadsModule: object         = None
  # Diagnostic carried alongside overflowedResources == 9.
  rapStoreNeutralityMsg: str             = ""
  # the loop model: {tensorChar: θ rotation width W} that GIR names.  Empty off that path.
  loopModelRegBufferWidths: dict         = field(default_factory=dict)
  # the loop model: physical Valu-ring allocation per operand, derived from the same θ/S.
  loopModelValuVgprs: dict                = field(default_factory=dict)
  loopModelRegisterLayout: dict           = field(default_factory=dict)
  # the loop model: {tensorChar: ValuAlloc} as vgprAllocationImplClassic sized it.
  loopModelValuAlloc: dict                = field(default_factory=dict)
  numVgprBufferPackA: int                = 0
  numVgprBufferPackB: int                = 0
  numVgprBufferPackMXSA: int             = 0
  numVgprBufferPackMXSB: int             = 0
  numVgprBufferPackMetadata: int         = 0
  numPackBuffer: int                     = 0
  lrvwTileA: int                         = 0
  lrvwTileB: int                         = 0
  lrvwTileMXSA: int                      = 0
  lrvwTileMXSB: int                      = 0
  lrvwTileMetadata: int                  = 0 # For Sparse Metadat
  lrvwUnrollA: int                       = 0
  lrvwUnrollB: int                       = 0
  lrvwUnrollMXSA: int                    = 0
  lrvwUnrollMXSB: int                    = 0
  lrvwUnrollMetadata: int                = 0 # For Sparse Metadat

  numMfmaPerIter: int                    = 0
  SubTileIdx: int                        = 0
  subtileLdsSwizzle: bool                = False
  subtileIterateModeA: bool              = False
  subtileIterateModeB: bool              = False
  numReadsIterCoalescedA: int            = 0
  numReadsIterCoalescedB: int            = 0
  numReadsIterCoalescedMXSA: int         = 0
  numReadsIterCoalescedMXSB: int         = 0
  numReadsIterCoalescedMetadata: int     = 0
  numIterPerCoalescedReadA: int          = 0
  numIterPerCoalescedReadB: int          = 0
  numIterPerCoalescedReadMXSA: int       = 0
  numIterPerCoalescedReadMXSB: int       = 0
  numIterPerCoalescedReadMetadata: int   = 0
  numReadsPerUnrollA: int                = 0
  numReadsPerUnrollB: int                = 0
  numReadsPerUnrollMXSA: int             = 0
  numReadsPerUnrollMXSB: int             = 0
  numReadsPerUnrollMetadata: int         = 0

  # KernelWriterAssembly
  mixinst: Optional[Type[Instruction]]   = None
  globalReadIncsUseVgpr: bool            = False
  groOffsetInMacroTile: int              = 0
  use64bShadowLimit: bool                = True
  use64bShadowLimitMX: bool              = False
  preventVgprOverflowDuringNewTile: int  = -1
  interleaveStoreVmcnt: bool             = False
  srdShiftLeft:dict                      = field(init=False)
  checkGRO: bool                         = False
  combineLocalAddresses: bool            = False # Debug
  unifiedVgprRegs: bool                  = False
  useAtomicAdd: bool                     = False
  useAtomicPkAddBF16: bool               = False
  serializedStore: bool                  = False
  storeAlign8: bool                      = False
  subtileTotalMOffsetSgpr: Optional[int] = None
  # Arrival fixup entry from storeBranches (StreamK.emitArrival).
  skArrivalFixupLabel: Optional[Label]   = None

  a: ABMatrixInfo                        = field(default_factory=ABMatrixInfo)
  b: ABMatrixInfo                        = field(default_factory=ABMatrixInfo)
  mxsa: ABMatrixInfo                     = field(default_factory=ABMatrixInfo)
  mxsb: ABMatrixInfo                     = field(default_factory=ABMatrixInfo)
  c: MatrixInfo                          = field(default_factory=MatrixInfo)
  d: MatrixInfo                          = field(default_factory=MatrixInfo)
  e: MatrixInfo                          = field(default_factory=MatrixInfo)
  bias: MatrixInfo                       = field(default_factory=MatrixInfo)
  gate: MatrixInfo                       = field(default_factory=MatrixInfo)
  m: ABMatrixInfo                        = field(default_factory=ABMatrixInfo)       # For Sparse Metadata
  startMXDummyValuVgpr: int              = 0
  totalAgprs: int                        = 0
  maxLimitAgprs: int                     = 0
  totalMixedAgprs: int                   = 0
  # [lo, hi) arch-vgpr ranges holding D accumulator tiles that did not fit in the
  # agpr file (subtile kernels with MIWaveTile0*MIWaveTile1 > agprs/4).  These are
  # live from the MFMA loop through the epilogue, so no store path may use them.
  subtileSpilledDRanges: list            = field(default_factory=list)
  # FusedA2A: A2AGemm. B's row in the tile for the global read offset a2aRowAdjB counts from,
  # and (kind, register, rows) of each B global read offset register: a "v" register holds
  # that row plus `rows`, an "s" register `rows` more rows than the "v" one it is added to.
  a2aRowB: object                        = None
  a2aRowAdjB: list                       = field(default_factory=list)
  totalVgprs: int                        = 0
  totalSgprs: int                        = 0
  lastValuAB: int                        = 0
  lastValuMXSAB: int                     = 0
  mxsInterleave: dict                    = None  # MXScaleVgprInterleave layout (None = off)
  lastVgprForReads: int                  = 0
  startVgpr: int                         = 0
  startVgprAddressDbg: int               = -1
  startVgprAlphaTmp: int                 = -1
  startVgprSerial: int                   = -1
  startVgprPersistentConsts: int         = -1
  numVgprSKConsts: int                   = 0
  startVgprIdentityMatrix: int           = -1
  startVgprInfCheck: int                 = -1

  numSgprSizesSum: int                   = 0
  numSgprSizesFree: int                  = 0
  numActivationTypeArgSize: int          = 0
  numActivationArgSize: int              = 0
  numactivationArgTotalSize: int         = 0
  numSgprAddressScaleA: int              = 0
  numSgprAddressScaleB: int              = 0
  numSgprAddressScaleC: int              = 0
  numSgprAddressScaleD: int              = 0
  numSgprAddressDbg: int                 = 0

  firstInitSgpr: int                     = -1
  # Abs SW instruction prefetch base: low index of 3 contiguous SGPRs (even-aligned pair
  # s[N:N+1] + scratch s[N+2]) auto-allocated in _initKernel. Reserved through the prolog and
  # checked back in at label_MultiGemmEnd (just before defineVariableSgprs reclaims the slots),
  # so the dynamic CFG-target prefetch ladder inserted there can use it without clobbering body
  # values (net +0 SGPR). The scratch holds the PC-rel offset (bare-label + temp idiom). -1 = off.
  swPrefetchAbsBaseSgpr: int             = -1
  # Pending deferred check-in of the abs-prefetch base triple: set in _initKernel, freed at
  # label_MultiGemmEnd in KernelWriterAssembly. -1 = nothing pending / already freed.
  swPrefetchAbsBaseSgprPendingCheckIn: int = -1
  # Base pair for the scheduled device-alpha value load. gfx125x XNACK replay
  # can reread an outstanding scalar load's base SGPRs, so the pair remains
  # reserved until the shared prologue wait at label_MultiGemmEnd.
  deviceScalarAlphaPtrSgpr: int          = -1
  nonPostLoopSgpr: List[str]             = field(init=False)
  userArgsInfo: UserArgumentsInfo        = field(default_factory=UserArgumentsInfo)
  numSgprToLoad: int                     = 0 # For kernel args
  preloadGuard: List[int]                = field(init=False)  # For preload kernel args guard
  numSgprPreload: int                    = 0 # For kernel args
  # Kernarg byte offsets of the general-batched offsets, set when the signature
  # appends them at the tail (0 for grouped-gemm kernels that omit them)
  batchOffsetDKernArgOffset: int         = 0
  batchOffsetCKernArgOffset: int         = 0
  batchOffsetAKernArgOffset: int         = 0
  batchOffsetBKernArgOffset: int         = 0
  rndSeedKernArgOffset: int              = -1
  # Kernarg byte offset of ProbeAddr (ProbeEpoch, ProbeGrid follow at +8, +12),
  # relative to the shifted KernArgAddress; -1 when the kernel has no probe
  probeKernArgOffset: int                = -1
  numSgprAlpha: int                      = 0 # For user arguments
  numSgprBeta: int                       = 0 # For user arguments
  numStoreSgprNames: List[str]           = field(init=False) # For post-loop kernel args
  numStoreSgprNameSizes: List[int]       = field(init=False) # For post-loop kernel args
  numStoreSgprToLoad: int                = 0 # For post-loop kernel args
  numStoreSgprNames2: List[str]          = field(init=False) # For post-loop kernel args
  numStoreSgprNameSizes2: List[int]      = field(init=False) # For post-loop kernel args
  numStoreSgprToLoad2: int               = 0 # For post-loop kernel args
  numStoreSgprInst: int                  = 0 # For pose-loop kernel args
  numStoreSgprInstExt: int               = 0 # For pose-loop kernel args
  numSgprAddressBias: int                = 0
  numSgprAddressGSUSync: int             = 0
  numSgprPersistent: int                 = 0
  tileProcessing: TileProcessingSettings               = field(default_factory=TileProcessingSettings)
  BiasType: int                          = 0
  BiasStride: int                        = 0
  FactorDim: int                         = 0
  GateType: int                          = 0
  GateStride: int                        = 0
  freeSgprVarPool: set                   = field(init=False)

  numReadsPerIterA: int                  = 0
  numReadsPerIterB: int                  = 0
  numReadsPerIterMetadata: int           = 0
  localReadDoCntA: int                   = 0
  localReadDoCntMXSA: int                = 0
  localReadDoCntB: int                   = 0
  localReadDoCntMXSB: int                = 0
  localReadDoCntMetadata: int            = 0
  savedLocalReadDoCntA: int              = 0
  savedLocalReadDoCntB: int              = 0
  savedLocalReadDoCntMXSA: int           = 0
  savedLocalReadDoCntMXSB: int           = 0
  savedLocalReadDoCntMetadata: int       = 0

  ldsStartOffsetA: int                   = -1
  ldsStartOffsetB: int                   = -1
  ldsStartOffsetMXSA: int                = -1
  ldsStartOffsetMXSB: int                = -1
  ldsTotalSize: int                      = 0

  dtvKIntervalA: int                     = 1
  dtvKIntervalB: int                     = 1

  halfPLRGroups: List[int]               = field(init=False)
  ## MFMA
  miLatency: int                         = 0
  miLatencyLeft: int                     = 0
  miDependency: int                      = 0
  miVALUInstrDataHazard: int             = 0 # 2nd VALU instruction is not any XDL WMMA/SWMMAC instruction
  numMfmaForLR: int                      = 1
  grEndMfmaIndex: int                    = -1
  sync1LdsMfmaIndex: int                 = -1
  lwStartMfmaIndex: int                  = -1
  lwEndMfmaIndex: int                    = -1
  numMfmaForNextLoopLR: int              = -1
  syncPlrMfmaIndex: int                  = -1
  numGlobalReadInsPerMfma: int           = 0
  numLocalWriteModPerMfma: int           = 0
  HHH_WMMA: bool                         = False
  tmpvgpr: List[int]                     = field(init=False) # vgpr dict for localread
  packDTVA: bool                         = False
  packDTVB: bool                         = False

  lraTileProperties: Dict[int, LraTileProperties] = field(init=False)

  WGMTransformLevels: int                = -1
  tailloopInNll: bool                    = False
  tailloopInNllmaxUnit: int              = 0
  postLoopStoreInNll: bool               = False
  # A register overflow exits or raises instead of dropping the kernel (see subtileOverflowIsFatal).
  subtileOverflowIsFatal: bool           = False
  postLoopStoreInjected: bool            = False
  postLoopSrdDHoisted: bool              = False
  # SrdC is set up at the head of the beta != 0 store tree, not with SrdD (cSrdSetupInBetaPath).
  subtileCSrdInBetaPath: bool            = False
  # PostLoopStoreInNll (PLSIN) store/init-weave state. Declared here rather than
  # attached dynamically, so a misspelled name is an AttributeError instead of a
  # silent fall back to the default. All default to the "not weaving" value, so
  # a non-PLSIN kernel is unaffected.
  subtileFusedWeave: bool                = False   # inside the fused-NLL weave store
  subtileFusedFullTileStore: bool        = False   # fused store is the full-tile (no-edge) arm
  subtileDirectFullTileStore: bool       = False   # DirectStoreEpilogue arm: full-tile guard, bounds checks dead
  subtileWeaveLookahead: int             = 4       # store-pairs ahead a pair's MFMAs are issued
  subtileWeavePairCounter: int           = 0       # next store-pair index being emitted
  subtileMBlockSize: int                 = 0       # OOB-guard M block size (MatrixInstM)
  # writePartials builds its deferred block while vgprValuC is 0 and names its
  # staging registers with absolute indices, so it pins the base for the block's
  # duration.  Set when that pin is emitted; cleared once the base is restored.
  deferredPartialsValuCPinned: bool       = False
  # Grouped-gemm argument search emitted by defineAndResources, appended after the kernel end.
  deferredMultiGemmModule: object        = None
  # 16bit-subtile store lane offsets materialized once per store by
  # emitSubtileStoreLaneMath instead of in every write batch's preamble.
  subtileHoistedLaneGroupDelta: bool     = False   # vgprLaneGroupDelta is live from the hoist
  subtileHoistedPermAddr: bool           = False   # vgprPermAddr holds the permlane16 row delta
  subtileWeaveMfmaGroups: Optional[dict] = None    # {pair: [terminal mfma insts]} being woven
  subtileWeaveMfmaGroupsMaster: Optional[dict] = None  # pristine master re-copied per store type
  subtileWeaveEmitted: Optional[set]     = None    # store-pairs whose MFMAs are already emitted
  subtileWeaveCaptureInstances: Optional[list] = None  # generated activation/store-path captures
  subtileWeaveCaptureCurrent: Optional[dict] = None     # capture receiving the current store path
  subtileHoistedStoreInit: Optional[list] = None   # split store-init units hoisted into the loop
  subtileHoistedWriteIndices: Optional[dict] = None  # coord VGPRs hoisted from NGLL
  subtileRecomputeCoords: bool           = False   # recompute store coords INTO existing (hoisted) VGPRs (numIter<PGR)
  subtileKeepHoistedWriteIndices: bool   = False   # planning emit of the fused store: leave the hoisted indices for the real emit
  subtileHoistedCleanupDeferred: bool    = False   # that emit skipped cleanupGlobalWrite; whoever keeps its module must run it
  subtileFusedLendVgprs: Optional[list]  = None    # [(base,size)] VGPRs lent to the fused store
  subtileStoreStages: int                = 0       # PLSIN staged store: compute partitions to stage across
  subtileStoreStagesM: int               = 1       # of those, how many split M (1 = N-only split)
  subtileStoreTt1PerStage: int           = 0       # element-space N groups per stage (0 = not staging)
  subtileStoreTt0PerStage: int           = 0       # element-space M groups per stage
  subtileStagedStoreSeam: Optional[int]  = None    # index of the store body within the fused-store module
  subtileStoreStageHighWater: int        = 0       # highest stage opened so far (survives per-batch writer rebuild)
  subtilePairPackSlot: int               = 0       # rotating index into the paired-store pack ring
  # Paired-store dwordx4 base hoist: which addrDVgpr / N group vgprAddrScratch
  # holds, kept here so it survives the per-batch rebuild of GlobalWriteBatch.
  # subtileHoistedAddrArm pins the owning store arm, because arms (edge / beta /
  # activation) are runtime-exclusive branches that only the emit order makes
  # look sequential -- a base produced in one must never be reused in another.
  # It is the arm counter and not the StoreState itself, which reaches the
  # writer's register pools and must not be retained here.
  subtileHoistedAddrDVgpr: int           = -1
  # Rows the fused store has already passed, when it addresses them absolutely
  # rather than by advancing SrdD. See GlobalWriteBatch._subtileStoreSoffset.
  subtileAbsRowAddr: bool                = False
  subtileHoistedAddrBlockN: int          = -1
  subtileHoistedAddrArm: int             = -1
  subtileStoreArmId: int                 = 0       # bumped per StoreState (store arm)
  # Scale scheme per dimension (M/A, N/B) of an odd MX scale dimension of a
  # subtile kernel, None otherwise: decided once in _initKernel
  # (SubtileScaleEmit.oddScaleSchemes) and read from here everywhere.
  oddScaleScheme: tuple                  = (None, None)
  # "modtile": dimensions whose global read has been emitted with the row remap
  # of the ownership (the only global-read path that implements it).
  modTileGlobalReadDims: set             = field(default_factory=set)
  # "modtile": {dim: [sgpr, placeholder module, emitted]} of the store arm being
  # emitted.
  modTileDist: dict                      = field(default_factory=dict)
  # The partition of the per-wave MFMA tiles the subtile main loop was scheduled
  # with: (size or piece list along M, along N), and the candidates tried before
  # it with the reason each was passed over (Subtile/Kernel.py, mainLoop).
  subtilePartition: Optional[tuple]      = None
  subtilePartitionsPassedOver: tuple     = ()
  subtileFusedStoreNoActivation: bool    = False   # fused arm emits only the no-activation store body
  subtileM32ValidBlocksSgpr: Optional[int] = None  # SubtileMGuard SGPR
  subtileN16ValidBlocksSgpr: Optional[int] = None  # SubtileNGuard SGPR
  # (subtileTotalMOffsetSgpr is declared with the other KWA SGPR fields above)
  staggerUCode: bool                     = 0
  waveIdxReleasedAfterStagger: bool      = False
  # Wave-separated TDM packs loop-invariant WaveIdx bits into ArgType[8+] before
  # releasing WaveIdx; named ArgType comparisons must mask 0xFF.
  tdmParityPackedInArgType: bool         = False
  dcpTokenGate: bool                     = False
  # Main-loop LDS accesses carry GIR frame-contract records (GirContract.py).
  useGirFrame: bool                      = False
  # Number of WaveIdx bits packed from ArgType bit 8.
  tdmWaveIdBitsInArgType: int            = 0
  # The host selects the pure-gemm store pass through ArgType bit 29
  # (KernelWriterAssembly.pureGemmArgBitEnabled).
  pureGemmArgBit: bool                   = False
  scheduleGROverBarrier: bool            = False
  numLDSBlk: int                         = 0
  # Loop bodies emitted per unroll-loop iteration. Each advances the LDS tokens
  # once, so this is also how far the back edge rotates them; see
  # _ldsTokenBackEdgeMap.
  unrollLoopCopies: int                  = 1
  IncLdsBufSwitch: bool                  = False
  # First token of the TDMSplit half-1 block used when tokens rotate. Buffer
  # tokens occupy 0..numLDSBlk-1 and metadata uses memTokenLdsBufferMeta (4), so
  # the half-1 block starts past both to keep every token unambiguous.
  memTokenLdsSplitBase: int              = 8
  memTokenEpilogue: int                  = 0
  oneBufferScheduling: bool              = False
  doPackPreSchedulingThisLoop: bool      = False
  doPackPreSchedulingNextLoop: bool      = False
  doFullPackCodePrefetch: bool           = False
  useTF32EmuInfSupport: bool             = False
  lockLdsReadTokenSwap: bool             = False
  useCommonSgprSwap: bool                = False

  # Epilogue states
  preloadScaleA = False
  preloadScaleB = False
  useBias          = DataDirection.NONE
  needBiasType     = False
  useGateResidual  = False

  def __post_init__(self):
    """ How many SGPRs does it take to have one bit per lane? """
    self.laneSGPRCount = 2
    if "WavefrontSize" in self.kernel and self.kernel["WavefrontSize"] == 32:
      self.laneSGPRCount = 1

    self.indexChars   = []  # Workaround
    self.srdShiftLeft = {}  # Workaround

    self.perIterLocalWriteCanSkip = []

    self.lraTileProperties = {}  # Workaround

    self.numStoreSgprNames = []
    self.numStoreSgprNameSizes = []

    self.nonPostLoopSgpr = []

    # FusedA2A=GemmA2A store dispatch mode (codegen-time): "BOTH" emits the per-store
    # runtime gate + both push/local versions (default, unchanged behavior);
    # "PUSH"/"LOCAL" emit only that single version (gate hoisted to caller).
    self.fusedA2ADispatchMode = "BOTH"
    # gfx1250 GemmA2A direct stores of the PUSH replay being emitted (Components.GlobalWriteBatch.FusedA2ADirect).
    self.fusedA2ADirect = None

    self.preloadGuard = []
    self.tmpvgpr = {}
    self.freeSgprVarPool = set()

@dataclass
class StateVgprs:
  coord0: int = -1
  coord1: int = -1

  # StoreRemapVectorWidth
  storeRemapLW: int           = -1
  storeRemapLR: int           = -1
  storeRemapCoord0: int       = -1
  storeRemapCoord1: int       = -1
  storeRemapOffsetCoord1: int = -1

  # BufferStore
  cinRowPtr: int  = -1
  coutRowPtrBias: int = -1
  coutRowPtrE: int = -1
  coutRowPtrGate: int = -1
  coutRowPtrD: int = -1

  # FlatStore
  addrE: int    = -1
  addrD: int    = -1
  addrC: int    = -1
  addrBias: int = -1

  globalReadRegisters: Dict[str, int] = field(init=False)

  def __post_init__(self):
    self.globalReadRegisters = {}
    self.globalReadRegisters['A'] = []
    self.globalReadRegisters['B'] = []

@dataclass
class CodeModules:
  accVgprRead: Optional[Module]               = None
  accVgprWrite: Optional[Module]              = None
  mulAlphaMultipleBuffer: Optional[Module]    = None
  mulAlphaOther: Optional[Module]             = None
  localWriteA: Optional[Module]               = None
  localWriteB: Optional[Module]               = None
  localWriteMXSA: Optional[Module]            = None
  localWriteMXSB: Optional[Module]            = None
  dtlsM0UpdateA: Optional[Module]             = None
  dtlsM0UpdateB: Optional[Module]             = None
  dtlsM0UpdateMXSA: Optional[Module]          = None
  dtlsM0UpdateMXSB: Optional[Module]          = None
  globalReadA: Optional[Module]               = None
  globalReadB: Optional[Module]               = None
  globalReadMXSA: Optional[Module]            = None
  globalReadMXSB: Optional[Module]            = None
  globalReadMetadata: Optional[Module]         = None
  globalReadIncrements: Optional[Module]      = None
  gl2Prefetch: Optional[Module]               = None
  gl2PrefetchIncrement: Optional[Module]      = None
  ## MFMA
  unrollLoopHeader: Optional[Module]                                  = None
  perIterGlobalRead: Optional[List[Module]]                           = None
  perIterLocalWrite: Optional[List[Tuple[List[int], Module]]]         = None
  perIterLocalWriteCodeNGLL: Optional[List[Tuple[List[int], Module]]] = None

@dataclass
class ExternClasses:
  activation: ActivationModule = ActivationModule()
  biasSumUnroll: Optional[Component.SumUnroll] = None


def _emitGlobalReadsSplatFirst(kernel, tP1st, tP2nd, emit1st, emitMx, emit2nd):
  """Run the per-tensor global read emitters in splatFirst order over
  1st → MXS(1st) → MXS(2nd) → 2nd. emitMx(tP) gets the A/B tensor whose MX
  scale to read; sides without "MX" are skipped."""
  slots = [(tP1st["tensorChar"], emit1st)]
  for tP in (tP1st, tP2nd):
    if "MX" in tP:
      slots.append((tP["MX"]["tensorChar"], lambda tP=tP: emitMx(tP)))
  slots.append((tP2nd["tensorChar"], emit2nd))
  for _tc, emit in splatFirst(kernel, slots, key=lambda slot: slot[0]):
    emit()


# Workgroup barriers postMainLoopBarrierCheckAndReset keeps, matched on their comments.
_PLANNER_KEPT_BARRIERS = ("SDMA handshake sync",
                          "ticket published", "ticket read",
                          "every wave passed its last flag wait")


################################################################################
# Kernel Writer
################################################################################

class KernelWriter(PersistentKernelState, StreamKKernelState, metaclass=abc.ABCMeta):
  #__metaclass__=abc.ABCMeta

  ##############################################################################
  # Spilled D accumulator guard
  ##############################################################################
  def assertNotSpilledDTile(self, lo, numRegs, what):
    """Fail generation if [lo, lo+numRegs) overlaps a D accumulator tile that
    spilled into the arch vgpr pool.  Those registers are live from the MFMA
    loop through the epilogue, so a store path that targets them silently
    corrupts one 16x16 output block per wave."""
    hi = lo + numRegs
    for (a, b) in self.states.subtileSpilledDRanges:
      if not (hi <= a or lo >= b):
        raise RuntimeError(
            "Kernel %s: %s targets v[%u:%u), which overlaps spilled D accumulator "
            "tile v[%u:%u)." % (self.states.kernelName, what, lo, hi, a, b))

  ##############################################################################
  # Init
  ##############################################################################
  def __init__(
      self,
      assembler: Assembler,
      debugConfig: DebugConfig,
    ):
    self.assembler = assembler
    self.debugConfig = debugConfig

    self.do = {}
    self.do["PreLoop"]     = True
    self.do["GlobalReadA"] = True
    self.do["GlobalReadB"] = True
    self.do["GlobalReadMXSA"] = True
    self.do["GlobalReadMXSB"] = True
    self.do["GlobalReadMetadata"] = True
    self.do["GlobalInc"]   = True
    self.do["LocalWriteA"]  = True
    self.do["LocalWriteB"]  = True
    self.do["LocalWriteMXSA"]  = True
    self.do["LocalWriteMXSB"]  = True
    self.do["LocalWriteMetadata"]  = True
    self.do["LocalWriteCVT"]  = True
    self.do["LocalReadA"]  = True
    self.do["LocalReadB"]  = True
    self.do["LocalReadMXSA"] = True
    self.do["LocalReadMXSB"] = True
    self.do["LocalReadMetadata"]  = True
    self.do["Wait"]        = True
    self.do["Sync"]        = True
    self.do["MAC"]         = True
    self.do["PostLoop"]    = True
    self.do["ApplyAlpha"]  = True
    self.do["GlobalWrite"] = True
    self.do["EdgeWrite"]   = True
    self.do["KeepDirectToLdsAlloc"] = False  # If true, keep regs used for LDS alloc even if not used
    self.do["OptimizeNumItersPLR0"] = True
    self.do["AutoSplitDsWrite"] = True
    self.do["EmulatedECCBufferLoad"] = False
    # gfx1250 MX: lay out the MXSA and MXSB scale VGPRs on disjoint VGPR banks so no
    # v_wmma_scale pays the +1 cycle for reading both scales from one bank (see
    # _mxsInterleavePlan). Developer switch for A/B comparisons; kernels it cannot
    # interleave keep the default layout.
    self.do["MXScaleVgprInterleave"] = True

    self.do["executeToInitEnd"] = 0
    self.do["executeToPrefetchEnd"] = 0
    self.do["executeToLoopEnd"] = 0

    # Various debug flags and modes
    self.db = {}
    self.db["EnableAsserts"]       = self.debugConfig.enableAsserts  # Enable assertion codegen. Requires 2 SGPR.
    self.db["DebugKernelMaxItems"] = 16  # Capture first N(=16) print values, ignore subsequent.  If -1, debug writing is faster but writing more than 16 values is undefined.

    # Chicken bit to add conservative synchronization at strategic points:
    # 0x01 = waitcnt + barrier after vector load
    # 0x02 = waitcnt at self._wait() for globalRead
    # 0x04 = waitcnt at self._wait() for localWrite
    # 0x08 = waitcnt at self._wait() for localRead
    # 0x10 = waitcnt after summation iteration, this can catch lingering ds or vm activity from summation loop
    # 0x20 = waitcnt before each write batch
    # 0x40 = waitcnt after each write batch
    self.db["ConservativeWaitCnt"] = 0x00

    self.db["InitLds"]     = False  # Initialize LDS at start of kernel

    # InitSgpr and InitVgpr can initialize at various points:
    #  0x1: Init at kernel start
    #  0x2: Init at end of summation loop (after tail too) - this is just before store loop
    self.db["InitSgpr"]   = 0x0  # init SGPRs

    self.db["InitVgpr"]   = 0x0  # init VGPRs

    # Debug and Check flags:
    # Check A and B values loaded from memory to ensure they are 1
    # Requires DataInitTypeAB=1.
    # Only works if the problem uses full tiles (no edges)
    # Mismatches will assert (generate GPUVM fault)
    self.db["CheckValue1A"] = self.debugConfig.enableDebugA
    self.db["CheckValue1B"] = self.debugConfig.enableDebugB
    self.db["CheckValue1MXSA"] = False
    self.db["CheckValue1MXSB"] = False
    self.db["CheckValue1Metadata"] = False
    # Check value in C matrix.
    # Caveats:
    #  - Only works for single, or Half/BF with HPA.
    #  - Checks after alpha calc for each element.  Later elements (in the TT) will not yet have applied their alpha.
    #  - Only works if matrix is integral multiple of macro-tile (no edges) - check is dumb so doesn't know
    #    which work-items are outside the valid edge.
    #  - Does not work in OptNoLoadLoop
    self.db["CheckValueC"]  = self.debugConfig.enableDebugC
    # value expected if CheckValueC is set. Use '.' for FP.
    # For example could be 16.0 if U=8 and alpha=2
    self.db["ValueCExpectedValue"] = self.debugConfig.expectedValueC

    # Force an expected value for all C outputs.
    # May be useful for checking store path
    # See same caveats as CheckValueC
    self.db["ForceExpectedValue"]  = self.debugConfig.forceCExpectedValue

    # Force VSerial value into the output, this will
    # not match reference but can be useful to see which work-items are
    # storing which values
    # See same caveats as CheckValueC
    self.db["ForceVSerial"] = False

    # can't do both of these since they both override output
    assert (not (self.db["ForceExpectedValue"] and self.db["ForceVSerial"]))

    self.db["ForceInputValueA"] = False
    self.db["ForceInputValueB"] = False
    self.db["ForceInputValueMXSA"] = False
    self.db["ForceInputValueMXSB"] = False
    self.db["ForceInputValueMetadata"] = False
    self.db["ForceValueA"] = 1.0
    self.db["ForceValueB"] = 1.0
    self.db["ForceValueMetadata"] = 1.0

    self.db["CheckStoreC"] = -1 # -1 disables, reload and verify output data.  Specify expected constant value.
    #self.db["CheckStoreC"] = 1024.0 # possible value

    self.db["ForceEdgeStores"] = 0 # 1=force use of edge store path for all tiles,  2=add assert in non-edge stores
    self.db["AssertNoEdge"] = 0 # Add assert in edge store code so crashes if executed

    # print vgpr register pool checkins and checkouts
    self.db["PrintRP"] = False
    self.db["AssertOnSgprOverflow"] = False
    self.db["PrintStoreRegisterDb"] = False

    self.labels = LabelManager()

    # KernelWriter values
    self.consts = ConstValues()
    self.states = StateValues((0,0,0), {}, "")
    self.vgprs  = StateVgprs()

    self.exclasses = ExternClasses()

  ##############################################################################
  # makeSchedule:  Schedule work into interations.

  # TensileLite uses a two-level scheduler.  This the first-level, which
  # schedules global reads, global incs, and local writes into iteration.
  # Then makeSubIterSchedule schedules the instructions within the iteration.
  #
  # Inputs:
  #   localWriteEndIter: loop iteration where last writes should be inserted
  #      If scheduleLocalWrite=0, all writes will be be placed in this iteration.
  #      If scheduleLocalWrite=1, the scheduler will work backwards from this
  #      iteration.
  #
  # Outputs:
  #   self.codes.unrollLoopHeader:
  #      - Code module that should be added into the unroll loop header
  #        In unscheduled code this contains global loads and global address increment
  #   self.codes.perIterGlobalRead[], self.codes.perIterLocalWrite[]
  #      - List indexed by unroll iteration.
  #        Each entry in the list is a code module that should be added into that iteration.
  #        May be None, indicating no extra code for that iteration
  #   self.states.grEndMfmaIndex
  #   self.states.lwStartMfmaIndex
  #   self.states.lwEndMfmaIndex
  #   self.states.syncPlrMfmaIndex
  #   self.states.numMfmaForNextLoopLR
  # This routine is responsible for setting the schedule including determining
  # that all necessary dependency are met.  The driver code in kernelBody
  # blindly follows the plan set in unrollLoopHeaderCode and perIterCode
  ##############################################################################
  def makeSchedule(self, kernel, tensorParametersA, tensorParametersB, localWriteEndIter, skipGlobalReadInc=False, firstIter=False, lastLoop=False, lastLc=False, isNGLL=False):

    self.codes.unrollLoopHeader = Module()
    # schedule of work for each local_read iteration:
    self.codes.perIterGlobalRead = [ Module() for i in range (kernel["LoopIters"]) ]
    self.codes.perIterLocalWrite = [ [[], Module()] for i in range (kernel["LoopIters"]) ]
    if lastLc:
      self.codes.perIterLocalWriteCodeNGLL = [ [[], Module()] for i in range (kernel["LoopIters"]) ]
    self.states.perIterLocalWriteCanSkip = [ 0 for i in range (kernel["LoopIters"]) ]
    assert([item.name for item in self.codes.globalReadIncrements.items()] == ['globalReadIncrementA', 'globalReadIncrementB'])
    self.states.scheduledGRInstCounts = 0

    globalReadIncACode  = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementA")
    globalReadIncBCode  = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementB")

    if skipGlobalReadInc:
      globalReadIncACode  = Module()
      globalReadIncBCode  = Module()

    siaComponent = Component.SIA.find(self)
    if siaComponent:
      siaComponent.schedIntoIteration(self, kernel, tensorParametersA, tensorParametersB, \
        localWriteEndIter, firstIter, lastLoop, lastLc, globalReadIncACode, \
        globalReadIncBCode, isNGLL)

    self._dcpScheduleSingleBufferedFillLate(kernel)

  def _dcpThickThinIssueOrder(self, kernel, tensorParametersA="A", tensorParametersB="B"):
    """(thick, thin) of the pair handed in, as the wave assignment sees it."""
    return tdmWaveIssueOrder(kernel, tensorParametersA, tensorParametersB)

  # Move the complete single-buffered fill group after its final local read.
  def _dcpScheduleSingleBufferedFillLate(self, kernel):
    if not self._dcpDivergent(kernel):
      return
    src = self.codes.unrollLoopHeader
    if src is None or not src.itemsSize():
      return
    if ((self.codes.globalReadA is None or not self.codes.globalReadA.middle.itemsSize())
        and (self.codes.globalReadB is None or not self.codes.globalReadB.middle.itemsSize())):
      return
    assert any(sched_is_tensor_load_to_lds(item) for item in src.flatitems()), \
      "decoupled PGR: the fill group to re-slot carries no tensor_load_to_lds"

    assert self.isTdmWaveSeparated(kernel), \
      "decoupled PGR with divergent block counts needs the wave-separated TDM descriptor"
    lateIter = kernel["LoopIters"] - self.states.numItersPLR
    assert 0 < lateIter < kernel["LoopIters"], \
      "decoupled PGR: no sub-iteration between the last local read and the pre-read sync"

    doubleTc, singleTc = self._dcpThickThinIssueOrder(kernel)
    # Wave assignment comes from the grouping table, not the tensor name.
    _, singleWaves = tdmWavePartition(kernel, singleTc)
    singleIsEven = singleWaves[0] % 2 == 0
    # The parity check leaves SCC set on odd waves.
    skipEarly = SCBranchSCC0 if singleIsEven else SCBranchSCC1
    skipLate  = SCBranchSCC1 if singleIsEven else SCBranchSCC0

    def parityCheck(mod):
      if self.isTdmWaveIdxLive(kernel):
        self._emitTdmWaveParitySCC(mod, kernel, comment="check wave parity")
      else:
        with self.allocTmpSgpr(1, tag="dcpLateFill_waveIdx") as tmp:
          self._emitTdmWaveParitySCC(mod, kernel, tmp.idx, "check wave parity")

    late = Module("TDM decoupled late fill %s" % singleTc)
    incNames = dcpLateFillIncrements(kernel, singleTc)
    pinThinFence = (incNames is not None
                    and self.states.dcpTokenGate)
    if pinThinFence:
      late.add(SSchedulingFence(comment="pin all local reads before %s-thin WAR fence" % singleTc))
    late.add(SWaitCnt(dscnt=0, comment="TDM decoupled: all ds_reads done before %s refill" % singleTc))
    late.add(SBarrier(comment="TDM decoupled: signal+wait done reading %s block" % singleTc))
    if pinThinFence:
      late.add(SSchedulingFence(comment="pin %s-thin refill after whole-WG WAR fence" % singleTc))

    if incNames is not None:
      # Move the single-buffered descriptor set and its increments together.
      singleFill = self.codes.globalReadA if singleTc == "A" else self.codes.globalReadB
      kept = []
      for item in src.items():
        if item is singleFill or getattr(item, "name", None) in incNames:
          late.add(item)
        else:
          kept.append(item)
      thick = Module("TDM decoupled early fill set %s" % doubleTc)
      thick.setItems(self._dcpHalfPlrMasks(kernel, singleFill, late.findNamedItem("globalReadIncrementA")) + kept)
      # Keep the thick fill inside the InitCIterWmma clone region.
      thick.add(Label(self.labels.getNameInc("DcpEarlyFill%sEnd" % doubleTc), ""))
      src.setItems([thick])
      self.codes.perIterGlobalRead[lateIter].add(late)
      return

    lblLate = Label(self.labels.getNameInc("DcpLateFill%sEnd" % singleTc), "")
    parityCheck(late)
    late.add(skipLate(labelName=lblLate.getLabelName(),
                      comment="%s is double-buffered, its fill stays at the top" % doubleTc))
    lateFill = deepcopy(src)
    late.add(lateFill)
    late.add(lblLate)

    early = Module("TDM decoupled early fill %s" % doubleTc)
    lblEarly = Label(self.labels.getNameInc("DcpEarlyFill%sEnd" % doubleTc), "")
    parityCheck(early)
    early.add(skipEarly(labelName=lblEarly.getLabelName(),
                        comment="%s is single-buffered, its fill moves late" % singleTc))
    early.add(src)
    early.add(lblEarly)
    self.codes.unrollLoopHeader = early

    self.codes.perIterGlobalRead[lateIter].add(late)

  def _dcpHalfPlrMasks(self, kernel, fill, inc):
    """HalfPLR's last-trip masks, taken out of a set that moves late.

    A's fill header zeroes every set's TDM enable word and A's increment module zeroes the
    increments; the double-buffered fill and increment that stay early must follow both.
    """
    if not kernel["_HalfPLR"]:
      return []
    masks = []
    if fill.header.itemsSize():
      mask = Module("HalfPLR last-trip TDM disable")
      mask.setItems(fill.header.items())
      fill.header.setItems([])
      masks.append(mask)
    incMask = inc.findNamedItem("graIncrementMask") if inc is not None else None
    if incMask is not None:
      inc.setItems([item for item in inc.items() if item is not incMask])
      masks.append(incMask)
    return masks

  def _dcpTokenSide(self, tc):
    return dcpLdsSide(tc)

  def _dcpCurrentToken(self, kind, tc):
    side = self._dcpTokenSide(tc)
    return getattr(self.states, "lds%sTokenIdx%s" % (kind, side))

  def _dcpAdvanceTokens(self, kind):
    if not self.states.dcpTokenGate:
      return
    for side in ("A", "B"):
      attr = "lds%sTokenIdx%s" % (kind, side)
      stages = self.states.memTokenLdsDcp[side]
      current = getattr(self.states, attr)
      setattr(self.states, attr, stages[1] if current == stages[0] else stages[0])

  def _dcpRelaxThickTextGate(self, kernel, asm):
    """Relax a shared-token DCP gate in emitted assembly.

    s_wait_tensorcnt N permits N outstanding operations; token-separated DCP is
    handled by wait-count insertion.
    """
    gate = decoupledThickGateRelaxation(kernel)
    if gate is None:
      return asm
    if gate.mechanism != DCP_THICK_GATE_TEXT:
      return asm

    lines = asm.splitlines(keepends=True)
    _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(kernel)
    # Only the thick fill is labelled; derive its marker from issue order.
    thickTc = tdmWaveIssueOrder(kernel, "A", "B")[0]
    marker = "DcpEarlyFill%s" % thickTc
    relaxed = gate.tensorcnt

    accepted = set()
    for i, line in enumerate(lines):
      if marker not in line or not line.rstrip().endswith(":"):
        continue
      for j in range(i + 1, len(lines)):
        candidate = lines[j]
        if dcpIsFillLabel(candidate):
          break
        waitMatch = DCP_TENSORCNT_RE.match(candidate)
        if not waitMatch:
          continue
        # Only the first gate belongs to the thick fill; the next drains the thin refill.
        count = int(waitMatch.group(1))
        if count == 0:
          lines[j] = re.sub(r"^(s_wait_tensorcnt\s+)0(\s|$)",
                            r"\g<1>%u\2" % relaxed, candidate, count=1)
          accepted.add(j)
        elif count <= relaxed:
          accepted.add(j)
        break

    # Reject output with no tensor-count gate; otherwise missing patterns pass vacuously.
    if not any(DCP_TENSORCNT_RE.match(l) for l in lines):
      self.setOverflowedResources(kernel, 11)
      return "".join(lines)

    uncovered = dcpThickGateUncoveredSites(lines, marker, relaxed, accepted)
    if uncovered:
      printWarning(
          "%s: uncovered decoupled-PGR thick wait for %s (%d/%d LDS blocks): %s"
          % (getattr(self.states, "kernelName", "?"), thickTc, numLdsBlkA, numLdsBlkB,
             "; ".join("line %d %s" % (i, why) for i, why in uncovered)))
      self.setOverflowedResources(kernel, 11)
    return "".join(lines)

  ##############################################################################
  # packItemsConditional: pack src items into dst items until numPack or searchString is found
  # returns number of items packed
  ##############################################################################
  def _packItemsConditional(self, numPack, srcPackItems, dstPackItems, searchStrings):
    numPacked = 0
    final = False
    finalStr = "pack final end"
    if numPack == 0:
      numPack = 999
    for n in range(numPack):
      if srcPackItems:
        item = srcPackItems.pop(0)
        dstPackItems.append(item)
        numPacked += 1
        itemStr = str(item.comment)
        for string in searchStrings:
          if string in itemStr:
            final = finalStr in itemStr
            # check if the next item is nop or not
            # if nop, pop
            if srcPackItems:
              item = srcPackItems.pop(0)
              if sched_is_nop(item):
                # add nop. Do not count nop
                dstPackItems.append(item)
              else:
                # push back
                srcPackItems.insert(0, item)
            return numPacked, final
    return numPacked, final

  ##############################################################################
  # Interleave A, B pack code based on scheduling order
  # A0,B0,A1,A2,,,B1,B2,.
  ##############################################################################
  def isMFMAIn(self,items):
    for inst in items:
      if sched_is_mfma(inst):
        return True
    return False
  def countAfter2ndMFMA(self,items):
    mfmaCount = 0
    mfmaBlockCount = 0
    after2ndMfma = 0
    after2ndMfmaCountStart = False
    for inst in items:
      if after2ndMfmaCountStart:
        after2ndMfma += 1
      if sched_is_mfma(inst):
        mfmaCount += 1
      if mfmaBlockCount == 0 and mfmaCount == 2:
        # ater reaching the first 2 mfma, start counting after2ndMfma
        after2ndMfmaCountStart = True
    return after2ndMfma
  def insertNopForInterleavePackAB(self,dstPackItems, currPackItems, numA, numB, final, prefetch, mfma):
    waitState = -1
    if prefetch and mfma and not final:
      # prefetch + mfma included case, insert nop
      if (numA > 0 and numB == 0) or (numA == 0 and numB > 0):
        waitState = 4
      else:
        # both numA and numB case
        # nop insertion is determined by number of instruction after 2nd mfma
        # case 1: full interleave case
        #         gather both mfma A and B at once
        #         in this case, the 2nd mfma is referred first.
        #         we need at least 5 instrcutions to avoid inserting nop.
        #         insert nop if number of ist after 2nd mfma is 4 or less
        # case 2: interleave per block
        #         still need to insert nop 0 for mfma and not final
        # parse current pack items
        mfmaCount = 0
        mfmaBlockCount = 0
        after2ndMfma = 0
        after2ndMfmaCountStart = False
        for item in currPackItems:
          if after2ndMfmaCountStart:
            after2ndMfma += 1
          if mfmaBlockCount == 0 and mfmaCount == 2:
            # ater reaching the first 2 mfma, start counting after2ndMfma
            after2ndMfmaCountStart = True
          if sched_is_mfma(item):
            mfmaCount += 1
          else:
            if mfmaCount > 0:
              mfmaBlockCount += 1
            mfmaCount = 0
        if mfmaCount > 0:
          mfmaBlockCount += 1
        if mfmaBlockCount == 1 and after2ndMfma <= 4:
          # need at least 5 instruction in mfmaBlockCount==1 case (full interleave case)
          waitState = 4 - after2ndMfma
        elif mfmaBlockCount >= 2 and mfmaCount == 2:
          # interleave case, we still need nop 0
          waitState = 0

    if waitState >= 0:
      dstPackItems.append(SNop(waitState=waitState, comment="nop for x32f emulation"))

  def _interleavePackAB(self, kernel, packAItems, packBItems, dstPackItems, prefetch=False, searchStrings=["__TF32_1", "__TF32_2"]):
    carryOverPackItems = []
    while packAItems or packBItems:
      tmpPackItems = []
      numA, finalA = self._packItemsConditional(0, packAItems, tmpPackItems, searchStrings)
      numB, finalB = self._packItemsConditional(0, packBItems, tmpPackItems, searchStrings)
      final = finalA or finalB
      mfma = self.isMFMAIn(tmpPackItems)
      if numA > 0 and numB > 0:
        # both A and B exist, add to dst
        dstPackItems += tmpPackItems
        self.insertNopForInterleavePackAB(dstPackItems, tmpPackItems, numA, numB, final, prefetch, mfma)
      elif (numA > 0 and numB == 0) or (numA == 0 and numB > 0):
        doInterleave = True
        # no Treg (means use tmp reg) case, we use same tmp reg and cannot interleave same side
        if numA > 0 and not (self.states.a.useDirect32XEmulationThis and self.states.a.useDirect32XEmulationNext):
          doInterleave = False
        if numB > 0 and not (self.states.b.useDirect32XEmulationThis and self.states.b.useDirect32XEmulationNext):
          doInterleave = False

        # only one side
        if (not final):
          # if we already have 2 items in carry over, we interleave the current item with the previous iteration
          if len(carryOverPackItems) == 2:
            # previous iter 1st half (not final)
            dstPackItems += carryOverPackItems.pop(0)
            # current iter 1st half
            dstPackItems += tmpPackItems
            # previous iter 2nd half (not final)
            dstPackItems += carryOverPackItems.pop(0)
            if prefetch and mfma:
              # add s_nop 1
              dstPackItems.append(SNop(waitState=1, comment="nop for x32f emulation"))
          else:
            # carry over current item to the next iteration
            carryOverPackItems.append(tmpPackItems)
        else:
          # final case
          # carry over should start from non final
          if len(carryOverPackItems) == 0:
            dstPackItems += tmpPackItems
          else:
            # carry over current item to the next iteration
            carryOverPackItems.append(tmpPackItems)
        if not doInterleave:
          # interleave disabled case, force to add to dst
          while len(carryOverPackItems) :
            item = carryOverPackItems.pop(0)
            dstPackItems += item
            if self.isMFMAIn(item):
              numAfter = self.countAfter2ndMFMA(item)
              # add s_nop for MFMA for the remaining items
              if numAfter <= 4:
                dstPackItems.append(SNop(waitState=4-numAfter, comment="nop for x32f emulation"))

    # add remaining carry over items
    while len(carryOverPackItems) > 0:
      item = carryOverPackItems.pop(0)
      # add back to dst
      dstPackItems += item
      mfma = self.isMFMAIn(item)
      # nop insert for MFMA4x4 (for prefetch/tail loop)
      if mfma:
        numAfter = self.countAfter2ndMFMA(item)
        # add s_nop for MFMA for the remaining items
        if numAfter <= 4:
          dstPackItems.append(SNop(waitState=4-numAfter, comment="nop for x32f emulation"))

  ##############################################################################
  # Schedule work into the each unroll loop iteration
  # localReadCode is the local reads for this loop iteration
  #  (returned by localReadDo). The instructions in localReadCode
  #  will retain their relative order, but may be interleaved
  #  with instructions from otherCode.

  # globalReadCode is the 'other' buffer loads and addr increments
  # localWriteCode is the 'other' local writes
  #  to schedule in with the ds reads.  The instructions
  #  will retain their relative order, but may be interleaved
  #  with instructions from localReadCode.

  # pointerCode contains local pointer changes (if needed)
  # waitCode contains s_waitcnt before macs.
  #   - Cannot be "" or None
  #   - may be empty Module if not waiting is desired (perhaps for debug)
  #   - may be multiple instructions (ConservativeWaitCnt)
  #   - typically is a single SWaitCnt.  This routine will
  #     modify the dscnt to account for any scheduling decisions.
  #     If this is not desired, add the waitCnt to pointerCode and
  #     set waitCode to an empty module
  # macIterCode contains the mac iters.  May be a macro call.
  #
  # returns: a Module with the combined, optimally scheduled
  #  localReadCode + otherCode
  ##############################################################################
  def _makeSubIterSchedule(self, kernel, tPA, tPB, localReadCode, iteration, pointerLWCode, pointerLRCode, waitCode, macIterCode, \
      waitLWCode = Module(), syncCode = Module(), packCode = Module(), packPreCode = Module(), prevIterCode = Module(), localReadCodeSecondHalf = Module(), NLLlast = False, \
                   tailloopInNll = False, isNLLorNGLL=False):

    iterCode = Module()
    globalReadCode       = deepcopy(self.codes.perIterGlobalRead[iteration])
    localWriteCodeCounts = self.codes.perIterLocalWrite[iteration][0]
    localWriteCode       = self.codes.perIterLocalWrite[iteration][1]
    isBarrier            = kernel["LoopIters"] - self.states.numItersPLR
    if self.states.doFullPackCodePrefetch and kernel["ForceUnrollSubIter"]:
      # hack for doFullPackCodePrefetch and SubIter
      # move isBarrier 1 iter ahead (calculate isBarrier based on syncPlrMfmaIndex)
      isBarrier = self.states.syncPlrMfmaIndex // self.states.numMfmaPerIter
    hasLocalRead = countLocalRead(localReadCode)
    scheduleIterAlg = self.states.scheduleIterAlg
    # ForceUnrollSubIter + single buffer: next-loop local reads refill sub-tile 0 of
    # buffer X0 while the last MFMAs still read sub-tile 1. When one local read spans
    # more tile elements than a sub-tile (lrvwTile > MIWaveTile/numSubTiles), it also
    # overwrites sub-tile 1 (WAR), so the reads must be issued after the MFMAs.
    def _nextLoopReadSpansSubTiles(lrvwTile, waveTile):
      return lrvwTile > waveTile // kernel["numSubTiles"]
    deferNextLoopReadsWAR = kernel["ForceUnrollSubIter"] and self.states.numVgprBuffer == 1 \
                            and not kernel["UseF32XEmulation"] \
                            and (_nextLoopReadSpansSubTiles(self.states.lrvwTileA, kernel["MIWaveTile"][0]) \
                                 or _nextLoopReadSpansSubTiles(self.states.lrvwTileB, kernel["MIWaveTile"][1]))
    if (NLLlast and tailloopInNll):
      # use scheduleIterAlg = 0 for NLLlast and tailloopInNll case
      scheduleIterAlg = 0
    # Default schedule is other, local reads, then local writes:
    if scheduleIterAlg == 0:
      # simple schedule, just add the modules in-order
      if kernel["_HalfPLR"]:
        # A/B packing is still illegal for HalfPLR. MXBlock=MI_K splat v_perm
        # is emitted next to the consuming WMMA in mfmaIter, not in packMXSA/B.
        if len(packCode.flatitems()) != 0:
          for it in packCode.items():
            name = getattr(it, "name", "") or ""
            if name.startswith("packMXSA") or name.startswith("packMXSB"):
              continue
            leftover = it.flatitems() if sched_is_module(it) else [it]
            assert len(leftover) == 0, "A/B pack code should be empty for half PLR case"
        if kernel["PrefetchGlobalRead"] < 2:
          iterCode.add(globalReadCode)
        iterCode.add(waitLWCode)
        iterCode.add(syncCode)
        iterCode.add(localReadCode)
        iterCode.add(localWriteCode)
        iterCode.add(waitCode)
        iterCode.add(packPreCode)
        iterCode.add(packCode)
        macCnt = countMFMA(macIterCode)
        assert macCnt % 2 == 0, "HalfPLR does not support odd number of matrix instructions"
        macToSchedule = macCnt // 2
        macItems = macIterCode.flatitems()
        while macItems:
          item = macItems.pop(0)
          iterCode.add(item)
          macsThisItem = countMFMA(item)
          if macsThisItem:
            assert macsThisItem==1, "Scheduler assumes 1 mac per item"
            macToSchedule -= 1
            if macToSchedule == 0:
              break
        iterCode.add(localReadCodeSecondHalf.popFirstItem())
        # when HalfPLR == 3, we need to add mac before the second half of LR of B (the inner tile index for mac)
        if kernel["_HalfPLR"] == 3:
          iterCode.addItems(macItems)
          iterCode.add(localReadCodeSecondHalf)
          macItems = []
        iterCode.add(pointerLWCode)
        iterCode.add(pointerLRCode)
        if kernel["PrefetchGlobalRead"] >= 2: 
          iterCode.add(globalReadCode)
        # add rest of the mac here
        iterCode.addItems(macItems)
      else:
        if(kernel["PrefetchGlobalRead"] >= 2):
          iterCode.add(waitLWCode)
          iterCode.add(syncCode)
          iterCode.add(localReadCode)
          iterCode.add(localWriteCode)
          iterCode.add(pointerLWCode)
          iterCode.add(pointerLRCode)
          # PLR=0 + NoLdsWriteCode: drain dscnt before async LDS write to avoid
          # self-wave WAR (ds_load vs tensor_load_to_lds/DTL on the same buffer).
          if not self.states.numItersPLR and kernel["NoLdsWriteCode"]:
            iterCode.add(waitCode)
            iterCode.add(globalReadCode)
          else:
            iterCode.add(globalReadCode)
            iterCode.add(waitCode)
          # packPreCode is only non-empty for the XF32 transpose (v_swap in packPre); a no-op otherwise.
          iterCode.add(packPreCode)
          iterCode.add(packCode)
          iterCode.add(macIterCode)
        else:
          iterCode.add(globalReadCode)
          iterCode.add(waitLWCode)
          iterCode.add(syncCode)
          iterCode.add(localReadCode)
          iterCode.add(localWriteCode)
          iterCode.add(pointerLWCode)
          iterCode.add(pointerLRCode)
          iterCode.add(waitCode)
          iterCode.add(packPreCode)
          iterCode.add(packCode)
          iterCode.add(macIterCode)
    elif scheduleIterAlg == 1:
      iterCode.add(waitLWCode)
      iterCode.add(syncCode)

      deferNextLoopReads = (deferNextLoopReadsWAR
                            and self.states.numItersPLR and iteration >= isBarrier)
      deferredReadItems = []

      # simple algorithm - do half the reads first:
      # TODO: remove this half logic after stinkytofu works.
      readsToSchedule = countLocalRead(localReadCode) / 2
      #localReadCode.prettyPrint()
      readItems = localReadCode.flatitems()
      if not deferNextLoopReads:
        while readItems:
          item = readItems.pop(0)
          #print "readsToSchedule=", readsToSchedule, "item=", item
          item.name += " iter%s"%(iteration)  # tag for group
          iterCode.add(item)
          readsThisItem = countLocalRead(item)
          if readsThisItem:
            assert readsThisItem==1, "Scheduler assumes 1 read per item"
            readsToSchedule = readsToSchedule - 1
            if readsToSchedule == 0:
              break
      else:
        deferredReadItems = readItems
        readItems = []

      iterCode.add(globalReadCode)

      # add rest of the reads here
      for item in readItems:
        iterCode.add(item)

      if kernel["1LDSBuffer"]:
        if localWriteCode.itemsSize() > 0:
          barrier = Module()
          barrier.addComment0("1 LDS buffer: read-sync-write")
          barrier.add(SWaitCnt(dscnt=0, comment=""))
          _barrier = SBarrier()
          barrier.add(_barrier)
          iterCode.add(barrier)

      #move down write to be the last
      iterCode.add(localWriteCode)
      # tack on the pointer and mac code:
      iterCode.add(pointerLWCode)
      iterCode.add(pointerLRCode)
      iterCode.add(waitCode)
      iterCode.add(packPreCode)
      iterCode.add(packCode)
      iterCode.add(macIterCode)
      # Flush deferred next-loop reads after MFMAs
      for item in deferredReadItems:
        iterCode.add(item)
    elif scheduleIterAlg == 2:
    # SIA2 use only 1 iteration and separate compute and fetch by raising compute priority
    # 2 workgroup interleave, while WG0/WG1 doing compute, WG1/WG0 doing fetch
    # EPS need to be 1, or valu instruction will break interleave
      iterCode.add(globalReadCode)
      iterCode.add(waitLWCode)
      iterCode.add(syncCode)
      iterCode.add(localReadCode)
      iterCode.add(waitCode)
      packCode.add(packPreCode)

      # interleave pack code
      # BF16 or FP16: each packCode is for one 32-bit reg,  1 packing inst: half-to-single x1
      # INT8        : each packCode is for one 32-bit regs, 3 packing inst: byte-to-half x2 + half-to-single x1
      packCounts = CostModel.packInstructionsPerIter(
        kernel, self.states.asmCaps, self.states.archCaps,
        iteration=iteration,
        lrvwTileA=self.states.lrvwTileA, lrvwTileB=self.states.lrvwTileB,
        numReadsIterCoalescedA=self.states.numReadsIterCoalescedA,
        numReadsIterCoalescedB=self.states.numReadsIterCoalescedB,
        lrvwTileMetadata=self.states.lrvwTileMetadata,
        applyConvertAfterDS=False, computeMXMeta=False)
      instPerPackA = packCounts.A
      instPerPackB = packCounts.B
      packItems = []
      for iui in range(kernel["InnerUnroll"]):
        packINtems = [ [] for j in range(max(self.states.numReadsIterCoalescedA,self.states.numReadsIterCoalescedB)) ]
        packA = packCode.findNamedItem("packA_I%s"%(iui))
        packB = packCode.findNamedItem("packB_I%s"%(iui))
        # In case localReadDo not generate pack Module
        # and findNamedItem will return None type
        # TODO: let all type have pack Module
        if not packA:
          packA = Module()
        packAItems = packA.flatitems()
        if not packB:
          packB = Module()
        packBItems = packB.flatitems()
        if packAItems:
          for j in range(self.states.numReadsIterCoalescedA):
            for n in range(instPerPackA):
              packINtems[j].append(packAItems.pop(0))
        if packBItems:
          for j in range(self.states.numReadsIterCoalescedB):
            for n in range(instPerPackB):
              packINtems[j].append(packBItems.pop(0))
        while packAItems:
          for j in range(self.states.numReadsIterCoalescedA):
            for n in range(instPerPackA):
              packINtems[j].append(packAItems.pop(0))
        while packBItems:
          for j in range(self.states.numReadsIterCoalescedB):
            for n in range(instPerPackB):
              packINtems[j].append(packBItems.pop(0))
        for j in range(max(self.states.numReadsIterCoalescedA,self.states.numReadsIterCoalescedB)):
          packItems += packINtems.pop(0)

      macIterItems = macIterCode.flatitems()
      # pop the first code which is s_nop 1 for packing
      item = macIterItems.pop(0) if sched_is_nop(macIterItems[0]) else None

      numMfmaPerIter = self.states.numMfmaPerIter
      curPackIdx = 0
      packAIdx = 0
      packBIdx = 0

      for i in range(numMfmaPerIter):
        if packItems:
          # how many pack have to be done
          # calculate the data index of this mfma used for A and B
          # if i // kernel["MIWaveTile"][0]==0, mfma will use new A (need to take iu into account)
          # if i % kernel["MIWaveTile"][0]==0, mfma will use new B
          packAIdx += instPerPackA if i//(kernel["MIWaveTileA"]+kernel["MIWaveTileA"]*kernel["MIWaveTileB"]*(i//(kernel["MIWaveTileA"]*kernel["MIWaveTileB"]))) == 0 else 0
          packBIdx += instPerPackB if i % kernel["MIWaveTileA"] == 0 else 0
          # blockWidth < 1, means 0.5 or 0.25 (BF,H,Int8)
          if self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]:
            packAIdx = packAIdx if tPA["bpe"] < 4 and not kernel["UnrollMajorLDSA"] else 0
            packBIdx = packBIdx if tPB["bpe"] < 4 and not kernel["UnrollMajorLDSB"] else 0
          else:
            packAIdx = packAIdx if tPA["localReadInstruction"].blockWidth == 0.25 else 0
            packBIdx = packAIdx if tPB["localReadInstruction"].blockWidth == 0.25 else 0

          numPack = (packAIdx + packBIdx)
          iterCode.addComment0("pack scheduling: packAIdx:%u, packBIdx:%u" %(packAIdx,packBIdx))
          # we put 2 pack in each mfma, "2" means A & B
          if packItems:
            for j in range(instPerPackA):
              iterCode.add(packItems.pop(0))
              curPackIdx += 1
          if packItems:
            for j in range(instPerPackB):
              iterCode.add(packItems.pop(0))
              curPackIdx += 1
          # since packed register need to wait 2 quad cycle to finish packing
          # we insert pack instruction if we can, or s_nop
          while curPackIdx < numPack+2:
            if packItems:
              for j in range(instPerPackA):
                iterCode.add(packItems.pop(0))
                curPackIdx += 1
              for j in range(instPerPackB):
                iterCode.add(packItems.pop(0))
                curPackIdx += 1
            else:
              iterCode.add(SNop(waitState=0, comment="VALU packing writes to be consumed by matrix instruction"))
              curPackIdx += 1
        if i == 0:
          if not packItems:
            tmpVgpr = self.vgprPool.checkOut(1, tag="_makeSubIterSchedule_tmpVgpr")
            iterCode.add(VMovB32(dst=vgpr(tmpVgpr), src="0x0", comment="valu operation to have different priority"))
            self.vgprPool.checkIn(tmpVgpr)
          iterCode.add(SSetPrior(prior=3, comment="Raise priority while processing macs"))
        item = macIterItems.pop(0)
        iterCode.add(item)
      while macIterItems:
        iterCode.add(macIterItems.pop(0))

      iterCode.add(SSetPrior(prior=1, comment="Raise priority while processing macs"))
      if kernel["1LDSBuffer"]:
        barrier = Module()
        barrier.addComment0("1 LDS buffer: read-sync-write")
        barrier.add(SWaitCnt(dscnt=0, comment=""))
        _barrier = SBarrier()
        barrier.add(_barrier)
        iterCode.add(barrier)
      iterCode.add(localWriteCode)
      iterCode.add(pointerLWCode)
      iterCode.add(pointerLRCode)
      iterCode.add(SSetPrior(prior=2, comment="Raise priority while processing macs"))
    elif scheduleIterAlg == 3:
      oneBufferScheduling = self.states.oneBufferScheduling
      iterCode.addComment0(" grEndMfmaIndex:%u, lwStartMfmaIndex:%u, lwEndMfmaIndex:%u "\
                          %(self.states.grEndMfmaIndex, self.states.lwStartMfmaIndex, self.states.lwEndMfmaIndex))
      commentsync1Lds = ", sync1LdsMfmaIndex:%u"%self.states.sync1LdsMfmaIndex if oneBufferScheduling else ""
      iterCode.addComment0(" numMfmaForLR:%u, syncPlrMfmaIndex:%u %s"\
                           %(self.states.numMfmaForNextLoopLR, self.states.syncPlrMfmaIndex, commentsync1Lds))
      #####
      # Prepare and Assign parameter
      ####
      if iteration == 0:
        self.localReadsVacancy = []
        self.localReadsWait = [ [] for j in range(kernel["LoopIters"])]
      self.localReadsWait[iteration] = waitCode
      numMfmaPerIter = self.states.numMfmaPerIter
      writeItems = list(localWriteCode.items())
      macIterItems = macIterCode.flatitems()
      skipLocalWriteWaitcnt = 0
      localReadsWaitcnt = 0
      localReadsIssuedInThisIter = 0
      curPackIdx = 0
      packAIdx = 0
      packBIdx = 0
      packMXSAIdx = 0
      packMXSBIdx = 0
      packMIdx = 0

      schedulePackConsiderMetadata = kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]
      numPackedA = 0
      numPackedB = 0
      numPackedM = 0
      pointerLWCodeInserted = False
      PointerLRCodeItems = pointerLRCode.flatitems()
      lenPointerLRCode = 0
      # count number of PointerLRCode (excluding comment)
      for item in PointerLRCodeItems:
        if sched_is_instruction(item):
          lenPointerLRCode += 1
      #####
      # Prepare localReadCode
      ####
      localReadCodeAB = Module()
      for iui in range(kernel["InnerUnroll"]):
        localReadCodeA = localReadCode.findNamedItem("LocalReadDoA_I%s"%(iui))
        localReadCodeB = localReadCode.findNamedItem("LocalReadDoB_I%s"%(iui))
        localReadCodeMXSA = localReadCode.findNamedItem("LocalReadDoMXSA_I%s"%(iui))
        localReadCodeMXSB = localReadCode.findNamedItem("LocalReadDoMXSB_I%s"%(iui))
        localReadCodeM = localReadCode.findNamedItem("LocalReadDoMetadata_I%s"%(iui))
        # In case localReadDo not generate localReadCode Module
        # and findNamedItem will return None type
        # TODO: findNamedItem return Module() if not found
        if not localReadCodeA:
          localReadCodeA = Module()
        if not localReadCodeB:
          localReadCodeB = Module()
        if not localReadCodeMXSA:
          localReadCodeMXSA = Module()
        if not localReadCodeMXSB:
          localReadCodeMXSB = Module()
        if not localReadCodeM:
          localReadCodeM = Module()

        if localReadCodeA.items():
          localReadCodeAB.add(localReadCodeA.popFirstItem())
        if localReadCodeMXSA.items():
          localReadCodeAB.add(localReadCodeMXSA.popFirstItem())
        if localReadCodeMXSB.items():
          localReadCodeAB.add(localReadCodeMXSB.popFirstItem())
        if localReadCodeM.items():
          localReadCodeAB.add(localReadCodeM.popFirstItem())
        if localReadCodeB.items():
          localReadCodeAB.add(localReadCodeB.popFirstItem())

        if localReadCodeA.itemsSize():
          localReadCodeAB.addItems(localReadCodeA.popFirstNItems(localReadCodeA.itemsSize()))
        if localReadCodeMXSA.itemsSize():
          localReadCodeAB.addItems(localReadCodeMXSA.popFirstNItems(localReadCodeMXSA.itemsSize()))
        if localReadCodeMXSB.itemsSize():
          localReadCodeAB.addItems(localReadCodeMXSB.popFirstNItems(localReadCodeMXSB.itemsSize()))
        if localReadCodeM.itemsSize():
          localReadCodeAB.addItems(localReadCodeM.popFirstNItems(localReadCodeM.itemsSize()))
        if localReadCodeB.itemsSize():
          localReadCodeAB.addItems(localReadCodeB.popFirstNItems(localReadCodeB.itemsSize()))

      localReadItems = localReadCodeAB.flatitems()
      localReadItemsThisLoop = localReadItems if iteration < isBarrier else []
      localReadItemsNextLoop = localReadItems if iteration >= isBarrier else []

      #####
      # Prepare pack Code                for B:
      # since the mfma reuse B first =>    for A: mfma[A][B]
      # we need 1 vector A and 1 vector B for first mfma
      # then we prepare remaining A, then remaining B
      # BF16 or FP16: each packCode is for one 32-bit reg,  1 packing inst: half-to-single x1
      # INT8        : each packCode is for one 32-bit regs, 3 packing inst: byte-to-half x2 + half-to-single x1
      ####
      # mxUnit{A,B} are also consumed by the pack-scheduling loop below
      # (packMXS{A,B}Idx gating), so keep them in the writer; the cost model
      # recomputes them internally for the MX-scale pack counts.
      mxUnitA = kernel["MatrixInstK"] // kernel["ProblemType"]["MXBlockA"] if kernel["ProblemType"]["MXBlockA"] else 0
      mxUnitB = kernel["MatrixInstK"] // kernel["ProblemType"]["MXBlockB"] if kernel["ProblemType"]["MXBlockB"] else 0
      packCounts = CostModel.packInstructionsPerIter(
        kernel, self.states.asmCaps, self.states.archCaps,
        iteration=iteration,
        lrvwTileA=self.states.lrvwTileA, lrvwTileB=self.states.lrvwTileB,
        numReadsIterCoalescedA=self.states.numReadsIterCoalescedA,
        numReadsIterCoalescedB=self.states.numReadsIterCoalescedB,
        lrvwTileMetadata=self.states.lrvwTileMetadata,
        applyConvertAfterDS=True, computeMXMeta=True)
      instPerPackA = packCounts.A
      instPerPackB = packCounts.B
      instPerPackMXSA = packCounts.mxsA
      instPerPackMXSB = packCounts.mxsB
      instPerPackM = packCounts.m
      packItems = []
      packItemsA = []
      packItemsB = []
      packItemsMXSA = []
      packItemsMXSB = []
      packItemsM = []
      packPreItems = []
      packPreItemsA = []
      packPreItemsB = []
      scheduleTF32Emu = kernel["UseF32XEmulation"]
      maxReadIterCoal = max(self.states.numReadsIterCoalescedA, self.states.numReadsIterCoalescedB, self.states.numReadsIterCoalescedMetadata, \
                            self.states.numReadsIterCoalescedMXSA, self.states.numReadsIterCoalescedMXSB)
      for iui in range(kernel["InnerUnroll"]):
        packINtems = [ [] for j in range(maxReadIterCoal) ]
        packINtemsA = packINtems
        packINtemsB = packINtems
        packINtemsMXSA = packINtems
        packINtemsMXSB = packINtems
        packINtemsM = packINtems
        if schedulePackConsiderMetadata:
          packINtemsA    = [ [] for j in range(maxReadIterCoal) ]
          packINtemsB    = [ [] for j in range(maxReadIterCoal) ]
          packINtemsMXSA = [ [] for j in range(maxReadIterCoal) ]
          packINtemsMXSB = [ [] for j in range(maxReadIterCoal) ]
          packINtemsM    = [ [] for j in range(maxReadIterCoal) ]

        # Add pack pre and pack code (put pack pre first)
        # They can be in either packCode or packPreCode)
        packA = packCode.findNamedItem("packA_I%s Pre"%(iui))
        packB = packCode.findNamedItem("packB_I%s Pre"%(iui))
        #TODO: do we nned packPreMXSA?
        packMXSA = packCode.findNamedItem("packMXSA_I%s"%(iui))
        packMXSB = packCode.findNamedItem("packMXSB_I%s"%(iui))
        packA2 = packCode.findNamedItem("packA_I%s"%(iui))
        packB2 = packCode.findNamedItem("packB_I%s"%(iui))
        packM = packCode.findNamedItem("packMetadata_I%s"%(iui))
        packPreA = Module()
        packPreB = Module()
        if packPreCode != None:
          packPreA = packPreCode.findNamedItem("packA_I%s Pre"%(iui))
          packPreB = packPreCode.findNamedItem("packB_I%s Pre"%(iui))
          packPreA2 = packPreCode.findNamedItem("packA_I%s"%(iui))
          packPreB2 = packPreCode.findNamedItem("packB_I%s"%(iui))
          if not packPreA:
            packPreA = Module()
          if packPreA2:
            packPreA.add(packPreA2)
          if not packPreB:
            packPreB = Module()
          if packPreB2:
            packPreB.add(packPreB2)
        # In case localReadDo not generate pack Module
        # and findNamedItem will return None type
        # TODO: let all type have pack Module
        if not packA:
          packA = Module()
        if packA2:
          packA.add(packA2)
        packAItems = packA.flatitems()
        if not packB:
          packB = Module()
        if packB2:
          packB.add(packB2)
        packBItems = packB.flatitems()
        if not packMXSA:
          packMXSA = Module()
        packMXSAItems = packMXSA.flatitems()
        if not packMXSB:
          packMXSB = Module()
        packMXSBItems = packMXSB.flatitems()
        if not packM:
          packM = Module()
        packMItems = packM.flatitems()
        if not packPreA:
          packPreA = Module()
          packPreB = Module()
        packPreAItems = packPreA.flatitems()
        if not packPreB:
          packPreB = Module()
        packPreBItems = packPreB.flatitems()

        if packAItems:
          if kernel["ConvertAfterDS"] and kernel["ProblemType"]["DataTypeA"].isAnyFloat8():
            for n in range(instPerPackA):
              packINtemsA[0].append(packAItems.pop(0))
          else:
            for j in range(self.states.numReadsIterCoalescedA):
              for n in range(instPerPackA):
                packINtemsA[j].append(packAItems.pop(0))

        if packMXSAItems:
          for j in range(self.states.numReadsIterCoalescedMXSA):
            for n in range(instPerPackMXSA):
              packINtemsMXSA[j].append(packMXSAItems.pop(0))

        if packMXSBItems:
          for j in range(self.states.numReadsIterCoalescedMXSB):
            for n in range(instPerPackMXSB):
              packINtemsMXSB[j].append(packMXSBItems.pop(0))

        if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
          for j in range(self.states.numReadsIterCoalescedMetadata):
            for n in range(ceil(instPerPackM)):
              if packMItems:
                packINtemsM[j].append(packMItems.pop(0))
              else:
                break

        if packBItems:
          if kernel["ConvertAfterDS"] and kernel["ProblemType"]["DataTypeB"].isAnyFloat8():
            for n in range(instPerPackB):
              packINtemsB[0].append(packBItems.pop(0))
          else:
            for j in range(self.states.numReadsIterCoalescedB):
              for n in range(instPerPackB):
                packINtemsB[j].append(packBItems.pop(0))

        if scheduleTF32Emu:
          instPerPackA = len(packAItems)
          instPerPackB = len(packBItems)
          firstDone = False
          # Gather A, B Pre conversion code based on scheduling order
          self._interleavePackAB(kernel, packPreAItems, packPreBItems, packPreItems, prefetch=True, searchStrings=["__TF32_1", "__TF32_2"])
          # Gather A, B conversion code based on scheduling order
          self._interleavePackAB(kernel, packAItems, packBItems, packItems, prefetch=True, searchStrings=["__TF32_1", "__TF32_2"])

        else:
          while packAItems or packMXSAItems:
            if kernel["ConvertAfterDS"] and kernel["ProblemType"]["DataTypeA"].isAnyFloat8():
              for n in range(instPerPackA):
                if packAItems:
                  packINtemsA[0].append(packAItems.pop(0))
                else:
                  break
            else:
              for j in range(self.states.numReadsIterCoalescedA):
                for n in range(instPerPackA):
                  if packAItems:
                    packINtemsA[j].append(packAItems.pop(0))
                  else:
                    break
            if packMXSAItems:
              for j in range(self.states.numReadsIterCoalescedMXSA):
                for n in range(instPerPackMXSA):
                  if packMXSAItems:
                    packINtemsMXSA[j].append(packMXSAItems.pop(0))
                  else:
                    break
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            while packMItems:
              for j in range(self.states.numReadsIterCoalescedMetadata):
                for n in range(ceil(instPerPackM)):
                  if packMItems:
                    packINtemsM[j].append(packMItems.pop(0))
                  else:
                    break
          while packMXSBItems or packBItems:
            if kernel["ConvertAfterDS"] and kernel["ProblemType"]["DataTypeB"].isAnyFloat8():
              for n in range(instPerPackB):
                if packBItems:
                  packINtemsB[0].append(packBItems.pop(0))
                else:
                  break
            else:
              for j in range(self.states.numReadsIterCoalescedB):
                for n in range(instPerPackB):
                  if packBItems:
                    packINtemsB[j].append(packBItems.pop(0))
                  else:
                    break
            if packMXSBItems:
              for j in range(self.states.numReadsIterCoalescedMXSB):
                for n in range(instPerPackMXSB):
                  if packMXSBItems:
                    packINtemsMXSB[j].append(packMXSBItems.pop(0))
                  else:
                    break

        for j in range(maxReadIterCoal):
          if schedulePackConsiderMetadata:
            packItemsA    += packINtemsA.pop(0)
            packItemsB    += packINtemsB.pop(0)
            packItemsMXSA += packINtemsMXSA.pop(0)
            packItemsMXSB += packINtemsMXSB.pop(0)
            packItemsM    += packINtemsM.pop(0)
          elif not scheduleTF32Emu:
            packItems += packINtems.pop(0)

        if schedulePackConsiderMetadata:
          packItems = packItemsA + packItemsB + packItemsMXSA + packItemsMXSB + packItemsM

      packPreItemsThisLoop = packPreItems if iteration < isBarrier else []
      # no need to generate pack Pre code for next loop in NLL last case (no next loop)
      packPreItemsNextLoop = packPreItems if iteration >= isBarrier and (not NLLlast) else []
      packPreItems = packPreItemsThisLoop + packPreItemsNextLoop
      #####
      # Prepare pack Pre Code
      # So far, this is for TF32 Emulation wider local read tranpose code (v_swap_b32) only
      numPackPre = len(packPreItems)
      doPackPreSchedule = numPackPre > 0
      addWaitForPack = True
      if doPackPreSchedule:
        startPrePackIndex = min(self.states.numMfmaForNextLoopLR + 1, numMfmaPerIter - 1)
        if self.states.doFullPackCodePrefetch and kernel["ForceUnrollSubIter"] and (iteration >= isBarrier or iteration == 1):
          # full pack code + subIter prefetch case
          # ItemsThisLoop case: start after local read
          # ItemsNextLoop case: local read is moved 1 iter ahead. Start pack scheduling from i = 0
          startPrePackIndex = 0
          if iteration == 1:
            # wait at start is not needed for B
            addWaitForPack = False
        numMfmaForPrePack = numMfmaPerIter - startPrePackIndex
        numPackPreInstPerMfma = numPackPre // numMfmaForPrePack
        numPackPreInstMod = numPackPre % numMfmaForPrePack
        mfmaAdjust = 0

      # remove s_nop for packing
      # we will add s_nop if needed
      if macIterItems:
        if sched_is_nop(macIterItems[0]):
          macIterItems.pop(0)

      ####
      # scheduled local read to previous iterations
      ####
      if kernel["ClusterLocalRead"]:
        for vacancy in self.localReadsVacancy:
          # {"items","latencyLeft","atIter","atMfmaIndex","noReadsAtThisIter"}
          for localRead in list(localReadItemsThisLoop):
            if vacancy["latencyLeft"] >= sched_rocisa_view(localRead).issueLatency() * 2:
              vacancy["latencyLeft"] -= sched_rocisa_view(localRead).issueLatency() * 2
              vacancy["items"].add(localRead)
              localReadItemsThisLoop.remove(localRead)
              if vacancy["atMfmaIndex"] > self.states.sync1LdsMfmaIndex and oneBufferScheduling:
                self.setOverflowedResources(kernel, 5)
              # update waitCnt
              if self.states.numItersPLR:
                for readsIter in range(vacancy["atIter"], iteration + self.states.numItersPLR):
                  if (vacancy["atMfmaIndex"] % numMfmaPerIter == 0 or readsIter != vacancy["atIter"]) and \
                      (vacancy["noReadsAtThisIter"] or readsIter <= vacancy["atIter"] + self.states.numItersPLR):
                    if sched_is_waitcnt(self.localReadsWait[readsIter]):
                      self.localReadsWait[readsIter].dscnt += 1
            else:
              # make sure the localread sequence remain the same
              vacancy["latencyLeft"] = 0
      numReadsInst = len(localReadItemsThisLoop) if iteration < isBarrier else len(localReadItemsNextLoop)

      # Add space to avoid LR FIFO stall
      # lrStallLatencyBuffer:
      # 40 quad-cycle - 4 x miLatency for b128
      # 20 quad-cycle - 4 x miLatency for b64 (equal to one miLatency)
      # 10 quad-cycle - 4 x miLatency for b32 (no stall)
      # so no stall happen for b64/b32/b16
      if iteration == 0:
        self.localReadThisLoopFIFO = []
        self.localReadNextLoopFIFO = []
      def checkLocalReadFIFOFull(currentMFMA, fifo, lrItems, numLR, numLREven):
        numWaves = kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1] * kernel["LocalSplitU"]
        if numLREven >= 1.0:
          numToBeSched = max(ceil(numLREven), numLR)
          for n in range(numToBeSched):
            if len(lrItems) <= n:
              break
            item = lrItems[n]
            if not sched_is_ds_load_b128(item):
              continue
            if len(fifo) < (16 / numWaves):
              fifo.append(currentMFMA)
            else:
              fifo.pop(0)
              fifo.append(currentMFMA)
          return numToBeSched
        numToBeIssued = 0
        for n in range(numLR):
          if len(lrItems) <= n:
            break
          item = lrItems[n]
          if not sched_is_ds_load_b128(item):
            numToBeIssued += 1
            continue
          # The FIFO length is 16 so that each wave has 16/numWaves buffer.
          lrStallLatencyBuffer = 40 - ((16 / numWaves) * self.states.miLatency)
          if len(fifo) < (16 / numWaves):
            fifo.append(currentMFMA)
          else:
            oldMFMA = fifo[0]
            if (currentMFMA - oldMFMA) * self.states.miLatency >= lrStallLatencyBuffer:
              fifo.pop(0)
              fifo.append(currentMFMA)
            else:
              break
          numToBeIssued += 1
        return numToBeIssued

      insertedPackA = 0
      insertedPackB = 0
      insertedPackM = 0

      def hasDependency(lr: DSLoadInstruction, inst: Instruction) -> bool:
        # The LDS load may be a LogicalLeaf inside a flipped region (ds_load is
        # migrated); read its rocisa view so .dst resolves byte-identically to the
        # pre-flip tree (ds_load leaves keep rocisaInst -> sched_rocisa_view).
        lr = sched_rocisa_view(lr)
        lrDataReg = lr.dst

        # The matrix-mul family (mfma / smfma / mxmfma) is NOT read via
        # sched_rocisa_view: a flipped matrix instruction is a pure-logical leaf
        # with no rocisaInst, so sched_rocisa_view returns it unchanged and .a/.b
        # would AttributeError. Read its source operands through the sched_src_regs
        # seam instead (the leaf's schedSrcRegs, or the rocisa .a/.b list trial-off
        # / on the lazy path) -- byte-identical either way.
        if sched_is_mfma(inst) or sched_is_smfma(inst) or sched_is_mxmfma(inst):
          srcRegs = sched_src_regs(inst)
        else:
          inst = sched_rocisa_view(inst)
          srcRegs = inst.srcs if hasattr(inst, 'srcs') else []

        return any((lrDataReg & r) for r in srcRegs if sched_is_register_container(r))

      def hasAnyDependency(lr: DSLoadInstruction, insts: List[Instruction]):
        return any(hasDependency(lr, inst) for inst in insts)

      def calculateRangeAndUpdateCounter(itemCounter, writeCounters, length):
        newItemCounter = itemCounter + length
        numLoops = 0
        for count in writeCounters:
          if count > newItemCounter:
            break
          numLoops += 1
        return numLoops, newItemCounter

      itemCounter = 0
      finalCountA = 0
      finalCountB = 0
      for i in range(numMfmaPerIter):
        mfmaIndex = iteration * numMfmaPerIter + i
        insertInst = countInstruction(iterCode)
        iterCode.addComment0(" mfmaIndex:%u " %(mfmaIndex))

        ####
        # scheduled local read
        ####
        numReadsInst = len(localReadItemsThisLoop)
        readLeft = numReadsInst
        latencyLeft = self.states.miLatencyLeft
        if iteration < isBarrier:
          # with PrefetchLocalRead, localreads can interleave with mfma
          if self.states.numItersPLR:
            # take ds_write into account to schedule ds_read, assume A and B localwrite have same width (TLDS=1)
            if (mfmaIndex >= self.states.lwStartMfmaIndex) and not countGlobalRead(globalReadCode):
              writeItemLength = (localWriteCodeCounts[-1] - itemCounter) if localWriteCodeCounts else 0
              writeItemLength = min(writeItemLength, self.states.numLocalWriteModPerMfma)
              numLoops, _ = calculateRangeAndUpdateCounter(itemCounter, localWriteCodeCounts, writeItemLength)
              for j in range(min(len(writeItems), numLoops)):
                if countLocalWrite(writeItems[j]):
                  latencyLeft -= (tPA["localWriteInstruction"].issueLatency*2)
            readLeftLROPT = 0
            for j in range(len(localReadItemsThisLoop)):
              latencyLeft -= sched_rocisa_view(localReadItemsThisLoop[j]).issueLatency()*2
              readLeftLROPT += 1 if latencyLeft >= 0 else 0
            # at least 1 instruction
            readLeftLROPT = max(readLeftLROPT,1)
            # evenly schedule localread with each mfma
            readLeftLREven = numReadsInst / (numMfmaPerIter - i)
            # we want no localreads at first mfma
            if (iteration == 0) and numMfmaPerIter != 1:
              if i == 0:
                readLeftLREven = 0
                readLeftLROPT = 0
              # rest mfma help to schedule those localReads
              else:
                readLeftLREven = numReadsInst / (numMfmaPerIter - i)
            # if there are too many localreads, change strategy to even.
            readLeft = checkLocalReadFIFOFull(mfmaIndex, self.localReadThisLoopFIFO, localReadItemsThisLoop, readLeftLROPT, readLeftLREven)
          elif kernel["EnableMatrixInstruction"] and self.do["OptimizeNumItersPLR0"] and not scheduleTF32Emu:
            # if numItersPLR == 0, try to schedule local reads with instruction level prefetch.
            mfmas = getMFMAs(macIterCode)
            if i + 1 != numMfmaPerIter:
              numLocalReadShouldSchedule = 0
              # prefetch load for next wave tile along M since we re-use B first.
              tileM: int = kernel["MIWaveTileA"]
              instsToCheck = mfmas[i:min(i+tileM+1, numMfmaPerIter)] + packItems
              localReadItemsThisLoop = sorted(localReadItemsThisLoop, key=lambda o: hasAnyDependency(o, instsToCheck), reverse=True)

              for lr in localReadItemsThisLoop:
                if hasAnyDependency(lr, instsToCheck):
                  numLocalReadShouldSchedule += 1
                else:
                  break
              readLeft = numLocalReadShouldSchedule
              if len(localReadItemsThisLoop) and readLeft == 0:
                numRemainMfmas = numMfmaPerIter - i - 1
                avgNumMfmasPerLr = numRemainMfmas // len(localReadItemsThisLoop)

                if avgNumMfmasPerLr > 0 and i % avgNumMfmasPerLr == 0:
                  readLeft = 1
              latencyLeft -= readLeft * tPA["localWriteInstruction"].issueLatency * 2
            else:
              readLeft = len(localReadItemsThisLoop)
              latencyLeft -= sum(sched_rocisa_view(j).issueLatency()*2 for j in localReadItemsThisLoop)
          else:
            latencyLeft -= sum(sched_rocisa_view(j).issueLatency()*2 for j in localReadItemsThisLoop)

        # force to schedule all remaining localreads before start to schedule localwrite.
        if mfmaIndex == self.states.sync1LdsMfmaIndex and oneBufferScheduling:
          iterCode.addComment0("schedule remaining localreads for one buffer scheduling")
          while (localReadItemsThisLoop):
            item = localReadItemsThisLoop.pop(0)
            iterCode.add(item)
            localReadsIssuedInThisIter += countWeightedLocalRead(item)
            if (i == 0):
              localReadsWaitcnt += countWeightedLocalRead(item)
          item = Module()
          iterCode.add(item)
          self.localReadsVacancy.append({ "items": item, \
                                          "latencyLeft": sys.maxsize, \
                                          "atIter": iteration, \
                                          "atMfmaIndex": mfmaIndex, \
                                          "noReadsAtThisIter": numReadsInst == 0, \
                                        })
        # if start to schedule localwrite, but still have localreads not scheduled yet,
        # reject to use 1LDSB, since it will write and read same lds buffer at same time.
        if mfmaIndex > self.states.sync1LdsMfmaIndex and localReadItemsThisLoop and oneBufferScheduling:
          # If DTLA and DTLB we can ignore this, since the global reads will be scheduled following
          # the local reads, and there is an lgkmcnt(0) to wait for the remaining local reads
          if not ((iteration == isBarrier - 1) and (kernel["DirectToLdsA"] and kernel["DirectToLdsB"])):
            self.setOverflowedResources(kernel, 5)
        for j in range(readLeft):
          if localReadItemsThisLoop:
            item = localReadItemsThisLoop.pop(0)
            iterCode.add(item)
            localReadsIssuedInThisIter += countWeightedLocalRead(item)
            if (i == 0):
              localReadsWaitcnt += countWeightedLocalRead(item)
        if not localReadItemsThisLoop and latencyLeft > 0 and iteration < isBarrier and \
            not(mfmaIndex > self.states.sync1LdsMfmaIndex and oneBufferScheduling):
          item = Module()
          item.addComment0("localReadsVacancy: latencyLeft %d"%(latencyLeft))
          iterCode.add(item)
          self.localReadsVacancy.append({ "items": item, \
                                          "latencyLeft": latencyLeft, \
                                          "atIter": iteration, \
                                          "atMfmaIndex": mfmaIndex, \
                                          "noReadsAtThisIter": numReadsInst == 0, \
                                        })

        ####
        # scheduled global read
        ####
        loadModules = globalReadCode.popFirstNItems(min(globalReadCode.itemsSize(), self.states.numGlobalReadInsPerMfma))
        iterCode.addItems(loadModules)
        # schedule remaining globalReadInst
        if mfmaIndex == self.states.grEndMfmaIndex:
          while globalReadCode.itemsSize() and \
              (countGlobalRead(globalReadCode) or kernel["PrefetchGlobalRead"] >= 2):
            loadModule = globalReadCode.popFirstItem()
            iterCode.add(loadModule)
            self.states.scheduledGRInstCounts += countGlobalRead(loadModule)
        # schedule remaining globalReadIncInst
        if (i == numMfmaPerIter - 1 and globalReadCode.itemsSize()) or \
           (i == 0 and globalReadCode.itemsSize() and (iteration == 1 and kernel["ForceUnrollSubIter"])):
          loadModules = globalReadCode.popFirstNItems(globalReadCode.itemsSize())
          iterCode.addItems(loadModules)

        ####
        # scheduled local write
        ####
        if kernel["1LDSBuffer"] and mfmaIndex == self.states.sync1LdsMfmaIndex:
          barrier = Module()
          barrier.addComment0("1 LDS buffer: read-sync-write")
          barrier.add(SWaitCnt(dscnt=0, comment=""))
          _barrier = SBarrier()
          barrier.add(_barrier)
          iterCode.add(barrier)

        if kernel["StorePriorityOpt"]:
          flagInsert = False
          if kernel["PrefetchGlobalRead"] >= 2:
            lwStartOffset = 0
            if (kernel["DirectToLdsA"] or kernel["DirectToLdsB"]):
              lwStartOffset = 2
            #  if (mfmaIndex == self.states.lwStartMfmaIndex or mfmaIndex == self.states.syncPlrMfmaIndex+2):
            if (mfmaIndex == self.states.lwStartMfmaIndex + lwStartOffset or mfmaIndex == self.states.syncPlrMfmaIndex+1) :
              flagInsert = True
          elif kernel["PrefetchGlobalRead"] == 1 and numMfmaPerIter >= 4:
            # this setting is good for fixed clock, but not good for auto clock
            #if (mfmaIndex == self.states.grEndMfmaIndex or mfmaIndex == self.states.syncPlrMfmaIndex+1) :
            withGL = (not NLLlast)
            withDTLload = (kernel["DirectToLdsA"] or kernel["DirectToLdsB"]) and withGL
            startIndex = 0 if withDTLload else 1
            if (mfmaIndex == startIndex or withGL and mfmaIndex == self.states.syncPlrMfmaIndex+1):
              flagInsert = True
          if flagInsert:
            iterCode.add(SSetPrior(prior=3, comment="store optimization"))
        if (mfmaIndex >= self.states.lwStartMfmaIndex):
          numLoops, itemCounter = calculateRangeAndUpdateCounter(itemCounter, localWriteCodeCounts, self.states.numLocalWriteModPerMfma)
          for j in range(min(len(writeItems), numLoops)):
            # in case there are localWrite and globalread in same iteration
            # we need to make sure globalRead before localWrite
            if writeItems and not countGlobalRead(globalReadCode):
              if localWriteCodeCounts:
                localWriteCodeCounts.pop(0)
              writeItem = writeItems.pop(0)
              iterCode.add(writeItem)
              self.states.scheduledGRInstCounts += countGlobalRead(writeItem) # PGR2 case GR is in localWriteCode
              # if there is localWrite at first mfma, need to skip it in waitcnt.
              if i == 0:
                skipLocalWriteWaitcnt += countWeightedLocalWrite(writeItem)
              if not localReadItemsThisLoop:
                self.states.perIterLocalWriteCanSkip[iteration] += countWeightedLocalWrite(writeItem)
          if kernel["ForceUnrollSubIter"] and (writeItems and i == (numMfmaPerIter - 1)):
            # if ForceUnrollSubIter, we need to schedule all localWrite in last mfma
            while writeItems:
              writeItem = writeItems.pop(0)
              iterCode.add(writeItem)
        if mfmaIndex == self.states.lwEndMfmaIndex:
          while writeItems:
            if localWriteCodeCounts:
              localWriteCodeCounts.pop(0)
            writeItem = writeItems.pop(0)
            # generate all remaining pre code before the first Store C
            iterCode.add(writeItem)
            if i == 0:
              skipLocalWriteWaitcnt += countWeightedLocalWrite(writeItem)
            if not localReadItemsThisLoop:
              self.states.perIterLocalWriteCanSkip[iteration] += countWeightedLocalWrite(writeItem)

        ####
        # scheduled pointer
        ####
        # pointerLWCode with sgpr can break GlobalReadInc because s_xor_b32 changes SCC
        # generate pointerLWCode after GlobalReadInc to avoid incorrect GlobalReadInc
        LocalWriteUseSgpr = kernel["LocalWriteUseSgprA"] or kernel["LocalWriteUseSgprB"]
        if ((not LocalWriteUseSgpr) and mfmaIndex == self.states.lwEndMfmaIndex) or \
           (((mfmaIndex >= self.states.lwEndMfmaIndex and globalReadCode.itemsSize() == 0) or i == numMfmaPerIter - 1) and \
            (not pointerLWCodeInserted)):
          iterCode.add(pointerLWCode)
          pointerLWCodeInserted = True
        # schedule PointerLRCode into multiple MFMA (only v operation case (means excludes IncLdsBufSwitch))
        if lenPointerLRCode > 2 and not self.states.IncLdsBufSwitch:
          if len(localReadItemsThisLoop) == 0:
            if i >= numMfmaPerIter - lenPointerLRCode:
              while PointerLRCodeItems:
                item = PointerLRCodeItems.pop(0)
                iterCode.add(item)
                if sched_is_instruction(item):
                  break
            if i == numMfmaPerIter - 1:
              while PointerLRCodeItems:
                iterCode.add(PointerLRCodeItems.pop(0))
        elif i == numMfmaPerIter - 1:
          iterCode.add(pointerLRCode)

        ####
        # scheduled sync
        ####
        localReadsWaited = False
        if mfmaIndex == self.states.syncPlrMfmaIndex and self.states.numItersPLR:
          # scheduleGROverBarrier case, add GR wait at barrier sync with the number of GR already scheduled
          if self.states.scheduleGROverBarrier and (not isNLLorNGLL):
            numWait = kernel["PrefetchGlobalRead"] - 2
            iterCode.add(self._wait(kernel, tPA, tPB, numWait, -1, -1, "wait for previous set of global reads", \
                                    skipGlobalReadInst=self.states.scheduledGRInstCounts))
            iterCode.add(self._waitLocalReadsBeforeDirectToLdsBarrier(kernel, tPA, tPB))
          iterCode.add(waitLWCode)
          iterCode.add(syncCode)
          localReadsWaited = not isNLLorNGLL and kernel["PrefetchGlobalRead"] \
                            and (kernel["DirectToLdsA"] or kernel["DirectToLdsB"])

        ####
        # scheduled local read for next loop
        # localReads for next loop should after barrier
        ####
        latencyLeft = self.states.miLatencyLeft
        numReadsInst = len(localReadItemsNextLoop)
        if self.states.numItersPLR and iteration >= isBarrier:
          readLeftLROPT = 0
          for j in range(len(localReadItemsNextLoop)):
            latencyLeft -= sched_rocisa_view(localReadItemsNextLoop[j]).issueLatency()*2
            readLeftLROPT += 1 if latencyLeft >= 0 else 0
          # at least 1 instruction
          readLeftLROPT = max(readLeftLROPT,1)
          readLeftLREven = numReadsInst / (numMfmaPerIter - i)
          # we want no localreads at barrier mfma
          if (iteration == isBarrier) and numMfmaPerIter != 1:
            numMfmaForLR = self.states.numMfmaForNextLoopLR
            # doPackPreSchedulingNextLoop case(except for doPackPreSchedulingNextLoop), schedule local read for next loop from i = 1
            startLR = numMfmaPerIter - numMfmaForLR
            if self.states.doPackPreSchedulingNextLoop:
              startLR = min(numMfmaPerIter -1 , (self.states.syncPlrMfmaIndex % numMfmaPerIter) + 1)
            if deferNextLoopReadsWAR:
              startLR = numMfmaPerIter
            if i < startLR:
              readLeftLREven = 0
              readLeftLROPT = 0
            # rest mfma help to schedule those localReads
            else:
              readLeftLREven = numReadsInst / (numMfmaPerIter - i)
          # if there are too many localreads, change strategy to even.
          readLeft = checkLocalReadFIFOFull(mfmaIndex, self.localReadNextLoopFIFO, localReadItemsNextLoop, readLeftLROPT, readLeftLREven)
        for j in range(readLeft):
          if localReadItemsNextLoop:
            item = localReadItemsNextLoop.pop(0)
            iterCode.add(item)
            localReadsWaited = False
            if (i == 0):
              localReadsWaitcnt += countWeightedLocalRead(item)

        ####
        # scheduled wait localReads
        ####
        subIterMxNeedsDependentLrWait = (
          kernel["ForceUnrollSubIter"] and self.states.archCaps["HasMxDependentLrWait"]
          and (kernel["ProblemType"]["MXBlockA"] or kernel["ProblemType"]["MXBlockB"])
        )
        if ((self.states.numItersPLR == 0 and self.do["OptimizeNumItersPLR0"]) or subIterMxNeedsDependentLrWait) \
            and kernel["EnableMatrixInstruction"] and not scheduleTF32Emu:
          dscnt = -1
          mfmas = getMFMAs(macIterCode)
          ## To support do["MAC"] is False
          mfma = [mfmas[i],] if len(mfmas) > 0 else []
          instsToCheck = mfma + packItems
          numDsInsts = 0
          lastDsCnt = -1
          for ds in filter(lambda j: sched_is_ds_load(j) or sched_is_ds_store(j) or sched_is_waitcnt(j), reversed(prevIterCode.flatitems() + iterCode.flatitems())):
            if sched_is_ds_load(ds) and hasAnyDependency(ds, instsToCheck):
              break

            if sched_is_ds_load(ds) and not hasAnyDependency(ds, instsToCheck) or sched_is_ds_store(ds):
              numDsInsts += 1
            elif sched_is_waitcnt(ds):
              # ds may be a fixed-value SWaitCnt leaf (e.g. the flipped
              # syncThreads force-waitcnt0 / navi wait), which has no .dscnt;
              # read the count off its rocisa view (no-op for a rocisa waitcnt).
              dsView = sched_rocisa_view(ds)
              if dsView.dscnt >= 0 and lastDsCnt == -1:
                lastDsCnt = dsView.dscnt + numDsInsts

          if lastDsCnt != numDsInsts:
            if lastDsCnt == -1 or (lastDsCnt >= 0 and lastDsCnt > numDsInsts):
              waitDsRead = SWaitCnt(dscnt=numDsInsts, comment="Wait for dependent lr")
              iterCode.add(waitDsRead)
        else:
          if (kernel["UnrollMajorLDSB"] and not (kernel["ProblemType"]["DataTypeB"].isAnyFloat8() and kernel["ConvertAfterDS"])) and not kernel["UseF32XEmulation"]:
            # Complex products use four MFMAs before advancing B. Negations add
            # scheduler slots, so waiting at index 4 also covers every conjugation.
            secondWaitIndex = 4 if kernel["ProblemType"]["DataType"].isComplex() else kernel["MIWaveTileA"] // kernel["numSubTiles"]
            if iteration == 0 and i == secondWaitIndex:
              # add 1 more waitcnt before using ds read data
              waitCode2 = deepcopy(waitCode)
              waitCode2.dscnt = localReadsIssuedInThisIter
              iterCode.add(waitCode2)
          if i == 0:
            # skip generating waitcnt at i==0 in doPackPreSchedule case
            if self.states.doPackPreSchedulingThisLoop:
              # doPackPreSchedulingThisLoop case, local read wait is already done for pre Pack.
              pass
            elif self.states.doPackPreSchedulingNextLoop and mfmaIndex == 0:
              # doPackPreSchedulingNextLoop case, we can skip only mfmaIndex == 0 (for prefetch only)
              pass
            elif localReadsWaited and isinstance(waitCode, SWaitCnt):
              # The pre-barrier wait covers these reads unless new ones were issued.
              pass
            else:
              iterCode.add(waitCode)


        ####
        # scheduled pack pre for this loop / next loop
        ####
        if doPackPreSchedule and packPreItems and i >= startPrePackIndex:
          if i == startPrePackIndex and addWaitForPack:
            iterCode.add(SWaitCnt(dscnt=0, comment="wait for current LocalRead packing"))
          count = 0
          adjust = 0
          mfmaCount = 0
          # add mfmaAdjust and reset
          adjust += mfmaAdjust
          mfmaAdjust = 0
          if numPackPreInstMod > 0:
            adjust += 1
            numPackPreInstMod -= 1
          numInst = numPackPreInstPerMfma + adjust
          while packPreItems and count < numInst:
            inst = packPreItems.pop(0)
            if sched_is_mfma(inst):
              mfmaCount += 1
            else:
              mfmaCount = 0
            if count == numInst - 1:
              # if no mfma and next is mfma
              #  case 1: numInst > 1, push back
              #  case 2: numInst == 1, add all continuous mfma + 1 inst
              if mfmaCount == 0 and packPreItems:
                instNext = packPreItems.pop(0)
                if sched_is_mfma(instNext):
                  if numInst > 1:
                    # push back next
                    packPreItems.insert(0, instNext)
                    # push back current inst
                    packPreItems.insert(0, inst)
                    # go out of while loop
                    break
                  else:
                    # mfma and numInst == 1 case, add all mfma
                    iterCode.add(inst)
                    inst = instNext
                    mfmaCount += 1
                else:
                  # next is not mfma
                  # push back next
                  packPreItems.insert(0, instNext)
              # last inst to schedule
              # we would not like to put mfma at the end
              while mfmaCount > 0:
                iterCode.add(inst)
                inst = packPreItems.pop(0)
                if sched_is_mfma(inst):
                  mfmaCount += 1
                else:
                  # pop 1 more
                  iterCode.add(inst)
                  inst = packPreItems.pop(0)
                  mfmaCount = 0
            count += 1
            iterCode.add(inst)

        ####
        # scheduled pack
        ####
        _instPerPackA = 0
        _instPerPackMXSA = 0
        _instPerPackMXSB = 0
        _instPerPackB = 0
        _instPerPackM = 0
        instPackLast = []
        if packItems:

          # check the remain latency before mfma
          currentInsertInst = countInstruction(iterCode) - insertInst
          latencyLeft = self.states.miLatencyLeft - currentInsertInst
          # how many pack have to be done
          # calculate the data index of this mfma used for A and B
          # if i // kernel["MIWaveTile"][0]==0, mfma will use new A (need to take iu into account)
          # if i % kernel["MIWaveTile"][0]==0, mfma will use new B
          _instPerPackA = instPerPackA if i//(kernel["MIWaveTileA"]+kernel["MIWaveTileA"]*kernel["MIWaveTileB"]*(i//(kernel["MIWaveTileA"]*kernel["MIWaveTileB"]))) == 0 else 0
          packAIdx += _instPerPackA
          _instPerPackB = instPerPackB if i % kernel["MIWaveTileA"] == 0 else 0
          packBIdx += _instPerPackB
          _instPerPackMXSA = instPerPackMXSA if i//(kernel["MIWaveTileA"]+kernel["MIWaveTileA"]*kernel["MIWaveTileB"]*(i//(kernel["MIWaveTileA"]*kernel["MIWaveTileB"]))) == 0 else 0
          packMXSAIdx += _instPerPackMXSA
          _instPerPackMXSB = instPerPackMXSB if i % kernel["MIWaveTileA"] == 0 else 0
          packMXSBIdx += _instPerPackMXSB
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            if kernel["ProblemType"]["Sparse"] == 2:
              _instPerPackM = instPerPackM if i % kernel["MIWaveTileA"] == 0 else 0
            else:
              _instPerPackM = instPerPackM if i//(kernel["MIWaveTileA"]+kernel["MIWaveTileA"]*kernel["MIWaveTileB"]*(i//(kernel["MIWaveTileA"]*kernel["MIWaveTileB"]))) == 0 else 0

            packMIdx += _instPerPackM
          # blockWidth < 1, means 0.5 or 0.25 (BF,H,Int8)
          if self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]:
            packAIdx = packAIdx if tPA["bpe"] < 4 and (not kernel["UnrollMajorLDSA"] or kernel["ConvertAfterDS"]) else 0
            packBIdx = packBIdx if tPB["bpe"] < 4 and (not kernel["UnrollMajorLDSB"] or kernel["ConvertAfterDS"]) else 0
            packMXSAIdx = packMXSAIdx if ("MX" in tPA) and (not kernel["UnrollMajorLDSMXSA"] or mxUnitA == 1) else 0
            packMXSBIdx = packMXSBIdx if ("MX" in tPB) and (not kernel["UnrollMajorLDSMXSB"] or mxUnitB == 1) else 0
          else:
            packAIdx = packAIdx if tPA["localReadInstruction"].blockWidth == 0.25 else 0
            packBIdx = packBIdx if tPB["localReadInstruction"].blockWidth == 0.25 else 0
            packMXSAIdx = 0
            packMXSBIdx = 0
          numPack = (packAIdx + packBIdx + packMXSAIdx + packMXSBIdx)
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            packMIdx = packMIdx if not kernel["UnrollMajorLDSMetadata"] else 0
            numPack += packMIdx
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            iterCode.addComment0("pack scheduling: packAIdx:%u, packBIdx:%u, packMIdx:%u" %(packAIdx,packBIdx,packMIdx))
          else:
            iterCode.addComment0("pack scheduling: packAIdx:%u, packBIdx:%u" %(packAIdx,packBIdx))

          if not schedulePackConsiderMetadata:
              insertABcount = 0
              isLastNop = False
              isWmmaXf32Direct = kernel["UseF32XEmulation"] and kernel.get("UseDirect32XEmulation", False) and not kernel["UseMFMAF32XEmulation"]
              if isWmmaXf32Direct:
                # XF32 direct emulation with multigroup WMMA V3: place ALL pack
                # items (including the rearrange swaps) before the first WMMA to
                # ensure all bf16_hi and bf16_lo values are fully packed.
                while packItems:
                  iterCode.add(packItems.pop(0))
                  curPackIdx += 1
              elif kernel["UseF32XEmulation"]:
                if instPerPackA > 0 or instPerPackB == 0 and packItems:
                  tmp = []
                  num, _ = self._packItemsConditional(instPerPackA, packItems, tmp, ["__TF32_1_A", "__TF32_2_A"])
                  if num > 0:
                    insertABcount += 1
                    instPerPackA -= num
                  if not firstDone and instPerPackB == 0:
                    num, _ = self._packItemsConditional(instPerPackA, packItems, tmp, ["__TF32_1_A", "__TF32_2_A"])
                    if num > 0:
                      insertABcount += 1
                      instPerPackA -= num
                  firstDone = True
                  for n in tmp:
                    isLastNop = sched_is_nop(n)
                    iterCode.add(n)
              else:
                # we put 2 pack in each mfma
                for j in range(instPerPackA):
                  if packItems:
                    iterCode.add(packItems.pop(0))
                    curPackIdx += 1
              if not isWmmaXf32Direct:
                for j in range(instPerPackMXSA):
                  if packItems:
                    iterCode.add(packItems.pop(0))
                    curPackIdx += 1
                for j in range(instPerPackMXSB):
                  if packItems:
                    iterCode.add(packItems.pop(0))
                    curPackIdx += 1
                if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
                  for j in range(ceil(instPerPackM)):
                    if packItems:
                      iterCode.add(packItems.pop(0))
                      curPackIdx += 1
                if kernel["UseF32XEmulation"]:
                  if instPerPackB > 0 or instPerPackA == 0 and packItems:
                    tmp = []
                    num, _ = self._packItemsConditional(instPerPackB, packItems, tmp, ["__TF32_1_B", "__TF32_2_B"])
                    if num > 0:
                      insertABcount += 1
                      instPerPackB -= num
                    if not firstDone and instPerPackA == 0:
                      num, _ = self._packItemsConditional(instPerPackB, packItems, tmp, ["__TF32_1_B", "__TF32_2_B"])
                      if num > 0:
                        insertABcount += 1
                        instPerPackB -= num
                    firstDone = True
                    for n in tmp:
                      isLastNop = sched_is_nop(n)
                      iterCode.add(n)
                else:
                  for j in range(instPerPackB):
                    if packItems:
                      iterCode.add(packItems.pop(0))
                      curPackIdx += 1
              # since packed register need to wait 2 quad cycle to finish packing
              # we insert pack instruction if we can, or s_nop
              while curPackIdx < numPack+2 and not kernel["UseF32XEmulation"]:
                if packItems:
                  iterCode.add(packItems.pop(0))
                  curPackIdx += 1
                else:
                  iterCode.add(SNop(waitState=1, comment="VALU packing writes to be consumed by matrix instruction"))
                  curPackIdx += 1
                  break
              if kernel["UseF32XEmulation"] and not isLastNop:
                # HACK add dummy waits btween swap and mfmas. TODO: improve pack scheduling to avoid this
                numDummy = 0 if kernel["MatrixInstM"] == 16 and kernel["MatrixInstK"] == 16 else 1
                # nop insertion for MFMA is done in _interleavePackAB
                #if kernel["UseMFMAF32XEmulation"] and not final:
                #  # only one side remaining case, add dummy by 2 sicne we do not interleave PackA and PackB
                #  if insertABcount == 1:
                #    numDummy += 2
                #for numd in range(numDummy):
                iterCode.add(SNop(waitState=numDummy - 1, comment="VALU packing writes to be consumed by matrix instruction (HACK)"))
          else:

            desiredPack = instPerPackA + instPerPackB + ceil(instPerPackM)
            # Step 1
            # put the required pack into mfma iter
            for j in range(_instPerPackA):
              if packItemsA:
                # Skip if the required pack has already been placed in the previous mfma iter.
                if numPackedA >= packAIdx:
                  break
                iterCode.add(packItemsA.pop(0))
                curPackIdx += 1
                numPackedA += 1
                latencyLeft -= 1
                insertedPackA += 1
                desiredPack -= 1
                if len(instPackLast) == 2:
                  instPackLast.pop(0)
                instPackLast.append("A")


            # check if the inserted pack instructions are fulfilled instPerPack.
            # If not, insert the next pack instructions until satisfied.
            # The unsatisfied is usually caused by Step 3 of the previous round.
            instPackLeft = (insertedPackA % instPerPackA) if instPerPackA > 0 else 0
            instPackLeft = (instPerPackA - instPackLeft) if instPackLeft > 0 else 0
            if instPackLeft > 0:
              insertedPackA = 0
              for j in range(instPackLeft):
                if packItemsA:
                  iterCode.add(packItemsA.pop(0))
                  curPackIdx += 1
                  numPackedA += 1
                  latencyLeft -= 1
                  desiredPack -= 1
                  if len(instPackLast) == 2:
                    instPackLast.pop(0)
                  instPackLast.append("A")

            if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
              # put the required pack into mfma iter
              for j in range(ceil(_instPerPackM)):
                if packItemsM:
                  # Skip if the required pack has already been placed in the previous mfma iter.
                  if numPackedM >= packMIdx:
                    break
                  iterCode.add(packItemsM.pop(0))
                  curPackIdx += 1
                  numPackedM += 1
                  latencyLeft -= 1
                  insertedPackM += 1
                  desiredPack -= 1
                  if len(instPackLast) == 2:
                    instPackLast.pop(0)
                  instPackLast.append("M")

              # check if the inserted pack instructions are fulfilled instPerPack.
              # If not, insert the next pack instructions until satisfied.
              # The unsatisfied is usually caused by Step 3 of the previous round.
              instPackLeft = (insertedPackM % ceil(instPerPackM)) if instPerPackM > 0 else 0
              instPackLeft = (ceil(instPerPackM) - instPackLeft) if instPackLeft > 0 else 0
              if instPackLeft > 0:
                insertedPackM = 0
                for j in range(instPackLeft):
                  if packItemsM:
                    iterCode.add(packItemsM.pop(0))
                    curPackIdx += 1
                    numPackedM += 1
                    latencyLeft -= 1
                    desiredPack -= 1
                    if len(instPackLast) == 2:
                      instPackLast.pop(0)
                    instPackLast.append("M")

            # put the required pack into mfma iter
            for j in range(_instPerPackB):
              if packItemsB:
                # Skip if the required pack has already been placed in the previous mfma iter.
                if numPackedB >= packBIdx:
                  break
                iterCode.add(packItemsB.pop(0))
                curPackIdx += 1
                numPackedB += 1
                latencyLeft -= 1
                insertedPackB += 1
                desiredPack -= 1
                if len(instPackLast) == 2:
                  instPackLast.pop(0)
                instPackLast.append("B")

            # check if the inserted pack instructions are fulfilled instPerPack.
            # If not, insert the next pack instructions until satisfied.
            # The unsatisfied is usually caused by Step 3 of the previous round.
            instPackLeft = (insertedPackB % instPerPackB) if instPerPackB > 0 else 0
            instPackLeft = (instPerPackB - instPackLeft) if instPackLeft > 0 else 0
            if instPackLeft > 0:
              insertedPackB = 0
              for j in range(instPackLeft):
                if packItemsB:
                  iterCode.add(packItemsB.pop(0))
                  curPackIdx += 1
                  numPackedB += 1
                  latencyLeft -= 1
                  desiredPack -= 1
                  if len(instPackLast) == 2:
                    instPackLast.pop(0)
                  instPackLast.append("B")

            # Step 2
            # put the desired pack into mfma iter
            if latencyLeft > 0:
              remainDesiredPack = desiredPack
              for j in range(remainDesiredPack):
                if packItemsA:
                  iterCode.add(packItemsA.pop(0))
                  curPackIdx += 1
                  numPackedA += 1
                  latencyLeft -= 1
                  desiredPack -= 1
                  if len(instPackLast) == 2:
                    instPackLast.pop(0)
                  instPackLast.append("A")

            if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"] and latencyLeft > 0:
              remainDesiredPack = desiredPack
              for j in range(remainDesiredPack):
                if packItemsM:
                  iterCode.add(packItemsM.pop(0))
                  curPackIdx += 1
                  numPackedM += 1
                  latencyLeft -= 1
                  desiredPack -= 1
                  if len(instPackLast) == 2:
                    instPackLast.pop(0)
                  instPackLast.append("M")

            if latencyLeft > 0:
              remainDesiredPack = desiredPack
              for j in range(remainDesiredPack):
                if packItemsB:
                  iterCode.add(packItemsB.pop(0))
                  curPackIdx += 1
                  numPackedB += 1
                  latencyLeft -= 1
                  desiredPack -= 1
                  if len(instPackLast) == 2:
                    instPackLast.pop(0)
                  instPackLast.append("B")

            # Step 3
            # since packed register need to wait 2 quad cycle to finish packing
            # we insert pack instruction if we can, or s_nop
            remainLatency = 0
            iterCode.addComment0("pack scheduling: curPackIdx:%u, numPack:%u, instPackLast:%s" % (curPackIdx, numPack, instPackLast))
            if curPackIdx < numPack + 2:
              if len(instPackLast):
                remainLatency = 2
              else:
                remainLatency = 0
                remainPacked = len(packItemsA) + len(packItemsB) + len(packItemsM)
                desiredPack = max(0, desiredPack)
                if remainPacked > 0:
                  remainLatency = min(remainPacked, desiredPack)
            elif curPackIdx >= numPack:
              # when the number of inserted packs is >= the number of desired packs
              # check the last 2 inserted packs to see if we need to add extra instructions after the last inersted pack.
              remainLatency = 2 if len(instPackLast) > 0 else 0
              # Per-type pop counters: track how many packs of each type have been
              # popped (= how many extras of that type have already been accounted for).
              popCountA = popCountB = popCountM = 0
              while len(instPackLast):
                instLast = instPackLast.pop()
                # extraPackX <= popCountX means we've run out of the extras of type X
                # and the current pack produces a register for the coming SMFMAC instruction.
                # Hence, we need to insert an extra pack or s_nop between
                # the current pack instruction and the coming SMFMAC instruction.
                if instLast == "A":
                  extraPackA = numPackedA - packAIdx
                  if extraPackA <= popCountA:
                    break
                  popCountA += 1
                elif instLast == "M":
                  extraPackM = numPackedM - packMIdx
                  if extraPackM <= popCountM:
                    break
                  popCountM += 1
                elif instLast == "B":
                  extraPackB = numPackedB - packBIdx
                  if extraPackB <= popCountB:
                    break
                  popCountB += 1
                remainLatency -= 1
            instPackLast.clear()

            # if there is only on pack remain in the pool, inserts it as well.
            # this may help to reduce the extra s_nop.
            rA = len(packItemsA)
            rB = len(packItemsB)
            rM = len(packItemsM)
            if (rA + rB + rM - remainLatency) == 1:
                remainLatency += 1

            while remainLatency > 0:
              if packItemsA:
                iterCode.add(packItemsA.pop(0))
                curPackIdx += 1
                numPackedA += 1
                remainLatency -= 1
                insertedPackA += 1
              elif packItemsM:
                iterCode.add(packItemsM.pop(0))
                curPackIdx += 1
                numPackedM += 1
                remainLatency -= 1
                insertedPackM += 1
              elif packItemsB:
                iterCode.add(packItemsB.pop(0))
                curPackIdx += 1
                numPackedB += 1
                remainLatency -= 1
                insertedPackB += 1
              else:
                latency = remainLatency - 1
                iterCode.add(SNop(waitState=latency, comment="VALU packing writes to be consumed by matrix instruction"))
                remainLatency -= (latency+1)

        if not schedulePackConsiderMetadata:
          if i == numMfmaPerIter - 1:
            while packItems:
              iterCode.add(packItems.pop(0))
        else:
          if i == numMfmaPerIter - 1:
            while packItemsA:
              iterCode.add(packItemsA.pop(0))
            while packItemsM:
              iterCode.add(packItemsM.pop(0))
            while packItemsB:
              iterCode.add(packItemsB.pop(0))

        ####
        # scheduled mfma dependency
        ####
        if mfmaIndex > 0:
          currentInsertInst = countInstruction(iterCode) - insertInst
          if currentInsertInst < self.states.miDependency:
            iterCode.add(SNop(waitState=(self.states.miDependency-currentInsertInst-1), comment="Dependency"))

        ####
        # scheduled mfma
        ####
        iterCode.add(macIterItems.pop(0) if macIterItems else Module())

        if kernel["StorePriorityOpt"]:
          flagInsert = False
          if kernel["PrefetchGlobalRead"] >= 2:
            #  if (mfmaIndex == self.states.syncPlrMfmaIndex or mfmaIndex == (kernel["LoopIters"] * numMfmaPerIter - 1)):
            if (mfmaIndex == self.states.syncPlrMfmaIndex - 1 or (not NLLlast) and mfmaIndex == (kernel["LoopIters"] * numMfmaPerIter - 1)) :
                flagInsert = True
          elif kernel["PrefetchGlobalRead"] == 1 and numMfmaPerIter >= 4:
            # this setting is good for fixed clock, but not good for auto clock
            #if (mfmaIndex == mfmaIndex == self.states.syncPlrMfmaIndex - 1 or mfmaIndex == (kernel["LoopIters"] * numMfmaPerIter - 1)) :
            insertPos1 = self.states.grEndMfmaIndex
            if not kernel["NoLdsWriteCode"]:
              insertPos1 = self.states.lwStartMfmaIndex - 1
            withGL = (not NLLlast)
            if withGL and (mfmaIndex == insertPos1 or (not NLLlast) and mfmaIndex == (kernel["LoopIters"] * numMfmaPerIter - 1)) or \
               (not withGL) and mfmaIndex == (kernel["LoopIters"] * numMfmaPerIter // 2 - 1):
              flagInsert = True
          if flagInsert:
            iterCode.add(SSetPrior(prior=0, comment="store optimization"))
      while macIterItems:
        iterCode.add(macIterItems.pop(0))
      if deferNextLoopReadsWAR:
        while localReadItemsNextLoop:
          iterCode.add(localReadItemsNextLoop.pop(0))
    else:
      assert 0, "Unsupported scheduleIterAlg=%u"%scheduleIterAlg

    if sched_is_waitcnt(waitCode):

      # Set the waitCount, based on the new iter schedule
      dscnt = waitCode.dscnt
      localReads = 0
      localWrites = 0
      if kernel["EnableMatrixInstruction"]:
        # dataAtIter      : the data we wait is read at which iteration
        # numReadsIter    : in this loop, number of iteration we have read (data used in current loop)
        dataAtIterA = iteration//self.states.numIterPerCoalescedReadA - self.states.numItersPLR
        dataAtIterB = iteration//self.states.numIterPerCoalescedReadB - self.states.numItersPLR
        dataAtIterMXSA = iteration//self.states.numIterPerCoalescedReadMXSA - self.states.numItersPLR if kernel["ProblemType"]["MXBlockA"] else (-self.states.numItersPLR)
        dataAtIterMXSB = iteration//self.states.numIterPerCoalescedReadMXSB - self.states.numItersPLR if kernel["ProblemType"]["MXBlockB"] else (-self.states.numItersPLR)
        hasMetadata = kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]
        dataAtIterMetadata = iteration//self.states.numIterPerCoalescedReadMetadata - self.states.numItersPLR if hasMetadata else (-self.states.numItersPLR)
        maxDataAtIter = max(dataAtIterA, dataAtIterB, dataAtIterMXSA, dataAtIterMXSB, dataAtIterMetadata)

        numReadsIterA = min(iteration+1, kernel["LoopIters"]//self.states.numIterPerCoalescedReadA - self.states.numItersPLR)
        numReadsIterB = min(iteration+1, kernel["LoopIters"]//self.states.numIterPerCoalescedReadB - self.states.numItersPLR)
        numReadsIterMXSA = min(iteration+1, kernel["LoopIters"]//self.states.numIterPerCoalescedReadMXSA - self.states.numItersPLR) if kernel["ProblemType"]["MXBlockA"] else 0
        numReadsIterMXSB = min(iteration+1, kernel["LoopIters"]//self.states.numIterPerCoalescedReadMXSB - self.states.numItersPLR) if kernel["ProblemType"]["MXBlockB"] else 0
        numReadsIterMetadata = min(iteration+1, kernel["LoopIters"]//self.states.numIterPerCoalescedReadMetadata - self.states.numItersPLR) if hasMetadata else 0
        maxNumberReadIter = max(numReadsIterA, numReadsIterMXSA, numReadsIterB, numReadsIterMXSB, numReadsIterMetadata)

        skipReadsIterA = numReadsIterA - dataAtIterA - 1 if not dataAtIterA < maxDataAtIter else 0
        skipReadsIterMXSA = numReadsIterMXSA - dataAtIterMXSA - 1 if not dataAtIterMXSA < maxDataAtIter else 0
        skipReadsIterB = numReadsIterB - dataAtIterB - 1 if not dataAtIterB < maxDataAtIter else 0
        skipReadsIterMXSB = numReadsIterMXSB - dataAtIterMXSB - 1 if not dataAtIterMXSB < maxDataAtIter else 0
        skipReadsIterMetadata = numReadsIterMetadata - dataAtIterMetadata - 1 if (hasMetadata and not dataAtIterMetadata < maxDataAtIter) else 0

        # numPrefetchIter : in this loop, number of prefetch iteration we have read (data used in next loop)
        # currently we have localReadA and localReadB if iteration >= isBarrier
        # some case will not have localReads if PGR=0 or NoLoadLoop
        # known bug: wider localread + numItersPLR>1 may have chance to fail.
        numPrefetchIter = (iteration//(kernel["LoopIters"]-self.states.numItersPLR))*((iteration+1)-(kernel["LoopIters"]-self.states.numItersPLR)) if kernel["PrefetchGlobalRead"] else 0
        numPrefetchIter = 0 if iteration >= isBarrier and not hasLocalRead else numPrefetchIter
        skipReadsIterA += numPrefetchIter
        skipReadsIterB += numPrefetchIter
        skipReadsIterMXSA += numPrefetchIter
        skipReadsIterMXSB += numPrefetchIter
        if hasMetadata:
          skipReadsIterMetadata += numPrefetchIter

        # here the reads are prefetches so can skip them in the waitcnt
        # how many localreads can skip is based on how many iterations we prefetch.
        readFactorA = 2 if (tPA["localReadInstruction"].blockWidth == 6) else 1
        readFactorB = 2 if (tPB["localReadInstruction"].blockWidth == 6) else 1
        localReadsA = 0 if kernel["DirectToVgprA"] else self.states.numReadsPerIterA * skipReadsIterA * readFactorA
        localReadsB = 0 if kernel["DirectToVgprB"] else self.states.numReadsPerIterB * skipReadsIterB * readFactorB
        localReadsMXSA = 0 if ((not kernel["ProblemType"]["MXBlockA"]) or kernel["DirectToVgprMXSA"]) else self.states.numReadsPerIterMXSA * skipReadsIterMXSA
        localReadsMXSB = 0 if ((not kernel["ProblemType"]["MXBlockB"]) or kernel["DirectToVgprMXSB"]) else self.states.numReadsPerIterMXSB * skipReadsIterMXSB
        localReadsMetadata = self.states.numReadsPerIterMetadata * skipReadsIterMetadata if hasMetadata else 0
        # HalfPLR: only half of ds_read is issued before wmma
        localReadsA = localReadsA // 2 if kernel["HalfPLRA"] else localReadsA
        localReadsB = localReadsB // 2 if kernel["HalfPLRB"] else localReadsB
        localReads += (localReadsA + localReadsB + localReadsMXSA + localReadsMXSB + localReadsMetadata)
        # some of localReads is interleaved after waitcnt in SIA3
        if scheduleIterAlg == 3 and self.states.numItersPLR and (iteration < maxNumberReadIter or numPrefetchIter) and\
          not kernel["UseF32XEmulation"]:
          if ((iteration < numReadsIterA and not dataAtIterA < maxDataAtIter) or numPrefetchIter) and (not kernel["DirectToVgprA"]):
            localReads -= self.states.numReadsPerIterA * readFactorA
          if kernel["ProblemType"]["MXBlockA"]:
            if ((iteration < numReadsIterMXSA and not dataAtIterMXSA < maxDataAtIter) or numPrefetchIter) and (not kernel["DirectToVgprA"]):
              localReads -= self.states.numReadsPerIterMXSA
          if ((iteration < numReadsIterB and not dataAtIterB < maxDataAtIter) or numPrefetchIter) and (not kernel["DirectToVgprB"]):
            localReads -= self.states.numReadsPerIterB * readFactorB
          if kernel["ProblemType"]["MXBlockB"]:
            if ((iteration < numReadsIterMXSB and not dataAtIterMXSB < maxDataAtIter) or numPrefetchIter) and (not kernel["DirectToVgprB"]):
              localReads -= self.states.numReadsPerIterMXSB
          if hasMetadata:
            if ((iteration < numReadsIterMetadata and not dataAtIterMetadata < maxDataAtIter) or numPrefetchIter):
              localReads -= self.states.numReadsPerIterMetadata

          localReads += localReadsWaitcnt
          if iteration == 0 and kernel["UnrollMajorLDSB"] and not (kernel["ProblemType"]["DataTypeB"].isAnyFloat8() and kernel["ConvertAfterDS"]):
            # We issued LR with A[0]->B[0]->A[1:]->B[1:] order.
            # We need to calculate how many B[N:] needed by 1st mfma.
            # If not UnrollMajorLDSB, we have packB which will be issued ahead.
            # If ConvertAfterDS and DataTypeB=FP8, we have cvtB which will be issued ahead.
            localReadsNotWaited = (self.states.numReadsPerIterB//kernel["InnerUnroll"] - self.states.numReadsPerUnrollB) * readFactorB
            if localReadsNotWaited > 0:
              localReads += localReadsNotWaited
        elif kernel["UseF32XEmulation"]:
          localReads = 0

        dscnt += localReads
        iterCode.addComment0("numPrefetchIter=%u" % numPrefetchIter)
        iterCode.addComment0("dataAtIterA=%u numReadsIterA=%u skipReadsIterA=%u readsPerIterA=%u" % (dataAtIterA, numReadsIterA, skipReadsIterA, self.states.numReadsPerIterA))
        iterCode.addComment0("dataAtIterB=%u numReadsIterB=%u skipReadsIterB=%u readsPerIterB=%u" % (dataAtIterB, numReadsIterB, skipReadsIterB, self.states.numReadsPerIterB))
        if kernel["ProblemType"]["MXBlockA"]:
          iterCode.addComment0("dataAtIterMXSA=%u numReadsIterMXSA=%u skipReadsIterMXSA=%u readsPerIterMXSA=%u" % (dataAtIterMXSA, numReadsIterMXSA, skipReadsIterMXSA, self.states.numReadsPerIterMXSA))
        if kernel["ProblemType"]["MXBlockB"]:
          iterCode.addComment0("dataAtIterMXSB=%u numReadsIterMXSB=%u skipReadsIterMXSB=%u readsPerIterMXSB=%u" % (dataAtIterMXSB, numReadsIterMXSB, skipReadsIterMXSB, self.states.numReadsPerIterMXSB))
        if hasMetadata:
          iterCode.addComment0("dataAtIterMetadata=%u numReadsIterMetadata=%u skipReadsIterMetadata=%u readsPerIterMetadata=%u" % (dataAtIterMetadata, numReadsIterMetadata, skipReadsIterMetadata, self.states.numReadsPerIterMetadata))
        if scheduleIterAlg == 0 or scheduleIterAlg == 1:
          for i in range (max(dataAtIterA,dataAtIterB),iteration+1):
            localWrites += countWeightedLocalWrite(self.codes.perIterLocalWrite[i][1])
        # ScheduleIterAlg=2, localwrite is after waitCnt, no need to count it's current iteration.
        if scheduleIterAlg == 3:
          for i in range (max(dataAtIterA,dataAtIterB)+1,iteration):
            localWrites += countWeightedLocalWrite(self.codes.perIterLocalWrite[i][1])
          if kernel["ScheduleLocalWrite"] > 0:
            # current iteration localWrite count
            localWrites += skipLocalWriteWaitcnt
            # dataAtIter iteration localWrite count
            if self.states.numItersPLR:
              skipPreIterLW = self.states.perIterLocalWriteCanSkip[max(dataAtIterA,dataAtIterB)]
              localWrites += skipPreIterLW
        dscnt += localWrites
      else:
        sawLocalRead = False
        for item in list(iterCode.items()):
          localReads  = countWeightedLocalRead(item)
          localWrites = countWeightedLocalWrite(item)
          if self.states.numItersPLR:
            # SQ: If PrefetchLocalRead = 1 and DepthU == LocalSplitU, then there is no double
            #  buffering and we must wait for all localReads but not localWrites.
            #  In that case, LoopIters == 1:
            if kernel["LoopIters"] > 1:
              # here the reads are prefetches so can skip them in the waitcnt
              dscnt += localReads
            # and the writes are targetting another section of LDS and are
            # synchronized through a different waitcnt than this one
            # (which is always just before the macs)
            dscnt += localWrites
          else:
            # we need to wait for all preceding reads before the macs
            # so only opportunity for optimization is if the writes are at the end
            if localReads:
              sawLocalRead = True
              dscnt = 0 # reset to wait for all reads
            elif sawLocalRead:
              # SIA0 + PGR>=2 emits localReadCode and localWriteCode as separate
              # modules. Once local reads require a full drain, a following
              # write-only module must not downgrade dscnt to localWrites-only.
              pass
            else:
              dscnt = localWrites  # this only survives if writes are at the end

      # XF32 lrvwTile>1 on WMMA_V3 (gfx1250): the transpose (packPreCode) rewrites T0/X0 in place
      # right after the ds_load issues them, but the consumer is the NEXT iteration -- so the swap
      # can clobber not-yet-landed loads. dscnt can't tell the just-issued loads from the ones still
      # needed, so full-drain. dscnt is a single combined DS counter (reads+writes), so this also
      # drains the writes; that over-sync is the cost the TODO below removes. Scoped to WMMA_V3:
      # the MFMA XF32 path (gfx950) handles the transpose in its pack code and does not need this.
      # TODO: move the transpose next to its consumer instead of forcing dscnt=0.
      if kernel["UseF32XEmulation"] and (self.states.lrvwTileA > 1 or self.states.lrvwTileB > 1) \
         and self.states.asmCaps["HasWMMA_V3"]:
        dscnt = 0
      waitCode.comment += " old=%u, new=%u newLW=%u newLR=%u" % (waitCode.dscnt, dscnt, localWrites, localReads)
      if iteration == 0:
        waitCode.comment += " for iteration == 0"
      waitCode.dscnt = dscnt

    # TDM + PGR>=2 + NoLdsWriteCode + SIA in {2,3} case: the SIA2/SIA3 schedulers
    # route PGR>=2 global reads through itemsGRToSchedLater and pair them with
    # local writes inside schedLocalWrite. TDM has no local writes
    # (NoLdsWriteCode=True) so schedLocalWrite never iterates and the GR items
    # are silently dropped. Placing them earlier in iterCode (e.g. via
    # perIterGlobalRead[swapIter]) would also land them BEFORE pointerLWCode (the
    # LDS swap) and BEFORE the barrier in syncCode, causing the new
    # tensor_load_to_lds to write to the bank still being consumed by ds_loads.
    # Append the deferred TDM tensor_load_to_lds at the very end of the swap
    # iter's iterCode so the load uses the post-swap descriptor and targets the
    # bank whose data was just fully consumed; the next outer cycle's syncPlr
    # wait/barrier waits on it before its ds_loads.
    # TODO: This is intentionally narrow rather than a canonical scheduler
    # phase. A cleaner long-term model would add an explicit post-swap global
    # read lane shared by SIA0/SIA2/SIA3, but doing that first would touch the
    # broader GR/LW scheduling contract. Keep this local until the post-swap GR
    # phase can be introduced and validated across DTL/DTV/sparse scheduling.
    if scheduleIterAlg in (2, 3) \
        and kernel["enableTDMA"] and kernel["enableTDMB"] \
        and kernel["NoLdsWriteCode"] and kernel["PrefetchGlobalRead"] >= 2:
      if scheduleIterAlg == 3:
        swapIter = self.states.lwEndMfmaIndex // self.states.numMfmaPerIter
      else:
        swapIter = kernel["LoopIters"] - self.states.numItersPLR - 1
      if iteration == swapIter:
        tdmInj = Module("tdmInjectGRForPGR2")
        tdmInj.addComment1("tdm: inject GR for PGR>=2 (scheduler drops these when no LWs to pair with)")
        grOrder = splatFirst(kernel, (("A", self.codes.globalReadA),
                                      ("MXSA", self.codes.globalReadMXSA),
                                      ("MXSB", self.codes.globalReadMXSB),
                                      ("B", self.codes.globalReadB)), key=lambda slot: slot[0])
        for _tc, grCode in grOrder:
          for item in grCode.middle.items():
            tdmInj.add(deepcopy(item))
        if tdmInj.itemsSize() > 1:
          iterCode.add(tdmInj)

    # TODO: Check if this is still required
    # gfx1251 main-loop WMMA-input hazard guard (WAR on un-scoreboarded VGPRs).
    # On gfx1251 (12,5,1) a WMMA occupies the matrix unit ~2x longer than gfx1250
    # (see _initKernel: miLatency*=2 for (12,5,1)); its matrix-input VGPRs (the
    # ds_load/v_perm-produced ValuA/B, and for MX kernels the LD_SCALE ValuMXSA/B,
    # which is additionally not tracked by the SQ scoreboard) are read across the
    # full WMMA occupancy. When LoopIters==1 with ClusterLocalRead=0/
    # PrefetchLocalRead=0 (numItersPLR==0) the per-iteration ValuA/B (and ValuMXSA/B)
    # buffers collapse to a single set (see _initKernel: numVgprBuffer/
    # numVgprBufferPack* = numItersPLR+1 = 1), so the next loop trip's ds_load/pack
    # overwrites those VGPRs while the previous (longer) WMMA may still be reading
    # them. gfx1250's shorter WMMA latency hides this; FFM ignores waits.
    # Emit the same miVALUInstrDataHazard separation used at the tail ValuA/B release,
    # but here on the main-loop back-edge (not isNLLorNGLL). Covers both MX scale-factor
    # (ValuMXSA/B) and plain A/B (ValuA/B) inputs; miVALUInstrDataHazard self-sizes per
    # dtype (see _initKernel), so non-MX dtypes (e.g. fp4/fp16) are guarded too.
    #
    # Two vulnerable configurations, both placing the guard after the iteration's WMMA
    # so it lands on the main-loop back-edge (before the next loop trip's overwriting
    # ds_load/pack), and both gfx1251-only:
    #   (1) LoopIters==1 with numItersPLR==0 (ClusterLocalRead=0/PLR=0): the single
    #       Valu buffer is overwritten every trip (Task-1 case).
    #   (2) ClusterLocalRead=1 (CLR1) with LoopIters>1: clustered local reads double-
    #       buffer per iteration, but the *last* sub-iteration's buffer (e.g. Valu*_X1)
    #       is read by the trip's final WMMAs and then overwritten by the very next
    #       trip's top-of-loop ds_load into the same registers, separated only by
    #       s_wait_loadcnt/s_wait_tensorcnt (memory waits that do NOT wait for the
    #       in-flight WMMA's reads). Confirmed by generated asm. Guard only the last
    #       sub-iteration (iteration==LoopIters-1) — intermediate iterations write the
    #       opposite buffer and have a full unroll of distance, so they are safe.
    #       This back-edge WAR is a timing race whose numerical manifestation is gated
    #       by the number of WMMAs per wave per sub-iteration (prod(MIWaveTile)).
    #       Kernels with prod(MIWaveTile) <= 2 (i.e., 2 or fewer WMMAs per wave) are
    #       vulnerable because there are too few WMMAs between the last sub-iter's
    #       ds_load and the first sub-iter's WMMA to naturally cover the 2x latency.
    #       Kernels with prod(MIWaveTile) >= 4 have sufficient natural pipeline distance
    #       and must NOT be guarded: adding VNops to those cases changes timing and
    #       introduces regressions (confirmed by mxf4_gfx1251 test log comparison).
    #guardLoopIters1 = (kernel["LoopIters"] == 1 and self.states.numItersPLR == 0
    #                   and prod(kernel["MIWaveTile"]) <= 2)
    #guardClr1BackEdge = (kernel["ClusterLocalRead"] and kernel["LoopIters"] > 1
    #                     and iteration == kernel["LoopIters"] - 1
    #                     and prod(kernel["MIWaveTile"]) <= 2)
    #if not isNLLorNGLL \
    #    and self.states.version == (12,5,1) \
    #    and self.states.miVALUInstrDataHazard > 0 \
    #    and countInstruction(macIterCode) \
    #    and (guardLoopIters1 or guardClr1BackEdge):
    #  iterCode.add(VNop(self.states.miVALUInstrDataHazard, \
    #      "gfx1251: protect live WMMA inputs (ValuA/B, ValuMXSA/B) from next-iter ds_load/pack overwrite (WAR; 2x WMMA occupancy)"))

    return iterCode

  def deferSetupPastFirstTdm(self, kernel) -> bool:
    """Whether prologue setup that the first TDM load does not read moves behind it.

    The first tensor_load_to_lds of A and B is issued at the end of setupNewTile;
    everything in front of it delays the load. Setup the load does not need can
    run after it, at ShadowInitStart: the join of the paths with and without
    prefetch, which precedes every reader of that setup (PGR2 loads, GL2
    prefetches, local reads). Only kernels with TDM A and B whose shadow init
    also initializes C (doShadowInit 2): there ShadowInitStart runs once per
    tile (once per work-group without a persistent loop) and ValuC is still in
    the VGPR pool, as it was where the setup used to run. A persistent kernel
    recomputes the setup for every tile at either place. PrefetchAcrossPersistent
    issues the next tile's first loads in the previous tile, and UseLoopModel
    issues them in the GIR prologue after ShadowInitStart, so there is nothing
    to hide there and the setup keeps the original order.
    """
    prefetchAcrossPersistent = isPersistent(kernel) and \
        bool(kernel["PrefetchAcrossPersistent"] or self.isPrefetchAcrossPersistentEnabled(kernel))
    return bool(kernel["enableTDMA"] and kernel["enableTDMB"]) \
        and not kernel["UseSubtileImpl"] and not prefetchAcrossPersistent \
        and not kernel.get("UseLoopModel", False) \
        and kernel["PrefetchGlobalRead"] >= 1 and self.states.doShadowInit == 2

  def deferGL2PrefetchCalcAddr(self, kernel) -> bool:
    """The PrefetchGL2 address setup moves behind the first TDM load (deferSetupPastFirstTdm).

    No global_prefetch is issued before ShadowInitStart: the first ones follow
    the PGR loads (after closeSumAtLeastUnroll) or sit in the loop.
    """
    return bool(kernel["PrefetchGL2"]) and self.deferSetupPastFirstTdm(kernel)

  def deferLdsAddrsPastFirstTdm(self, kernel, tPA) -> bool:
    """The local read/write address VALU moves behind the first TDM load (deferSetupPastFirstTdm).

    Nothing in between reads LocalReadAddr/LocalWriteAddr when setupNewTile leaves
    them alone: no MX scales (mxPhaseLraFixup), no sparse metadata, no
    IncLdsBufSwitch, and one-offset local reads (localReadInitPointers then emits
    no instruction). With TDM A and B localWriteAddresses emits nothing for A/B.
    A persistent kernel then also skips the local-read offset reset at tile
    activation: the addresses are rebuilt from scratch every tile.
    """
    return self.deferSetupPastFirstTdm(kernel) \
        and not kernel["ProblemType"]["MXBlockA"] and not kernel["ProblemType"]["MXBlockB"] \
        and not kernel["ProblemType"]["Sparse"] and not self.states.IncLdsBufSwitch \
        and tPA["localReadInstruction"].numOffsets == 1

  ##############################################################################
  # returns list of modules or text
  ##############################################################################
  def setupNewTile(self, kernel, tensorParametersA, tensorParametersB, isOptNLL=False, forceNoTileCode=False, forceNoGRCode=False):
    module = Module("setupNewTile")

    ####################################
    # Global Read Addresses
    ####################################
    module.addComment2("Begin setupNewTile")

    # Subtile computes wave offsets from vgpr("Serial") inline, so WaveIdx
    # is only needed during kernel-arg init.  Free it before graWorkGroup
    # to reduce SGPR pressure for StreamK temp allocations.
    if kernel.get("UseSubtileImpl") and (kernel["enableTDMA"] or kernel["enableTDMB"]) \
        and "WaveIdx" in self.sgprs and not kernel.get("ClusterBarrier"):
      module.add(self.undefineSgpr("WaveIdx"))

    # work-group assignments
    module.addComment1("global read addresses: work-group") # is this comment needed?
    if not forceNoTileCode:
      module.add(self.graWorkGroup(kernel, tensorParametersA, tensorParametersB))


    self.dontAppendCode = forceNoTileCode

    tPM = tensorParametersA["tpsMetadata"]
    tPMRef = tensorParametersA

    if kernel["ProblemType"]["Sparse"] == 2:
      tPM = tensorParametersB["tpsMetadata"]
      tPMRef = tensorParametersB

    if isPersistent(kernel):
      # Rebuilt for every tile (the loop swaps them); at ShadowInitStart when deferLdsAddrs.
      if not kernel["UseSubtileImpl"] and not self.states.deferLdsAddrs:
        module.add(self.localReadAddresses(kernel, tensorParametersA, tensorParametersB, tPM))
        module.add(self.localWriteAddresses(kernel, tensorParametersA, tensorParametersB, tPM))

    # 2D MXS scale rows depend on this tile's workgroup, final only after
    # graWorkGroup (and after the persistent LRA rebuild above).
    if not forceNoTileCode:
      for tPMX in (tensorParametersA.get("MX"), tensorParametersB.get("MX")):
        if tPMX is not None and mxFreePhase(kernel, tPMX["tensorChar"]):
          module.add(self.mxPhaseLraFixup(kernel, tPMX))

    if kernel["PrefetchGL2"] and not self.deferGL2PrefetchCalcAddr(kernel):
      module.add(self.gl2PrefetchCalcAddr(kernel, tensorParametersA, tensorParametersB))

    tdmA: bool = kernel["enableTDMA"]
    tdmB: bool = kernel["enableTDMB"]
    tdmMetadata: bool = kernel["enableTDMMetadata"]
    tdmInited: bool = False
    tdmMetadataInited: bool = False

    # TODO: This can probably be moved later, after setupnewtile
    # Always release GR-related SGPRs from the pool. regardless of whether
    # it is a TDM or non-TDM kernel.
    module.add(self.removeGRSrdVariableSgprsFromPool(kernel))

    # tile assignments
    if not kernel["UseSubtileImpl"]:
      # Wave-separated TDM increment: subtile uses per-wave descriptors and
      # does not need parity-based increment selection.
      if self.isTdmWaveSeparated(kernel) and not kernel["UseSubtileImpl"]:
        # Descriptor membership comes from the resolved TDM grouping. This also
        # handles paired and single-member groups. A scale the problem does not
        # carry is simply absent, which is what leaves a one-sided set unfused.
        _tp = {"A": tensorParametersA, "B": tensorParametersB}
        if kernel["ProblemType"]["MXBlockA"]:
          _tp["MXSA"] = tensorParametersA["MX"]
        if kernel["ProblemType"]["MXBlockB"]:
          _tp["MXSB"] = tensorParametersB["MX"]
        _groups = tdmFusedGroups(kernel)
        _mxA, _mxB = _tp.get("MXSA"), _tp.get("MXSB")
        if (tdmGrouping(kernel).name == TDM_GROUPING_DEFAULT
            or len(tdmLiveScales(kernel)) == 1 or tdmStashedMembers(kernel)):
          # The default row IS the A/B-then-scale parity pair, so it keeps the pair spelling
          # rather than being routed through a dispatcher built for the rows that need one.
          # Those calls are also what the PAP tail rebuild emits, so one form serves both.
          # The scale pair passes None for a scale the problem does not carry.
          module.add(self.initTDMDescriptorWaveSeparated(kernel, _tp["A"], _tp["B"]))
          if _mxA or _mxB:
            module.add(self.initTDMDescriptorWaveSeparated(kernel, _mxA, _mxB))
          module.add(self.tdmGlobalOffsetWaveSeparated(kernel, _tp["A"], _tp["B"]))
          if _mxA or _mxB:
            module.add(self.tdmGlobalOffsetWaveSeparated(kernel, _mxA, _mxB))
        else:
          for _g in _groups:
            _members = [_tp[m] for m in _g]
            module.add(self.initTDMDescriptorWaveSeparatedGroup(
                kernel, _members, tdmGroupWaveRanges(kernel, _g)))
          for _g in _groups:
            _members = [_tp[m] for m in _g]
            module.add(self.tdmGlobalOffsetWaveSeparatedGroup(
                kernel, _members, tdmGroupWaveRanges(kernel, _g)))
          # An operand in no group keeps its own descriptor across all waves.
          _soloRange = [(0, 0, kernel["NumWaves"])]
          for _n, _p in _tp.items():
            if not any(_n in _g for _g in _groups):
              module.add(self.initTDMDescriptorWaveSeparatedGroup(kernel, [_p], _soloRange))
              module.add(self.tdmGlobalOffsetWaveSeparatedGroup(kernel, [_p], _soloRange))
        tdmInited = True

      # Tile offset assignment A(MXSA)
      #TODO: TDM handles MXSA and MXSB
      if tdmA:
        if not tdmInited:
          # Init resolves ArgType 3 A; offsets then apply to the selected matrix.
          module.add(self.initTDMDescriptor(kernel, tensorParametersA))
          module.add(self.tdmGlobalOffset(kernel, tensorParametersA, useDescriptor=True))
      else:
        module.addComment1("global read addresses: tile offset assignment a")
        module.add(self.graTileAssignment(kernel, tensorParametersA))
      if kernel["ProblemType"]["MXBlockA"]:
        if not tdmA:
          module.addComment1("global read addresses: tile offset assignment mxsa")
          module.add(self.graTileAssignment(kernel, tensorParametersA["MX"]))
      # Tile offset assignment Metadata
      if kernel["ProblemType"]["Sparse"]:
        if tdmMetadata:
          if not tdmMetadataInited:
            # TODO: TDM global offset for metadata
            module.add(self.initTDMDescriptor(kernel, tPM))
            module.add(self.tdmGlobalOffset(kernel, tPM, useDescriptor=True))
            tdmMetadataInited = True
        else:
          module.addComment1("global read addresses: tile offset assignment metadata")
          if kernel["DirectToVgprSparseMetadata"]:
            # calculate tile assignment and store into each vgprGlobalReadOffsetMetadata
            module.add(self.graMetadataTileAssignment(kernel, tPMRef))
          else:
            module.add(self.graTileAssignment(kernel, tPM))
      # Tile offset assignment B(MXSB)
      if kernel["ProblemType"]["MXBlockB"]:
        if not tdmB:
          module.addComment1("global read addresses: tile offset assignment mxsb")
          module.add(self.graTileAssignment(kernel, tensorParametersB["MX"]))
      if tdmB:
        if not tdmInited:
          # Init resolves ArgType 3 B; offsets then apply to the selected matrix.
          module.add(self.initTDMDescriptor(kernel, tensorParametersB))
          module.add(self.tdmGlobalOffset(kernel, tensorParametersB, useDescriptor=True))
      else:
        module.addComment1("global read addresses: tile offset assignment b")
        module.add(self.graTileAssignment(kernel, tensorParametersB))

      # Unroll assignment A(MXSA)
      if not tdmA:
        module.addComment1("global read addresses: unroll assignment a")
        module.add(self.graUnrollAssignment(kernel, tensorParametersA))
      if kernel["ProblemType"]["MXBlockA"]:
        if not tdmA:
          module.addComment1("global read addresses: unroll assignment mxsa")
          module.add(self.graUnrollAssignment(kernel, tensorParametersA["MX"]))
      # Unroll assignment Metadata
      if not tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        module.addComment1("global read addresses: unroll assignment metadata")
        module.add(self.graUnrollAssignment(kernel, tPM))
      # Unroll assignment B(MXSB)
      if kernel["ProblemType"]["MXBlockB"]:
        if not tdmB:
          module.addComment1("global read addresses: unroll assignment mxsb")
          module.add(self.graUnrollAssignment(kernel, tensorParametersB["MX"]))
      if not tdmB:
        module.addComment1("global read addresses: unroll assignment b")
        module.add(self.graUnrollAssignment(kernel, tensorParametersB))

      # other free indices
      if not (tdmA or tdmB):
        if kernel["ProblemType"]["NumIndicesC"] > 2:
          module.addComment1("global read addresses: other free assignments")
          module.add(self.graOtherFreeAssignments())

        # other summation indices
        if self.states.otherSummations:
          module.addComment1("global read addresses: other summation assignments")
          module.add(self.graOtherSummationAssignments(kernel))

      # Tile offsets A(MXSA)
      if not tdmA:
        module.addComment1("global read addresses: tile offsets a")
        module.add(self.graTileOffsets(kernel, tensorParametersA))
      if kernel["ProblemType"]["MXBlockA"]:
        module.addComment1("global read addresses: tile offsets mxsa")
        if not tdmA:
          module.add(self.graTileOffsets(kernel, tensorParametersA["MX"]))
      # Tile offsets Metadata
      if not tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        module.addComment1("global read addresses: tile offsets metadata")
        # Using A or B's margin to instead Metadata's margin
        module.add(self.graTileOffsets(kernel, tPM, tPMRef["glvw"] if tPMRef["rtv"] else 1))
      # Tile offsets B(MXSB)
      if kernel["ProblemType"]["MXBlockB"]:
        module.addComment1("global read addresses: tile offsets mxsb")
        if not tdmB:
          module.add(self.graTileOffsets(kernel, tensorParametersB["MX"]))
      if not tdmB:
        module.addComment1("global read addresses: tile offsets b")
        module.add(self.graTileOffsets(kernel, tensorParametersB))

      # Unroll offsets A(MXSA)
      if not tdmA:
        module.addComment1("global read addresses: unroll offsets a")
        module.add(self.graUnrollOffsets(kernel, tensorParametersA))
      if kernel["ProblemType"]["MXBlockA"]:
        module.addComment1("global read addresses: unroll offsets mxsa")
        if not tdmA:
          module.add(self.graUnrollOffsets(kernel, tensorParametersA["MX"]))
      # Unroll offsets Metadata
      if not tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        module.addComment1("global read addresses: unroll offsets metadata")
        module.add(self.graUnrollOffsets(kernel, tPM))
      # Unroll offsets B(MXSB)
      if kernel["ProblemType"]["MXBlockB"]:
        module.addComment1("global read addresses: unroll offsets mxsb")
        if not tdmB:
          module.add(self.graUnrollOffsets(kernel, tensorParametersB["MX"]))

      if not tdmB:
        module.addComment1("global read addresses: unroll offsets b")
        module.add(self.graUnrollOffsets(kernel, tensorParametersB))

      # Free sgpr that will not be used
      clusterComp = ClusterLoadTDM.find(self)
      if clusterComp:
        module.add(clusterComp.undeclareSgprs(self, kernel))

      # tile edges
      if kernel["EdgeType"] == "ShiftPtr" and not tdmA and not tdmB:
        if self.states.useBias == DataDirection.WRITE and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
          # Not supported
          assert not forceNoTileCode
        # Shift here has two purposes:
        #  1. Ensure the loads are in-bounds to prevent fault.
        #     BufferLoad uses the buffer limit hardware and does not require bounds checking for this case
        #  2. Shift-left a wide vector load to ensure it is completely in-bounds.
        #     If this occurs we need to 'unshift' the C values (see shiftVectorComponents)
        #     BufferLoad does support this shifting, but if GuaranteeNoPartial=1 then
        #     it can be guaranteed that no shifting is required.
        if not (kernel["BufferLoad"] and kernel["GuaranteeNoPartialA"]) and not forceNoTileCode and not kernel["UseGeneralizedNLCOneA"] \
          and not tensorParametersA["isSwizzled"]:
          module.addComment1("global read addresses: shift a")
          module.add(self.graShift(kernel, tensorParametersA))
          if tensorParametersA["is_sparse"] and kernel["DirectToVgprSparseMetadata"]:
            module.addComment1("global read addresses: shift metadata")
            module.add(self.graMetadataShift(kernel, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            module.addComment1("global read addresses: shift mxsa")
            module.add(self.graShiftMX(kernel, tensorParametersA["MX"], tensorParametersA))

        if not (kernel["BufferLoad"] and kernel["GuaranteeNoPartialMetadata"]) and not forceNoTileCode \
          and not tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
          module.addComment1("global read addresses: shift metadata")
          # Using A's margin to instead Metadata's margin
          module.add(self.graShift(kernel, tPM, tPMRef["glvw"] if tPMRef["rtv"] else 1))

        if not (kernel["BufferLoad"] and  kernel["GuaranteeNoPartialB"]) and not forceNoTileCode and not kernel["UseGeneralizedNLCOneB"] \
          and not tensorParametersB["isSwizzled"]:
          module.addComment1("global read addresses: shift b")
          module.add(self.graShift(kernel, tensorParametersB))
          if tensorParametersB["is_sparse"] and kernel["DirectToVgprSparseMetadata"]:
            module.addComment1("global read addresses: shift metadata")
            module.add(self.graMetadataShift(kernel, tensorParametersB))
          if kernel["ProblemType"]["MXBlockB"]:
            module.addComment1("global read addresses: shift mxsb")
            module.add(self.graShiftMX(kernel, tensorParametersB["MX"], tensorParametersB))

      # addresses
      def releaseTensorTmpGprs(tP):
        self.vgprPool.checkIn(tP["gpr"]["lwoT"])
        tP["gpr"]["lwoT"] = None
        self.vgprPool.checkIn(tP["gpr"]["uReg2"])
        tP["gpr"]["uReg2"] = None

        self.vgprPool.checkIn(tP["gpr"]["uReg"])
        tP["gpr"]["uReg"] = None
        if "subIterReg" in tP["gpr"]:
          if tP["gpr"]["subIterReg"] is not None:
            self.vgprPool.checkIn(tP["gpr"]["subIterReg"])
          tP["gpr"]["subIterReg"] = None

      def emitGraAddresses():
        if not forceNoTileCode:
          if not tdmA:
            module.addComment1("global read addresses: addresses a")
            module.add(self.graAddresses(kernel, tensorParametersA))
          if not tdmA and kernel["ProblemType"]["MXBlockA"]:
            module.addComment1("global read addresses: addresses mxsa")
            module.add(self.graAddresses(kernel, tensorParametersA["MX"]))
          if not tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            # tdmMetadata addresses metadata via the TDM descriptor path
            # (tdmGlobalOffset/initTDMDescriptor), so skip the buffer-SRD setup here —
            # otherwise it references sgprSrdMetadata/sgprShadowLimitMetadata, which are
            # not allocated on the TDM path (mirrors the tdmA/tdmB graAddresses gating).
            module.addComment1("global read addresses: addresses metadata")
            module.add(self.graAddresses(kernel, tPM))
          if not tdmB and kernel["ProblemType"]["MXBlockB"]:
            module.addComment1("global read addresses: addresses mxsb")
            module.add(self.graAddresses(kernel, tensorParametersB["MX"]))
          if not tdmB:
            module.addComment1("global read addresses: addresses b")
            module.add(self.graAddresses(kernel, tensorParametersB))

      def emitGraFinalOffsets():
        if not tdmA:
          module.addComment1("global read addresses: final offsets a")
          module.add(self.graFinalOffsets(kernel, tensorParametersA))
          # releaseTensorTmpGprs(tensorParametersA)
        if not tdmA and kernel["ProblemType"]["MXBlockA"]:
          module.addComment1("global read addresses: final offsets mxsa")
          module.add(self.graFinalOffsets(kernel, tensorParametersA["MX"]))
        if kernel["ProblemType"]["Sparse"]:
          if kernel["DirectToVgprSparseMetadata"]:
            module.addComment1("global read addresses: final offsets metadata")
            module.add(self.graMetadataFinalOffsets(kernel, tPMRef))
          elif not tdmMetadata:
            # tdmMetadata addresses metadata via the TDM descriptor path
            # (tdmGlobalOffset/initTDMDescriptor), so graTileOffsets(tPM) is skipped and
            # tP["vgprTileOffsets"] is never set. Skip graFinalOffsets here too, mirroring
            # the tdmA/tdmB gating and the metadata graAddresses/graShift guards above.
            module.addComment1("global read addresses: final offsets metadata")
            module.add(self.graFinalOffsets(kernel, tPM))
        if not tdmB and kernel["ProblemType"]["MXBlockB"]:
          module.addComment1("global read addresses: final offsets mxsb")
          module.add(self.graFinalOffsets(kernel, tensorParametersB["MX"]))
        if not tdmB:
          module.addComment1("global read addresses: final offsets b")
          module.add(self.graFinalOffsets(kernel, tensorParametersB))
          # releaseTensorTmpGprs(tensorParametersB)

      def emitRemoveGROffsetsSgprs():
        if not tdmA or kernel["NumWaves"] < 2:
          module.add(self.removeGROffsetsVariableSgprsFromPool(kernel))

      if kernel["BufferLoad"]:
        # BufferLoad: addresses first (sets up SRD), then final offsets (computes 32-bit offsets)
        emitGraAddresses()
        emitRemoveGROffsetsSgprs()
        emitGraFinalOffsets()
      else:
        # Flat addressing: final offsets first (GLOBAL_OFFSET writes byte offset into addr VGPRs),
        # then addresses (adds base pointer to get full 64-bit flat address)
        emitRemoveGROffsetsSgprs()
        emitGraFinalOffsets()
        emitGraAddresses()

      self.dontAppendCode = False
      self.dontAppendCode = self.dontAppendCode or forceNoTileCode

      # Add increment code
      gsuComponent = Component.GSU.find(self)
      module.add(gsuComponent.setupNewTile(self, kernel, tensorParametersA, tensorParametersB, tPM))

      #TODO: TDM wave separated
      if tdmA and tdmB and kernel["NumWaves"] > 1:
        # Use the same resolved groups as descriptor initialization so the
        # selected member and its increment have matching strides.
        _tpI = {"A": tensorParametersA, "B": tensorParametersB}
        if kernel["ProblemType"]["MXBlockA"]:
          _tpI["MXSA"] = tensorParametersA["MX"]
        if kernel["ProblemType"]["MXBlockB"]:
          _tpI["MXSB"] = tensorParametersB["MX"]
        _mxIA, _mxIB = _tpI.get("MXSA"), _tpI.get("MXSB")
        if (tdmGrouping(kernel).name == TDM_GROUPING_DEFAULT
            or len(tdmLiveScales(kernel)) == 1 or tdmStashedMembers(kernel)):
          # Pair spelling, matching the descriptor init above.
          module.add(self.tdmSetupIncrementWaveSeparated(kernel, _tpI["A"], _tpI["B"]))
          if _mxIA or _mxIB:
            module.add(self.tdmSetupIncrementWaveSeparated(kernel, _mxIA, _mxIB))
        else:
          for _g in tdmFusedGroups(kernel):
            module.add(self.tdmSetupIncrementWaveSeparatedGroup(
                kernel, [_tpI[m] for m in _g], tdmGroupWaveRanges(kernel, _g)))

        if isPersistent(kernel):
          module.add(self.tdmApplyTileKOffsetWaveSeparated(kernel, tensorParametersA, tensorParametersB))
          if kernel["ProblemType"]["MXBlockA"] or kernel["ProblemType"]["MXBlockB"]:
            module.add(self.tdmApplyTileKOffsetWaveSeparated(kernel, tensorParametersA.get("MX"), tensorParametersB.get("MX")))

        if not self.states.staggerUCode:
          module.add(self.releaseGlobalReadIncsSgprsAfterTdmWaveSep(kernel))
      elif tdmA and tdmB and isPersistent(kernel) and not kernel["UseSubtileImpl"]:
        # Subtile offsets Address{A,B} before building its descriptors.
        module.add(self.tdmApplyTileKOffset(kernel, tensorParametersA, tensorParametersB))

      # WaveIdx already freed for subtile (before graWorkGroup above).
      # TDM StaggerU reads wave parity from WaveIdx through calculateStagger below,
      # so its release is deferred to releaseWaveIdxAfterStagger.
      # De-aliased A/B fills are parity-guarded; release WaveIdx once both are done.
      if (kernel["enableTDMA"] or kernel["enableTDMB"]) and not kernel["ClusterBarrier"] \
          and not kernel.get("UseSubtileImpl") \
          and not self.isTdmWaveIdxLive(kernel):
        module.add(self.undefineSgpr("WaveIdx"))

      ###########################################################################
      # summations loops: open
      ###########################################################################

      # declare loop num iter
      if not forceNoTileCode:
        module.addComment0("declare loop num iterations")

      # perform initC in the shadow of the prefetch
      # Prefetch occurs at start of unroll loop
      # If we have multiple summation indices (otherSummationLoops>0),
      # we can't init in shadow of this prefetch
      # since that would initC inside the other summation loops

      # initC lives in setupNewTile only when shadow-init didn't already emit it.
      emitInitCHere = self.states.doShadowInit != 2
      # The skip-branch reads LoopCounterL in assembly, so initC must be emitted AFTER
      # calculateLoopNumIter
      deferInitC = emitInitCHere and bool(kernel["InitCIterWmma"])

      def emitInitC(skipVMov):
        module.add(self.initC(kernel, skipVMov))
        if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
          module.add(self.initSumUnroll(kernel))

      # Immediate initC (before calculateLoopNumIter): never carries the branch.
      if emitInitCHere and not deferInitC:
        emitInitC(skipVMov=False)

      # open non-unrolled summation loops
      if not forceNoTileCode:
        for i in range(kernel["ProblemType"]["NumIndicesSummation"]-1):
          module.addComment1("summation loop %u"%i)
          module.add(self.calculateLoopNumIter(kernel, tensorParametersA, tensorParametersB, i))
          if self.states.actualSummationLoops>1:
            module.add(self.openLoop(kernel, tensorParametersA, tensorParametersB, i))
        module.add(self.a2aSetupSegments(kernel, tensorParametersA, tensorParametersB))
        module.add(self.calculateLoopNumIter(kernel, tensorParametersA, tensorParametersB, self.states.unrollIdx))

      if deferInitC:
        emitInitC(skipVMov=True)

      if not forceNoTileCode and self.states.staggerUCode:
        module.add(self.declareStaggerParms(kernel))
        # Calculate stagger A(MXSA)
        module.add(self.calculateStagger(kernel, tensorParametersA))
        if kernel["ProblemType"]["MXBlockA"]:
          module.add(self.calculateStagger(kernel, tensorParametersA["MX"]))
        if kernel["ProblemType"]["MXBlockB"]:
          module.add(self.calculateStagger(kernel, tensorParametersB["MX"]))
        # Calculate stagger Metadata
        if not tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
          module.add(self.calculateStagger(kernel,tPM))
        # Calculate stagger B(MXSB)
        module.add(self.calculateStagger(kernel, tensorParametersB))
        # Wave-separated TDM picks WrapUA or WrapUB by wave parity. Both the parity
        # (a function of Serial) and the two WrapU values are loop-invariant, so fold
        # the choice into WrapUA once here instead of redoing it every unroll iteration.
        module.add(self.hoistWaveParityWrapUSel(kernel, tensorParametersA, tensorParametersB))

      # WaveIdx sits at a very low physical index, and checkOutAligned scans the pool
      # from 0, so holding it past the prologue both removes a slot and fragments the
      # low pool for the unroll loop's aligned temps -- enough to push the tightest
      # gfx1250 StreamK configs over MaxSgpr. Pack the wave id into ArgType from
      # bit 8 up (in-place SALU, no tmp while WaveIdx is live), then release:
      # later parity sites s_bitcmp1 ArgType rather than v_readfirstlane(Serial).
      # ClusterBarrier keeps WaveIdx and must not pack.
      module.add(self.packTdmParityIntoArgType(kernel))
      module.add(self.releaseWaveIdxAfterStagger(kernel))

      # LRO and LWA as assigned
      # init lds read pointers before each unrolled loop
      module.addComment0("local read addresses: init pointers a")
      module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA))
      if kernel["ProblemType"]["MXBlockA"]:
        module.addComment0("local read addresses: init pointers mxsa")
        module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA["MX"]))
      if kernel["ProblemType"]["MXBlockB"]:
        module.addComment0("local read addresses: init pointers mxsb")
        module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB["MX"]))
      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        module.addComment0("local read addresses: init pointers metadata")
        module.add(self.localReadInitPointers(kernel, tensorParametersA, tPM))
      module.addComment0("local read addresses: init pointers b")
      module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB))
      if self.states.IncLdsBufSwitch:
        # IncLdsBufSwitch case, need to initialize local write inc register
        module.addComment0("local write addresses: reset inc")
        module.add(self.localWriteResetOffsets(kernel,  False, tensorParametersA))

      if ((kernel["DirectToLdsA"] or kernel["DirectToLdsB"])
          and not (tdmA and tdmB)
          and self.isPrefetchAcrossPersistentEnabled(kernel)):
        module.add(self.papDtlRestoreLdsBank(kernel, tensorParametersA, tensorParametersB))

      if (tdmA and tdmB and prod(kernel["MIWaveGroup"]) > 1
          and self.isPrefetchAcrossPersistentEnabled(kernel)):
        module.add(self.papTdmRestoreLdsBank(kernel, tensorParametersA, tensorParametersB))

      if self.do["executeToInitEnd"]:
        module.add(self.functionEnd(kernel, addLabel=False))

      ####################################
      # prefetch: unrolled loop prefix
      ####################################
      if kernel["PrefetchGlobalRead"]:
        # if DirectToVgpr is enabled and swapGlobalRead is true, swap the order of global read (B->A)
        tensorParameters1st = tensorParametersA
        tensorParameters2nd = tensorParametersB
        tdm1st, tdm2nd = kernel["enableTDMA"], kernel["enableTDMB"]
        tdmMetadata = kernel["enableTDMMetadata"]
        if self._dcpDivergent(kernel):
          tensorParameters1st, tensorParameters2nd = \
            self._dcpThickThinIssueOrder(kernel, tensorParametersA, tensorParametersB)
          tdm1st, tdm2nd = kernel["enableTDM%s" % tensorParameters1st["tensorChar"]], \
                             kernel["enableTDM%s" % tensorParameters2nd["tensorChar"]]
        elif self.isSwapGlobalReadOrderForDtvOrDtl(kernel, prefetch1=True):
          tensorParameters1st, tensorParameters2nd = tensorParameters2nd, tensorParameters1st
          tdm1st, tdm2nd = tdm2nd, tdm1st
        pfi = 1 if kernel["PrefetchGlobalRead"] < 3 else kernel["PrefetchGlobalRead"] - 1
        module.addComment1("prefetch: global -> local")
        module.add(self.openSumAtLeastUnroll(kernel, prefetch=True, isOptNLL=isOptNLL))
        usePrimedSkip = self.isPrefetchAcrossPersistentEnabled(kernel)
        lbl_prefetchPrimedMerge = Label(self.labels.getNameInc("SK_PrefetchPrimedMerge"), "")
        # A primed tile skips the first-load cluster wait, so it waits here instead.
        primedWait = Module()
        if usePrimedSkip and persistentSpatialCluster(kernel):
          primedWait = Component.WorkAssignment.find(self).persistentPrimedEntryClusterWait(self, kernel)
        lbl_primedEntry = lbl_prefetchPrimedMerge
        if primedWait.items():
          lbl_primedEntry = Label(self.labels.getNameInc("SK_PrefetchPrimedClusterWait"), "")
        if usePrimedSkip:
          module.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="tail prefetch already issued first PGR group?"))
          module.add(SCBranchSCC1(labelName=lbl_primedEntry.getLabelName(), comment="skip first PGR group if primed"))
        # PREFETCH 0.  Under the loop model this whole first-PGR group is GIR's: its prologue block
        # carries a copy Move for chunk 0 of every operand (and the swap / gr_increment Marks its
        # dataflows placed), and the prologue fork realizes each one through the copy leaf.  The
        # `for idxPgr in range(1, PGR)` loop below is gated the same way — gating only that loop
        # left THIS group emitting chunk 0 a second time, into the same LDS buffer and the same
        # g2l range, with only one of the two accounted in the address dataflow: a double load and
        # an out-of-bounds descriptor.  Prefetch 0 is not a separate concept from prefetch 1..N-1;
        # it only looks like one because the scaffold emits it from a different place.
        if not kernel.get("UseLoopModel", False):
          moduleTmp = self.directToLdsM0Update(kernel, 0, tensorParameters1st)
          module.add(replaceHolder(moduleTmp, 0))

          def emitMx(tP):
            moduleTmp = self.directToLdsM0Update(kernel, 0, tP["MX"], skipWait=True)
            module.add(replaceHolder(moduleTmp, 0))
            module.add(self.globalReadDo(kernel, 0, tP["MX"]))

          def emit2nd():
            skip2ndWaitForDtl = kernel["DirectToLds%s"%tensorParameters1st["tensorChar"]]
            moduleTmp = self.directToLdsM0Update(kernel, 0, tensorParameters2nd, skip2ndWaitForDtl)
            module.add(replaceHolder(moduleTmp, 0))
            module.add(self.globalReadDo(kernel, 0, tensorParameters2nd, tPM=tPM))

          # PAP+MX keeps MX G2L in the durable read range, so scale loads are part
          # of the same first-PGR handoff as main A/B. When PersistentPrefetchState is
          # already set, the branch above skips this whole first-PGR group.
          _emitGlobalReadsSplatFirst(
            kernel, tensorParameters1st, tensorParameters2nd,
            lambda: module.add(self.globalReadDo(kernel, 0, tensorParameters1st, tPM=tPM)),
            emitMx, emit2nd)
          if tdmMetadata and kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]
            moduleTmp = self.directToLdsM0Update(kernel, 0, tPM)
            module.add(replaceHolder(moduleTmp, 0))
            module.add(self.globalReadDo(kernel, 0, tPM))
        if primedWait.items():
          module.add(SBranch(labelName=lbl_prefetchPrimedMerge.getLabelName(), comment="cold entry: first-load wait paired the tile-close arrive"))
          module.add(lbl_primedEntry)
          module.add(primedWait)
        if usePrimedSkip:
          module.add(lbl_prefetchPrimedMerge)
          module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=0, comment="clear after first PGR group merge"))
        tPA = tensorParametersA
        tPB = tensorParametersB
        if kernel["PrefetchGlobalRead"] == 2:
          # PGR2 + DTV case, skip GR inc
          if kernel["DirectToVgprA"]:
            tPA = None
          if kernel["DirectToVgprB"]:
            tPB = None
        if not kernel.get("UseLoopModel", False):
          # GIR's gr_increment dataflow places every advance, prefetch 0's included.
          # Decoupled PGR advances both tensors; legality comes from late fill placement.
          module.add(self.globalReadIncrementAB(kernel, tPA, tPB, self.states.unrollIdx, pfi))
          # swap Tensor memToken
          self.states.ldsTensorTokenIdx = \
              self._nextLdsToken(self.states.ldsTensorTokenIdx)
          if self.states.dcpTokenGate:
            self._dcpAdvanceTokens("Tensor")

    module.addComment2("End setupNewTile")

    return module

  ##############################################################################
  # Setup next-tile PAP loads only.
  ##############################################################################
  def setupPrefetchAcrossPersistentLoads(self, kernel, tensorParametersA, tensorParametersB, isOptNLL=True):
    module = Module("setupPrefetchAcrossPersistentLoads")
    module.addComment2("Begin setupPrefetchAcrossPersistentLoads")

    if not kernel["PrefetchGlobalRead"]:
      module.addComment2("End setupPrefetchAcrossPersistentLoads")
      return module

    def usesCanonicalSrd(tP):
      tc = tP["tensorChar"]
      if tc in ["A", "MXSA"]:
        return not kernel["enableTDMA"]
      if tc in ["B", "MXSB"]:
        return not kernel["enableTDMB"]
      return True

    def usesShadowLimit(tP):
      tc = tP["tensorChar"]
      if tc in ["MXSA", "MXSB"]:
        return self.states.use64bShadowLimitMX
      return self.states.use64bShadowLimit

    # PAP borrows the current descriptor registers long enough to compute and
    # issue next-tile first-PGR loads. Restore them before current-tail code
    # resumes; only the issued loads and PersistentPrefetchState are durable.
    def checkpointDescriptorState(tP, tmpSgpr):
      tc = tP["tensorChar"]
      module.addComment0("PAP: snapshot current %s descriptor" % tc)
      module.add(SMovB64(dst=sgpr(tmpSgpr + 0, 2), src=sgpr("Srd%s+0" % tc, 2), comment="checkpoint Srd%s[0:1]" % tc))
      if usesShadowLimit(tP):
        module.add(SMovB64(dst=sgpr(tmpSgpr + 2, 2), src=sgpr("ShadowLimit%s+0" % tc, 2), comment="checkpoint ShadowLimit%s" % tc))
      else:
        module.add(SMovB64(dst=sgpr(tmpSgpr + 2, 2), src=sgpr("Srd%s+2" % tc, 2), comment="checkpoint Srd%s[2:3]" % tc))

    def restoreShadowLimitSrd(tP, tmpSgpr):
      tc = tP["tensorChar"]
      module.add(SCmpEQU32(src0=sgpr("ShadowLimit%s+1" % tc), src1=0, comment="are we within 2^32?"))
      module.add(SCSelectB32(dst=sgpr("Srd%s+2" % tc), src0=sgpr("ShadowLimit%s+0" % tc), src1="BufferLimit", comment="Move shadow to real if we are within 2^32"))
      if self.states.archCaps["PacksSrdNumRecordsIntoSrd1"]:
        # gfx125x encodes low record-count bits in Srd+1, so repack after
        # restoring Srd+2 from ShadowLimit.
        module.addComment0("Shift num records for gfx125x")
        module.add(SAndB32(sgpr(tmpSgpr), sgpr("Srd%s+2" % tc), 0x7F))
        module.add(SLShiftLeftB32(sgpr(tmpSgpr), 25, sgpr(tmpSgpr)))
        module.add(SAndB32(sgpr("Srd%s+1" % tc), sgpr("Srd%s+1" % tc), 0x1FFFFFF))
        module.add(SOrB32(sgpr("Srd%s+1" % tc), sgpr("Srd%s+1" % tc), sgpr(tmpSgpr)))
        module.add(SLShiftRightB32(sgpr("Srd%s+2" % tc), 7, sgpr("Srd%s+2" % tc)))

    def restoreDescriptorState(tP, tmpSgpr):
      tc = tP["tensorChar"]
      module.addComment0("PAP: restore current %s descriptor" % tc)
      module.add(SMovB64(dst=sgpr("Srd%s+0" % tc, 2), src=sgpr(tmpSgpr + 0, 2), comment="restore Srd%s[0:1]" % tc))
      if usesShadowLimit(tP):
        module.add(SMovB64(dst=sgpr("ShadowLimit%s+0" % tc, 2), src=sgpr(tmpSgpr + 2, 2), comment="restore ShadowLimit%s" % tc))
        restoreShadowLimitSrd(tP, tmpSgpr)
      else:
        module.add(SMovB64(dst=sgpr("Srd%s+2" % tc, 2), src=sgpr(tmpSgpr + 2, 2), comment="restore Srd%s[2:3]" % tc))

    def borrowedStaggerState():
      # calculateStagger mutates this state for the next tile. The current NLL
      # and tail path can still observe it after PAP, so treat it as borrowed.
      if not self.states.staggerUCode:
        return []

      state = [("StaggerUIter", 1), ("WrapUA", 2), ("WrapUB", 2)]
      isDTVAorB = kernel["DirectToVgprA"] != kernel["DirectToVgprB"]
      if kernel["PrefetchGlobalRead"] >= 2 and isDTVAorB:
        state.append(("StaggerUIterDTV", 1))
      if kernel["ProblemType"]["MXBlockA"]:
        state.append(("WrapUMXSA", 2))
      if kernel["ProblemType"]["MXBlockB"]:
        state.append(("WrapUMXSB", 2))
      if kernel["ProblemType"]["Sparse"]:
        state.append(("WrapUMetadata", 2))
      return state

    def copyBorrowedStaggerState(dstBase, srcBase, state, comment):
      offset = 0
      for name, size in state:
        for i in range(size):
          regName = name if i == 0 else "%s+%u" % (name, i)
          module.add(SMovB32(dst=sgpr(dstBase + offset + i) if dstBase is not None else sgpr(regName),
                             src=sgpr(srcBase + offset + i) if srcBase is not None else sgpr(regName),
                             comment="%s %s" % (comment, regName)))
        offset += size

    def checkpointBorrowedStaggerState(tmpSgpr, state):
      copyBorrowedStaggerState(tmpSgpr, None, state, "checkpoint")

    def restoreBorrowedStaggerState(tmpSgpr, state):
      copyBorrowedStaggerState(None, tmpSgpr, state, "restore")

    def emitTensorLoadUsesStagger(tP):
      return self.states.staggerUCode and kernel["BufferLoad"] and usesCanonicalSrd(tP)

    def tensorGlobalReadOffsetInfo(tP):
      tc = tP["tensorChar"]
      if tc == "A":
        return self.startVgprGlobalReadOffsetA, self.states.a.numVgprGlobalReadOffsets
      if tc == "B":
        return self.startVgprGlobalReadOffsetB, self.states.b.numVgprGlobalReadOffsets
      if tc == "MXSA":
        return self.startVgprGlobalReadOffsetMXSA, self.states.mxsa.numVgprGlobalReadOffsets
      if tc == "MXSB":
        return self.startVgprGlobalReadOffsetMXSB, self.states.mxsb.numVgprGlobalReadOffsets
      return None, 0

    def refreshesShiftPtrGlobalReadOffsets(tP):
      if not (kernel["BufferLoad"] and usesCanonicalSrd(tP)):
        return False
      if kernel.get("EdgeType") != "ShiftPtr" or kernel["_UseSgprForGRO"]:
        return False
      if kernel["enableTDMA"] or kernel["enableTDMB"]:
        return False
      _, count = tensorGlobalReadOffsetInfo(tP)
      return count > 0

    def copyGlobalReadOffsets(dstBase, srcBase, tP, comment):
      tc = tP["tensorChar"]
      _, count = tensorGlobalReadOffsetInfo(tP)
      for i in range(count):
        module.add(VMovB32(dst=vgpr(dstBase + i) if dstBase is not None else vgpr("GlobalReadOffset%s+%u" % (tc, i)),
                           src=vgpr(srcBase + i) if srcBase is not None else vgpr("GlobalReadOffset%s+%u" % (tc, i)),
                           comment="%s vgprGlobalReadOffset%s+%u" % (comment, tc, i)))

    def checkpointGlobalReadOffsets(tP, tag):
      _, count = tensorGlobalReadOffsetInfo(tP)
      tmpVgpr = self.vgprPool.checkOutAligned(count, 1, tag)
      copyGlobalReadOffsets(tmpVgpr, None, tP, "checkpoint current")
      return tmpVgpr

    def restoreGlobalReadOffsets(tP, tmpVgpr):
      copyGlobalReadOffsets(None, tmpVgpr, tP, "restore current")
      self.vgprPool.checkIn(tmpVgpr)

    def refreshShiftPtrGlobalReadOffsets(tP):
      tc = tP["tensorChar"]
      module.addComment1("PAP: refresh next-tile ShiftPtr global-read offsets %s" % tc)
      module.add(self.lwaTileAssignment(kernel, tP))
      module.add(self.graTileAssignment(kernel, tP))
      module.add(self.graUnrollAssignment(kernel, tP))
      module.add(self.graTileOffsets(kernel, tP))
      module.add(self.graUnrollOffsets(kernel, tP))
      if tc in ["A", "B"]:
        if not (kernel["BufferLoad"] and kernel["GuaranteeNoPartial%s" % tc]) \
          and not kernel["UseGeneralizedNLCOne%s" % tc] and not tP["isSwizzled"]:
          module.add(self.graShift(kernel, tP))
      elif tc in ["MXSA", "MXSB"]:
        parentTc = "A" if tc == "MXSA" else "B"
        if not (kernel["BufferLoad"] and kernel["GuaranteeNoPartial%s" % parentTc]) \
          and not kernel["UseGeneralizedNLCOne%s" % parentTc] and not tP["isSwizzled"]:
          parentTP = tensorParametersA if tc == "MXSA" else tensorParametersB
          module.add(self.graShiftMX(kernel, tP, parentTP))
      module.add(self.graAddresses(kernel, tP))
      module.add(self.graFinalOffsets(kernel, tP))

    def emitFirstPgrLoad(tP, skipWait):
      if emitTensorLoadUsesStagger(tP):
        module.add(self.calculateStagger(kernel, tP))
      moduleTmp = self.directToLdsM0Update(kernel, 0, tP, skipWait)
      module.add(replaceHolder(moduleTmp, 0))
      module.add(self.globalReadDo(kernel, 0, tP))

    def emitTensorLoad(tP, skipWait=False):
      tc = tP["tensorChar"]
      module.addComment1("PAP: next-tile addresses and first-PGR load %s" % tc)
      if kernel["BufferLoad"] and usesCanonicalSrd(tP):
        with self.allocTmpSgpr(4, 2, "PAP%sSrdSnapshot" % tc) as tmpSgprInfo:
          checkpointDescriptorState(tP, tmpSgprInfo.idx)
          if refreshesShiftPtrGlobalReadOffsets(tP):
            tmpVgpr = checkpointGlobalReadOffsets(tP, "PAP%sGROSnapshot" % tc)
            refreshShiftPtrGlobalReadOffsets(tP)
            emitFirstPgrLoad(tP, skipWait)
            restoreGlobalReadOffsets(tP, tmpVgpr)
          else:
            module.add(self.graAddresses(kernel, tP))
            emitFirstPgrLoad(tP, skipWait)
          restoreDescriptorState(tP, tmpSgprInfo.idx)
      else:
        emitFirstPgrLoad(tP, skipWait)

    # StreamK PAP contract:
    #   Durable state: issued first-PGR loads for the next persistent iteration,
    #   PersistentPrefetchState, and the saved PAP TDM/DTL LDS-bank bits encoded there.
    #   Borrowed state: current tile identity, descriptors/shadow limits,
    #   StaggerU registers, and LDS bank/descriptor state needed when current
    #   NLL or tail code resumes. Each borrowed group must be restored before
    #   leaving this handoff or by the caller immediately after it. TDM
    #   descriptors are the exception: nothing reads them before tail entry
    #   rebuilds them (papResetTDMDescriptorForTailWaveSeparated) or, without a
    #   separate tail loop, before the next tile's full initialization.
    tensorParameters1st, tensorParameters2nd = self._dcpThickThinIssueOrder(
      kernel, tensorParametersA, tensorParametersB)
    if not self._dcpDivergent(kernel) and self.isSwapGlobalReadOrderForDtvOrDtl(kernel, prefetch1=True):
      tensorParameters1st, tensorParameters2nd = tensorParameters2nd, tensorParameters1st

    prefetchTensorParameters = [tensorParameters1st]
    if "MX" in tensorParameters1st:
      prefetchTensorParameters.append(tensorParameters1st["MX"])
    if "MX" in tensorParameters2nd:
      prefetchTensorParameters.append(tensorParameters2nd["MX"])
    prefetchTensorParameters.append(tensorParameters2nd)
    papPrefetchUsesStagger = any(emitTensorLoadUsesStagger(tP) for tP in prefetchTensorParameters)

    def emitPrefetchGroup():
      module.addComment1("PAP: prefetch first global -> local group")
      module.add(self.openSumAtLeastUnroll(kernel, prefetch=True, isOptNLL=isOptNLL))
      if papPrefetchUsesStagger:
        module.add(self.declareStaggerParms(kernel))
      skip2ndWaitForDtl = kernel["DirectToLds%s" % tensorParameters1st["tensorChar"]]
      # Tag the loads with the bank they write (_papWriteToken); the token
      # state after the issue is unchanged.
      previousToken = self.states.ldsTensorTokenIdx
      self.states.ldsTensorTokenIdx = self._papWriteToken(kernel)
      try:
        _emitGlobalReadsSplatFirst(
          kernel, tensorParameters1st, tensorParameters2nd,
          lambda: emitTensorLoad(tensorParameters1st),
          lambda tP: emitTensorLoad(tP["MX"], skipWait=True),
          lambda: emitTensorLoad(tensorParameters2nd, skipWait=skip2ndWaitForDtl))
      finally:
        self.states.ldsTensorTokenIdx = previousToken

    # A next K range holding only the partial last iteration runs no unrolled
    # iteration, so its first PGR group is never consumed. Its full-DepthU TDM
    # read would start at the K-advanced base, where tensor dim1 (SizeL) no
    # longer bounds K, and can run past the end of A/B.
    # TailFolding: the partial iteration is an unrolled one, so only an empty K range (an empty StreamK work
    # unit, whose K dim is negative) runs none.
    skipZeroIterLoads = None
    tfNoRap = kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]
    if (kernel["enableTDMA"] and kernel["enableTDMB"] and (not kernel["NoTailLoop"] or tfNoRap)
        and self.states.currentTileWork.k_start is not None):
      skipZeroIterLoads = Label(self.labels.getNameInc("PapSkipZeroIterLoads"), "")
      module.add(SCmpEQU32(src0=sgpr(self.loopCounterName(kernel, self.states.unrollIdx)), src1=0,
                           comment="PAP: next K range has no full DepthU iteration?"))
      module.add(SCBranchSCC1(labelName=skipZeroIterLoads.getLabelName(),
                              comment="PAP: skip loads past the next range's K extent"))

    staggerState = borrowedStaggerState() if papPrefetchUsesStagger else []
    if staggerState:
      numStaggerSnapshotSgprs = sum(size for _, size in staggerState)
      with self.allocTmpSgpr(numStaggerSnapshotSgprs, 2, "PAPStaggerSnapshot") as tmpSgprInfo:
        checkpointBorrowedStaggerState(tmpSgprInfo.idx, staggerState)
        emitPrefetchGroup()
        restoreBorrowedStaggerState(tmpSgprInfo.idx, staggerState)
    else:
      emitPrefetchGroup()
    if skipZeroIterLoads is not None:
      module.add(skipZeroIterLoads)
    module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=1, comment="first PGR group for next persistent iter prefetched"))
    if ((kernel["DirectToLdsA"] or kernel["DirectToLdsB"])
        and not (kernel["enableTDMA"] and kernel["enableTDMB"])):
      module.add(self.papDtlSaveLdsBank(kernel, tensorParametersA, tensorParametersB))
    self.states.ldsTensorTokenIdx = \
        self._nextLdsToken(self.states.ldsTensorTokenIdx)
    if self.states.dcpTokenGate:
      self._dcpAdvanceTokens("Tensor")

    module.addComment2("End setupPrefetchAcrossPersistentLoads")
    return module

  ##############################################################################
  # Setup next-tile PAP loads for Subtile scheduler kernels.
  ##############################################################################


  def prefetchAcrossPersistentSubtile(self, kernel, tensorParametersA, tensorParametersB, preloopGrModule=None, skipBarrier=False):
    return Component.PersistentLoop.find(self).prefetch(self, kernel, tensorParametersA, tensorParametersB,
        subtile=True, preloopGrModule=preloopGrModule, skipBarrier=skipBarrier)

  def setupPrefetchAcrossPersistentSubtileLoads(self, kernel, tensorParametersA, tensorParametersB, preloopGrModule=None):
    module = Module("setupPrefetchAcrossPersistentSubtileLoads")
    module.addComment2("Begin setupPrefetchAcrossPersistentSubtileLoads")

    def emitTensorLoad(tP):
      tc = tP["tensorChar"]
      module.addComment1("Subtile PAP: first-PGR load %s" % tc)
      if tc in ["A", "B"]:
        module.add(globalReadDoSubtile(tc, self, kernel))
      else:
        module.add(globalReadDoScaleSubtile(tc, self, kernel))

    module.add(globalReadDTLInitCommonSgpr(self, kernel))
    if kernel["ProblemType"].get("MXBlockA", 0) or kernel["ProblemType"].get("MXBlockB", 0):
      module.add(globalReadScaleSwizzledDTLInitCommonSgpr(self, kernel))

    module.add(self.graAddresses(kernel, tensorParametersA))
    if kernel["ProblemType"].get("MXBlockA", 0) and "MX" in tensorParametersA:
      module.add(self.graAddresses(kernel, tensorParametersA["MX"]))
    module.add(self.graAddresses(kernel, tensorParametersB))
    if kernel["ProblemType"].get("MXBlockB", 0) and "MX" in tensorParametersB:
      module.add(self.graAddresses(kernel, tensorParametersB["MX"]))

    if preloopGrModule is not None:
      module.add(preloopGrModule)
    else:
      tps = [tensorParametersA, tensorParametersB]
      if kernel["ProblemType"].get("MXBlockA", 0) and "MX" in tensorParametersA:
        tps.append(tensorParametersA["MX"])
      if kernel["ProblemType"].get("MXBlockB", 0) and "MX" in tensorParametersB:
        tps.append(tensorParametersB["MX"])
      for tP in splatFirst(kernel, tps, key=lambda tP: tP["tensorChar"]):
        emitTensorLoad(tP)
    module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=1, comment="Subtile PAP: first PRELOOP GR group prefetched"))

    module.addComment2("End setupPrefetchAcrossPersistentSubtileLoads")
    return module
  ##############################################################################
  # get conditions to skip local read write wait
  ##############################################################################
  def getConditionToSkipLocalReadWriteWait( self, kernel, u ):
    oneBufferScheduling = self.states.oneBufferScheduling
    condSkip = False
    # skip wait for SIA=3 and oneLDSBuffer scheduling and PLR and PGR==2 and u > localWriteStartIter
    # in this case, all local read is executed before 1LDSBuffer sync and no need to wait for local read
    if (kernel["_ScheduleIterAlg"] == 3 and oneBufferScheduling and kernel["PrefetchLocalRead"] and kernel["PrefetchGlobalRead"] >= 2):
      localWriteStartIter = self.states.lwStartMfmaIndex//self.states.numMfmaPerIter
      if u > localWriteStartIter:
        condSkip = True
    return not condSkip

  ##############################################################################
  # No Load Loop Body
  ##############################################################################
  def noLoadLoopBody( self, kernel, tensorParametersA, tensorParametersB, pack, packPre, isOptNLL, isNGLL, NLLfirst, NLLlast, NLLindex=0, NLLnum=1, \
                      useTailloopInNll=False, remainPgr=0):
    UnrollLoopSwapGlobalReadOrder = kernel["UnrollLoopSwapGlobalReadOrder"]
    if kernel["DirectToLdsA"] and kernel["DirectToLdsB"] and kernel["PrefetchGlobalRead"] >= 2:
      # DTLA+DTLB code case, NGLL code is exactly same and no need to consider UnrollLoopSwapGlobalReadOrder
      UnrollLoopSwapGlobalReadOrder = 0
    if kernel["UseCustomMainLoopSchedule"]:
      strNtab = "" if kernel["AdaptiveGemmNTAB"] == 0 else "_NTA0_NTB0"
      module = Module()
      if isNGLL:
        module.addComment0("Code-path 0, useGR=0, usePLR=1, useGRInc=1, useLoop = 0")
        module.add(MacroInstruction(name="MAINLOOP%s"%strNtab, args=[0,0,1,1,0]))
      else:
        module.addComment0("Code-path 0, useGR=0, usePLR=0, useGRInc=0, useLoop = 0")
        module.add(MacroInstruction(name="MAINLOOP%s"%strNtab, args=[0,0,0,0,0]))
      return module
    module = Module("noLoadLoopBody")
    expand = kernel["ExpandPointerSwap"]
    lastuIdx = False
    pflr     = self.states.numItersPLR
    localWriteEndIter = kernel["LoopIters"] - self.states.numItersPLR - 1
    dsWriteBA = False
    if isNGLL and UnrollLoopSwapGlobalReadOrder == 1 and NLLindex == 0 and NLLnum == 2:
      dsWriteBA = True

    # vregSetIdx for DTV GlobalRead
    # isSecondBuf case, use second set
    vregSetIdxGR = 0
    vregSetIdxMFMA = 0
    isDTVAB = kernel["DirectToVgprA"] or kernel["DirectToVgprB"]
    if isDTVAB:
      if isNGLL:
        if NLLindex == 0 and NLLnum == 2:
          vregSetIdxGR = 1
      else:
        if NLLindex == 1 and NLLnum == 2:
          vregSetIdxGR = 1
      # for MFMA, use opposite side
      vregSetIdxMFMA = 1 - vregSetIdxGR
    tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]

    # initialize SubTileIdx
    self.states.SubTileIdx = 1 if self.states.numItersPLR and kernel["numSubTiles"] else 0

    if isNGLL:
      self.codes.perIterGlobalRead = [ Module() for i in range (kernel["LoopIters"]) ]

    # the loop model: accumulate the per-u order-independent scaffold across the drain uIdx loop,
    # emitted once (with the walker's stage="drain" body) at the last uIdx — mirrors the steady
    # _loopBody fork (KernelWriter ~4907/4925).
    LoopModelDrainScaffold = Module("LoopModelDrainScaffold")
    # GIR owns these reads. Keep the offset and the read count; do not build the modules this walk drops.
    self._recordScaffoldReads = kernel.get("UseLoopModel", False)

    for uIdx in range(0, kernel["LoopIters"]):
      u = uIdx % kernel["LoopIters"]    #   u: index in compute loop (in contrast to the notion of global read loop)
      isLastLoop = not isNGLL
      if u == 0:
        if not isLastLoop:
          if not kernel["NoLdsWriteCode"]:
            # For UnrollLoopSwapGlobalReadOrder == 1 or DirectToVgprA/B, we will have 2 NGLLs,
            # One with local write A then B and another with B then A.
            if dsWriteBA == True:
              # In the current scheduling, we always schedule lwa first then lwb second.
              # Put B in lwa code can easily change the order.
              self.codes.localWriteA = self.localWriteDo(kernel, tensorParametersB, swapAB=1)
              if "MX" in tensorParametersB:
                self.codes.localWriteMXSA = self.localWriteDo(kernel, tensorParametersB["MX"], swapAB=1)
              else:
                self.codes.localWriteMXSA = Module()
              if "MX" in tensorParametersA:
                self.codes.localWriteMXSB = self.localWriteDo(kernel, tensorParametersA["MX"], swapAB=1)
              else:
                self.codes.localWriteMXSB = Module()
              self.codes.localWriteB = self.localWriteDo(kernel, tensorParametersA, swapAB=1)
            else:
              self.codes.localWriteA = self.localWriteDo(kernel, tensorParametersA)  # local write in loopcnt N targets data for loopcnt N+1
              if "MX" in tensorParametersA:
                self.codes.localWriteMXSA = self.localWriteDo(kernel, tensorParametersA["MX"])  # local write in loopcnt N targets data for loopcnt N+1
              else:
                self.codes.localWriteMXSA = Module()
              if "MX" in tensorParametersB:
                self.codes.localWriteMXSB = self.localWriteDo(kernel, tensorParametersB["MX"])
              else:
                self.codes.localWriteMXSB = Module()
              self.codes.localWriteB = self.localWriteDo(kernel, tensorParametersB)
          else:
            self.codes.localWriteA = Module()
            self.codes.localWriteMXSA = Module()
            self.codes.localWriteMXSB = Module()
            self.codes.localWriteB = Module()
          # unrolled loop: global read A, B
          # DirectToVgprA + PGR2: we need DTVA GR in NGLL
          if kernel["DirectToVgprA"]:
            self.codes.globalReadA = self.globalReadDo(kernel, 1, tensorParametersA, unrollLoopIdx=0, g2lBufIdx=vregSetIdxGR)
          else:
            self.codes.globalReadA = StructuredModule() # empty
          if ("MX" in tensorParametersA) and kernel["DirectToVgprMXSA"]:
            self.codes.globalReadMXSA = self.globalReadDo(kernel, 1, tensorParametersA["MX"], unrollLoopIdx=0, g2lBufIdx=vregSetIdxGR)
          else:
            self.codes.globalReadMXSA = StructuredModule() # empty
          # DirectToVgprB + PGR2: we need DTVB GR in NGLL
          if ("MX" in tensorParametersB) and kernel["DirectToVgprMXSB"]:
            self.codes.globalReadMXSB = self.globalReadDo(kernel, 1, tensorParametersB["MX"], unrollLoopIdx=0, g2lBufIdx=vregSetIdxGR)
          else:
            self.codes.globalReadMXSB = StructuredModule() # empty
          # DirectToVgprB + PGR2: we need DTVB GR in NGLL
          if kernel["DirectToVgprB"]:
            self.codes.globalReadB = self.globalReadDo(kernel, 1, tensorParametersB, unrollLoopIdx=0, g2lBufIdx=vregSetIdxGR)
          else:
            self.codes.globalReadB = StructuredModule() # empty
          if kernel["ProblemType"]["Sparse"] and kernel["DirectToVgprSparseMetadata"]:
            pass # non-TDM path does not have globalReadMetadata
          elif kernel["enableTDMMetadata"]:
            self.codes.globalReadMetadata = StructuredModule() # empty

        else:
          # For ForceUnrollSubIter+SIA=0+PGR, the NLL (isLastLoop=True) still needs to
          # write the last GR's G2L data to LDS (in localWriteEndIter subiter), because
          # the main loop's last GR fires in subiter 3 and the NLL's subiter 2 must LW it.
          if (not kernel["NoLdsWriteCode"]) and kernel["ForceUnrollSubIter"] and kernel["_ScheduleIterAlg"] == 0 and kernel["PrefetchGlobalRead"]:
            self.codes.localWriteA = self.localWriteDo(kernel, tensorParametersA)
            if "MX" in tensorParametersA:
              self.codes.localWriteMXSA = self.localWriteDo(kernel, tensorParametersA["MX"])
            else:
              self.codes.localWriteMXSA = Module()
            if "MX" in tensorParametersB:
              self.codes.localWriteMXSB = self.localWriteDo(kernel, tensorParametersB["MX"])
            else:
              self.codes.localWriteMXSB = Module()
            self.codes.localWriteB = self.localWriteDo(kernel, tensorParametersB)
          else:
            self.codes.localWriteA = Module()
            self.codes.localWriteB = Module()
            self.codes.localWriteMXSA = Module()
            self.codes.localWriteMXSB = Module()
          self.codes.globalReadMetadata = StructuredModule() # empty

        # The gl2 prefetch modules are built for the unroll loop (_loopBody) and
        # would otherwise be re-emitted here by makeSchedule, since nothing else
        # rebuilds them. There is no load left for this workgroup to run ahead of
        # once it reaches a no-load loop, and the address is only kept in range by
        # the guards on the sites that do have one: the pre-loop skips itself when
        # counterL <= PGR, and the unroll loop is only entered above that. Emitting
        # them here reaches the start address without either guard, which for a
        # short GSU chunk is PGR iterations past the end of K.
        self.codes.gl2PrefetchIncrement = Module()
        self.codes.gl2Prefetch = Module()

        callMakeSchedule = not isNGLL or kernel["ExpandPointerSwap"] or UnrollLoopSwapGlobalReadOrder or isDTVAB or \
          (kernel["PrefetchGlobalRead"] >= 3 and isNGLL) or \
          (self.states.doPackPreSchedulingNextLoop and isNGLL)
        if callMakeSchedule:
          # PAP would have GlobalRead and GlobalInc, but no localWrite
          # Get the perIterGlobalReadCode code for PAP (if PAP=On), else would be empty
          skipGlobalReadInc = False
          if kernel["PrefetchGlobalRead"] >= 3 and isNGLL:
            # PGR>=3 and NGLL case, we need GR Inc only for the first NGLL and skip them afterwards
            skipGlobalReadInc = remainPgr < kernel["PrefetchGlobalRead"] - 1
          self.makeSchedule(kernel, tensorParametersA, tensorParametersB, localWriteEndIter, skipGlobalReadInc=skipGlobalReadInc, lastLoop=NLLlast, isNGLL=isNGLL)
          module.add(self.codes.unrollLoopHeader)

        if isNGLL and not callMakeSchedule:
          globalReadIncACode  = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementA")
          globalReadIncBCode  = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementB")
          self.codes.perIterGlobalRead[u].addComment1("Global Read IncA")
          self.codes.perIterGlobalRead[u].add(globalReadIncACode)
          self.codes.perIterGlobalRead[u].addComment1("Global Read IncB")
          self.codes.perIterGlobalRead[u].add(globalReadIncBCode)

      # which loop iteration to reset the LRO,
      # note if PLR=0, isResetLroIter is False for all u
      isResetLroIter = 1 if kernel["ForceUnrollSubIter"] else (u == localWriteEndIter)
      isSwapAndResetLwoIter = (u == localWriteEndIter)
      isSwapLroIter = isResetLroIter
      if kernel["_ScheduleIterAlg"] == 3:
        isSwapAndResetLwoIter = (u == self.states.lwEndMfmaIndex//(self.states.numMfmaPerIter))
      if kernel["TDMPlusLdsBuf"]:
        isSwapAndResetLwoIter = (u == 0)
      extraComment = ""
      if isLastLoop:
        extraComment += " (last unrolled loop)"
      else:
        if isResetLroIter:
            extraComment += " (reset local read pointers iteration) "
        if isSwapAndResetLwoIter:
            extraComment += " (swap and reset local write pointers iteration) "
        if isSwapLroIter:
            extraComment += " (swap local read pointers iteration) "
      if kernel["ForceUnrollSubIter"]:
        module.addComment1("subiter %u"%(u))
      else:
        module.addComment1("iter %u%s"%(u,extraComment))
      plrIdx = (u+pflr) % self.states.numVgprBuffer
      plrIdxDTV = (u+pflr) % kernel["LoopIters"]
      packPreIdx = (u+pflr) % self.states.numPackBuffer # pack store and pack pre read
      packIdx = u % self.states.numPackBuffer # pack read
      # hack: full pack prefetch case, move local read for next loop 1 iter ahead (no change for CMS)
      uNext = u
      if kernel["ForceUnrollSubIter"] and self.states.doFullPackCodePrefetch and u >= self.states.numVgprBuffer and not kernel["UseCustomMainLoopSchedule"]:
        if u == kernel["LoopIters"] - 2:
          uNext = kernel["LoopIters"] - 1
          self.states.SubTileIdx = 0 # hack: force to idx0 for next loop
        elif u == kernel["LoopIters"] - 1:
          uNext = kernel["LoopIters"] - 2
      packStoreIdx = (uNext+pflr) % self.states.numPackBuffer

      localReads = Module("local read")

      pointerLWCode = Module()
      pointerLRCode = Module()
      waitCode = Module()  # may be overwritten (not added to) below
      macIterCode = Module()
      waitLWCode = Module()
      syncCode = Module()

      vregSetIdxLR = 0
      #needNextBufLR = True
      if isDTVAB:
        # vregSetIdx for DTV + packing
        vregSetIdxLR = vregSetIdxMFMA
        if kernel["LoopIters"] > 1 and u+pflr >= kernel["LoopIters"] and not (isNGLL and NLLindex == 1):
          # use next vregSet for the last loopIter
          # exception for isNGLL and NLLindex == 1 case
          # in this case, we need to flip twice (for NGLL to NLL, even to odd)
          # then, we do not need to flip vregSetIdxLR
          vregSetIdxLR = 1 - vregSetIdxLR

      hasLiveLdsData = kernel["PrefetchGlobalRead"]
      hasLiveLdsData = hasLiveLdsData and not isLastLoop
      # for DirectToVgpr + pack
      # DTV pack case, need to call localReadDo to generate local read code (pack) for next NLL
      #  OptNLL: NLLindex= 0, 1
      #  OrdNLL: NLLindex= 0
      needExtraDTVLocalReadDo = (NLLlast and (NLLindex == 0 or isOptNLL) and u > localWriteEndIter)
      needNextBufLR = not needExtraDTVLocalReadDo
      hasLiveLdsData = hasLiveLdsData or needExtraDTVLocalReadDo
      # reads for current loop are done in previous iteration because of wider local read
      doReadA    = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadA - self.states.numItersPLR)
      doReadMXSA = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadMXSA - self.states.numItersPLR)
      doReadMXSB = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadMXSB - self.states.numItersPLR)
      doReadB    = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadB - self.states.numItersPLR)
      doReadM    = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadMetadata - self.states.numItersPLR)
      if kernel["ForceUnrollSubIter"]:
        doReadA = 1 if u == 0 else 0
        doReadMXSA = 1 if u == 0 else 0
        doReadMXSB = 1 if u == 0 else 0
        doReadB = 1 if u == 0 else 0
        doReadM = 1 if u == 0 else 0
      # reads for next loop
      doNext = uNext > localWriteEndIter
      doReadA = doReadA or (hasLiveLdsData and doNext)
      doReadMXSA = doReadMXSA or (hasLiveLdsData and doNext)
      doReadMXSA = doReadMXSA and kernel["ProblemType"]["MXBlockA"]
      doReadMXSB = doReadMXSB or (hasLiveLdsData and doNext)
      doReadMXSB = doReadMXSB and kernel["ProblemType"]["MXBlockB"]
      doReadB = doReadB or (hasLiveLdsData and doNext)
      doReadM = doReadM or (hasLiveLdsData and doNext)
      doReadM = doReadM and (kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"])
      # RAP: the resident operand reads into its own k-tile's buffer set and skips
      # the reads the reuse copy already holds; past the last resident k-tile no
      # operand reads, since the section the lookahead feeds does not exist.
      rapIdxA = self.rapResidentBufferIdx(kernel, "A", u + pflr, plrIdx)
      rapIdxMXSA = self.rapResidentBufferIdx(kernel, "MXSA", u + pflr, plrIdx)
      rapIdxB = self.rapResidentBufferIdx(kernel, "B", u + pflr, plrIdx)
      rapIdxMXSB = self.rapResidentBufferIdx(kernel, "MXSB", u + pflr, plrIdx)
      rapPastBlock = self.rapLookaheadLeavesBlock(kernel, u + pflr)
      doReadA = doReadA and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "A")
      doReadMXSA = doReadMXSA and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "MXSA")
      doReadB = doReadB and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "B")
      doReadMXSB = doReadMXSB and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "MXSB")
      if ((hasLiveLdsData and doNext) or (self.states.numItersPLR == 0 and uIdx == 0)) and not self.states.lockLdsReadTokenSwap:
        # swap LR buffer token only when the LR buffer actually changes
        self.states.ldsReadTokenIdx = self._nextLdsToken(self.states.ldsReadTokenIdx)
        if self.states.dcpTokenGate:
          self._dcpAdvanceTokens("Read")
      if isOptNLL and not self.states.lockLdsReadTokenSwap:
        # After entering OptNLL body, keep the read token fixed.
        self.states.lockLdsReadTokenSwap = True
      for iui in range(0,kernel["InnerUnroll"]):
        reverseLocalReadSides = self.states.localReadSideOrder[0] == "B"
        localReadsA = Module() if reverseLocalReadSides else localReads
        localReadsB = Module() if reverseLocalReadSides else localReads
        localReadsM = Module() if reverseLocalReadSides else localReads
        localReadIncsA = Module() if reverseLocalReadSides else localReads
        localReadIncsB = Module() if reverseLocalReadSides else localReads
        localReadIncsM = Module() if reverseLocalReadSides else localReads
        # use full prefetch only for next loop
        usePLRPackA = self.states.doFullPackCodePrefetch and (doNext or u == 0)
        usePLRPackB = self.states.doFullPackCodePrefetch and (doNext or kernel["ForceUnrollSubIter"])
        usePLRPackBNext = usePLRPackB and (kernel["ForceUnrollSubIter"] and u == 0)
        doReadA = doReadA and iui*self.states.numReadsIterCoalescedA < kernel["InnerUnroll"]
        doReadMXSA = doReadMXSA and iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"]
        doReadMXSB = doReadMXSB and iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"]
        doReadB = doReadB and iui*self.states.numReadsIterCoalescedB < kernel["InnerUnroll"]
        doReadM = doReadM and iui*self.states.numReadsIterCoalescedMetadata < kernel["InnerUnroll"]
        if doReadA:
          localReadsA.addComment1("local read a")
          bufferIdx = rapIdxA*self.states.numIterPerCoalescedReadA
          if self.states.packDTVA or self.states.convDTVA:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadA + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeA, packCodeA, packPreA = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedA, 0, tensorParametersA)
          if needNextBufLR:
            localReadsA.add(localReadCodeA)
          # packPre code
          if doNext and self.states.doPackPreSchedulingNextLoop or self.states.doPackPreSchedulingThisLoop:
            # do pack pre scheduling for this loop. Put packPreCode to packPre
            packPre[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packPreA)
          else:
            # otherwise, put pack pre to pack
            pack[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packPreA)
          # pack code
          if usePLRPackA:
            packPre[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packCodeA)
          else:
            pack[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packCodeA)
        if doReadMXSA:
          localReadsA.addComment1("local read mxsa")
          bufferIdx = rapIdxMXSA*self.states.numIterPerCoalescedReadMXSA
          if self.states.packDTVA or self.states.convDTVA:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadMXSA + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeMXSA, packCodeMXSA, packPreMXSA = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedMXSA, 0, tensorParametersA["MX"])
          if needNextBufLR:
            localReadsA.add(localReadCodeMXSA)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSA].add(packPreMXSA)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSA].add(packCodeMXSA)
        if doReadM:
          localReadsM.addComment1("local read metadata")
          localReadCodeM, packCodeM, packPreM = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMetadata, iui*self.states.numReadsIterCoalescedMetadata, 0, tPM)
          if needNextBufLR:
            localReadsM.add(localReadCodeM)
          pack[plrIdx*self.states.numIterPerCoalescedReadMetadata].add(packCodeM)
          if kernel["ForceUnrollSubIter"]:
            pack[1].add(packCodeM)
        if doReadMXSB:
          localReadsB.addComment1("local read mxsb")
          bufferIdx = rapIdxMXSB*self.states.numIterPerCoalescedReadMXSB
          if self.states.packDTVB or self.states.convDTVB:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadMXSB + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeMXSB, packCodeMXSB, packPreMXSB = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedMXSB, 0, tensorParametersB["MX"])
          if needNextBufLR:
            localReadsB.add(localReadCodeMXSB)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSB].add(packPreMXSB)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSB].add(packCodeMXSB)
        if doReadB:
          localReadsB.addComment1("local read b")
          bufferIdx = rapIdxB*self.states.numIterPerCoalescedReadB
          if self.states.packDTVB or self.states.convDTVB:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadB + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeB, packCodeB, packPreB = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedB, 0, tensorParametersB)
          if needNextBufLR:
            localReadsB.add(localReadCodeB)
          # packPre code
          if doNext and self.states.doPackPreSchedulingNextLoop or self.states.doPackPreSchedulingThisLoop:
            # do pack pre scheduling for this loop. Put packPreCode to packPre
            packPre[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packPreB)
          else:
            # otherwise, put pack pre to pack
            pack[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packPreB)
          # pack code
          if usePLRPackB:
            if usePLRPackBNext:
              packPre[(packStoreIdx+1)*self.states.numIterPerCoalescedReadB].add(packCodeB)
            else:
              packPre[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packCodeB)
          else:
            pack[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packCodeB)
        if (not isResetLroIter or iui != kernel["InnerUnroll"]-1):
          if doReadA:
            localReadIncsA.addComment1("local read increment a")
            localReadIncsA.add(self.localReadInc(kernel, iui, tensorParametersA))
          if doReadMXSA:
            localReadIncsA.addComment1("local read increment mxsa")
            localReadIncsA.add(self.localReadInc(kernel, iui, tensorParametersA["MX"]))
          if doReadM:
            localReadIncsM.addComment1("local read increment metadata")
            localReadIncsM.add(self.localReadInc(kernel, iui, tPM))
          if doReadMXSB:
            localReadIncsB.addComment1("local read increment mxsb")
            localReadIncsB.add(self.localReadInc(kernel, iui, tensorParametersB["MX"]))
          if doReadB:
            localReadIncsB.addComment1("local read increment b")
            localReadIncsB.add(self.localReadInc(kernel, iui, tensorParametersB))
        if reverseLocalReadSides:
          localReads.add(localReadsB)
          localReads.add(localReadsM)
          localReads.add(localReadsA)
          localReads.add(localReadIncsB)
          localReads.add(localReadIncsM)
          localReads.add(localReadIncsA)

      if not isLastLoop:
        if kernel["PrefetchGlobalRead"]:
          # put barrier at localWriteEndIter+1
          if (u == localWriteEndIter+1 and not self.states.doFullPackCodePrefetch) or \
             (self.states.doFullPackCodePrefetch and (u == self.states.syncPlrMfmaIndex // self.states.numMfmaPerIter)) or \
             (u == (localWriteEndIter+1)%kernel["LoopIters"] and kernel["_ScheduleIterAlg"] == 2) or \
             (u == (localWriteEndIter+1)%kernel["LoopIters"] and not self.states.numItersPLR \
              and kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["_ScheduleIterAlg"] == 0):
            # PLR=0 + TDM + SIA=0 wrap-around handling, mirroring the main-loop
            # emit (see equivalent block ~line 4085). With numItersPLR==0 the
            # canonical isBarrier (= localWriteEndIter+1) equals LoopIters and
            # the `u == isBarrier` clause above never fires inside the loop
            # body; emit at the wrapped position (u == 0) instead. SIA gating
            # is narrow on purpose: SIA=2 is handled by the prior clause;
            # SIA=3 takes a dedicated codegen path; SIA=1 is not exercised
            # with TDM in any current test.
            if not kernel["NoLdsWriteCode"]:
              waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, "3wait for local write"))
            elif (kernel["enableTDMA"] and kernel["enableTDMB"]
                  and (not kernel.get("UseLoopModel", False) or useTailloopInNll)):
              waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "wait for TDM tensor loads"))
            if (kernel["DirectToVgprA"] or kernel["DirectToVgprB"]) and (kernel["DirectToLdsA"] or kernel["DirectToLdsB"]):
              # DirectToVgpr + DirectToLds case, add waitcnt vmcnt before s_barrier
              waitLWCode.add(self.getWaitcntCodeForDirectToVgpr(kernel, tensorParametersA, tensorParametersB, localWriteEndIter, u, \
                             isNLL=(not isNGLL), beforeBarrier=True))
            elif kernel["PrefetchGlobalRead"]>=2 and (kernel["DirectToLdsA"] and kernel["DirectToLdsB"]):
              waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, remainPgr-1, -1, -1, "wait for global reads with lds"))
            syncCode.add(self._syncThreads(kernel, "noLoadLoop sync"))

          if isSwapAndResetLwoIter:
            # local write for next iter, used to have local writes here
            # Swap offsets A(MXSA)
            if kernel["enableTDMA"]:
              pointerLWCode.addComment1("tdm swap offsets a")
              pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tensorParametersA))
            elif not kernel["NoLdsWriteCode"]:
              pointerLWCode.addComment1("local write swap offsets a")
              pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA))

            if "MX" in tensorParametersA:
              pointerLWCode.addComment1("local write swap offsets mxsa")
              if kernel["enableTDMA"]:
                pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tensorParametersA["MX"]))
              elif not kernel["NoLdsWriteCode"]:
                pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA["MX"]))
            # Swap offsets B(MXSB)
            if "MX" in tensorParametersB:
              pointerLWCode.addComment1("local write swap offsets mxsb")
              #TODO: TDM refactor
              if kernel["enableTDMA"] and kernel["enableTDMB"]:
                # On more waves MXSB's set swaps with its owner, unless that owner is a dead MXSA.
                swap = self.tdmSwapLdsOffset(kernel, tensorParametersB["MX"])
                if kernel["NumWaves"] == 1 or swap.items():
                  pointerLWCode.add(swap)
              elif not kernel["enableTDMB"] and not kernel["NoLdsWriteCode"]:
                pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB["MX"]))
            if kernel["enableTDMB"]:
              #TODO: TDM refactor
              if kernel["NumWaves"] == 1 or self.tdmSeparateABDescriptors(kernel):
                pointerLWCode.addComment1("tdm swap offsets b")
                pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tensorParametersB))
            elif not kernel["NoLdsWriteCode"]:
              pointerLWCode.addComment1("local write swap offsets b")
              pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB))
            # Swap offsets Metadata
            if kernel["enableTDMMetadata"] and not kernel["DirectToVgprSparseMetadata"]:
                pointerLWCode.addComment1("tdm swap offsets metadata")
                pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tPM))
            # Swap local write memory token
            self.states.ldsWriteTokenIdx = \
              self._nextLdsToken(self.states.ldsWriteTokenIdx)

          if isSwapLroIter: # ResetLroIter
            # Swap, reset, or increment the LRO:
            # force internalPointerSwap = False in NGLL case
            internalPointerSwap = expand and not isNGLL
            if not kernel["ForceUnrollSubIter"] or (doReadA and (u<localWriteEndIter)):
              pointerLRCode.addComment1("local read swap offsets a")
              pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersA))
            if kernel["ProblemType"]["MXBlockA"] and ((not kernel["ForceUnrollSubIter"]) or (doReadMXSA and (u<localWriteEndIter))):
              pointerLRCode.addComment1("local read swap offsets mxsa")
              pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersA["MX"]))
            if kernel["ProblemType"]["MXBlockB"] and ((not kernel["ForceUnrollSubIter"]) or (doReadMXSB and (u<localWriteEndIter))):
              pointerLRCode.addComment1("local read swap offsets mxsb")
              pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersB["MX"]))
            if not kernel["ForceUnrollSubIter"] or (doReadB and (u<localWriteEndIter)):
              pointerLRCode.addComment1("local read swap offsets b")
              pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersB))
            if (kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]) and\
               (not kernel["ForceUnrollSubIter"] or (doReadM and (u<localWriteEndIter))):
              pointerLRCode.addComment1("local read swap offsets metadata")
              pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tPM))

        if isResetLroIter: # ResetLroIter
          pointerLRCode.addComment1("local read init pointers a")
          pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            pointerLRCode.addComment1("local read init pointers mxsa")
            pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA["MX"]))
          if kernel["ProblemType"]["MXBlockB"]:
            pointerLRCode.addComment1("local read init pointers mxsb")
            pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB["MX"]))
          pointerLRCode.addComment1("local read init pointers b")
          pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB))
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            pointerLRCode.addComment1("local read init pointers metadata")
            pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tPM))

      elif kernel["enableTDMA"] and kernel["enableTDMB"]:
        if isSwapLroIter: # ResetLroIter
          # Swap, reset, or increment the LRO:
          # force internalPointerSwap = False in NGLL case
          internalPointerSwap = False
          pointerLRCode.addComment1("local read swap offsets a")
          pointerLRCode.addComment1("isSwapLroIter = %d"%(isSwapLroIter))
          pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            pointerLRCode.addComment1("local read swap offsets mxsa")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersA["MX"]))
          if kernel["ProblemType"]["MXBlockB"]:
            pointerLRCode.addComment1("local read swap offsets mxsb")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersB["MX"]))
          pointerLRCode.addComment1("local read swap offsets b")
          pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tensorParametersB))
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            pointerLRCode.addComment1("local read swap offsets metadata")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, internalPointerSwap, tPM))

      # we initiate dscnt to 0, then assigning it correct value in makeSubIterSchedule()
      # Flip this non-TDM hot-loop s_waitcnt to a mutable LogicalLeaf (its .dscnt
      # is rewritten by the scheduler later via the leaf's property, see §7.5).
      # _wait here always returns a bare SWaitCnt (skipGlobalRead=-1 never routes
      # to tdmWait); maybe_logical_leaf flips it only while the region is active.
      with logical_region("hotLoopWait"):
        waitCode = maybe_logical_leaf(self._wait(kernel, tensorParametersA, tensorParametersB, \
            -1, 0, 0, \
            "wait for prior local read local write"))
      # DirectToVgpr case, wait for global read as well as local read/write
      if kernel["DirectToVgprA"] or kernel["DirectToVgprB"]:
        # not generate wait here
        #  1) local write code in previous u (u-1) has local write (it comes with waitcnt vmcnt)
        countLW = 0
        if (u > 0):
          countLW += countLocalWrite(self.codes.perIterLocalWrite[u-1][1])
        if countLW == 0:
          module.add(self.getWaitcntCodeForDirectToVgpr(kernel, tensorParametersA, tensorParametersB, localWriteEndIter, u, isNLL=(not isNGLL), NLLlast=NLLlast))

      luIdx = u % self.states.numVgprBuffer # local to use for MACs
      if kernel["EnableMatrixInstruction"]:
        postShiftK = Module()
        if kernel["UseF32XEmulation"] and useTailloopInNll:
          # useTailloopInNll case, we need to generate TF32 pack code after ShiftK
          packItems = []
          for iui in range(kernel["InnerUnroll"]):
            # schedule both packPre and pack
            packAPre = pack[packIdx].findNamedItem("packA_I%s Pre"%(iui))
            packBPre = pack[packIdx].findNamedItem("packB_I%s Pre"%(iui))
            packA = pack[packIdx].findNamedItem("packA_I%s"%(iui))
            packB = pack[packIdx].findNamedItem("packB_I%s"%(iui))
            if packAPre == None:
              packAPre = Module()
            if packBPre == None:
              packBPre = Module()
            packAItems = packA.flatitems()
            packBItems = packB.flatitems()
            # Gather A, B conversion code based on scheduling order
            self._interleavePackAB(kernel, packAItems, packBItems, packItems, prefetch=True, searchStrings=["__TF32_1", "__TF32_2"])
          # put packPre back to pack[packIdx]
          pack[packIdx] = Module()
          pack[packIdx].add(packAPre)
          pack[packIdx].add(packBPre)
          for item in packItems:
            postShiftK.add(item)
        macIterCode.add(self.mfmaIter(kernel, tensorParametersA, tensorParametersB, u, kernel["InnerUnroll"], vregSetIdxMFMA, unrollIdx = u, tail = useTailloopInNll, postShiftK = postShiftK))
      else:
        macIterCode.add(self.macIter(kernel, tensorParametersA, tensorParametersB, luIdx, kernel["InnerUnroll"], True))
      if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
        tP = tensorParametersA if kernel["ProblemType"]["BiasSrc"] == "A" else tensorParametersB
        macIterCode.add(self.exclasses.biasSumUnroll.loopSum(self, kernel, tP, u, kernel["InnerUnroll"]))
      if kernel.get("UseLoopModel", False):
        _perLW = (self.codes.perIterLocalWrite[u][1]
                  if self.codes.perIterLocalWrite and u < len(self.codes.perIterLocalWrite)
                  else None)
        loopModelDrainIter(self, kernel, tensorParametersA, tensorParametersB, module,
                           LoopModelDrainScaffold, u, waitLWCode, syncCode, remainPgr,
                           perIterLocalWrite=_perLW)
      else:
        subIterCode = self._makeSubIterSchedule(kernel, tensorParametersA, tensorParametersB, localReads, \
                        u, pointerLWCode, pointerLRCode, waitCode, macIterCode, waitLWCode, syncCode, pack[packIdx], packPre[packPreIdx], \
                        module, NLLlast=NLLlast, tailloopInNll=useTailloopInNll, isNLLorNGLL=True)
        module.add(subIterCode)
      self.states.SubTileIdx = (self.states.SubTileIdx + 1) % kernel["numSubTiles"]
      pack[packIdx] = Module()
      packPre[packPreIdx] = Module()

      # tail loop in NoLoadLoop case, generate close loop code for TailLoop here (except for last loop iteration)
      if useTailloopInNll:
        finalLoop = (u == kernel["LoopIters"] - 1)
        NLLindexLast = (NLLindex == NLLnum - 1)
        module.add(self.closeLoop(kernel, tensorParametersA, tensorParametersB, -2, finalLoop, skipCondJumpCounter=u, NLLindexLast=NLLindexLast))

    self._recordScaffoldReads = False
    return module

  ##############################################################################
  # noLoadLoop
  # Create the no load loop (NLL)
  #
  # isOptNLL : the NLL is to be optimized for the alpha=1 and non-edge case
  ##############################################################################
  def noLoadLoop( self, kernel, tensorParametersA, tensorParametersB, isOptNLL, isNGLL, pack, packPre, NLLindex=0, NLLnum=1, useTailloopInNll=False, remainPgr=0):
    module = Module("noLoadLoop")
    # RAP: one resident k-tile per emit-once section. The unroll loop body owns
    # k-tile 0, the NGLLs own the middle ones (outermost NGLL has the largest
    # remainPgr and runs earliest), and the NLL owns the last.
    if kernel["ReuseAcrossPersistent"]:
      numKTiles = self.rapResidentKTiles(kernel)
      self.states.rapKTileIdx = numKTiles - 1 - remainPgr if isNGLL else numKTiles - 1
    LoopNameComment = "NoGlobalLoadLoop" if isNGLL else "NoLoadLoop"
    if useTailloopInNll:
      LoopNameComment = "TailLoop in " + LoopNameComment
    if remainPgr >= 1:
      LoopNameComment += "_%d"%remainPgr
    isOptNLLComment = "Opt" if isOptNLL else "Ord"
    startComment = "%s. %s - Begin " % (isOptNLLComment, LoopNameComment)
    if NLLnum > 1:
      startComment = startComment + "%u/%u"%(NLLindex+1, NLLnum)
    module.addComment2(startComment)
    NLLfirst = True
    NLLlast = True
    PGR = kernel["PrefetchGlobalRead"]
    if PGR >= 3 and isNGLL:
      # PGR>=3 case, add a label for early exit destination
      LabelNGLL = Label(early_exit_label(remainPgr), "")
      module.add(LabelNGLL)
      # PGR>=3 and NGLL case, we need GR inc code only at the first NGLL (remainPgr = PGR - 2)
      # Later, we need to make it empty to avoid generating unnecessary inc code
      if remainPgr == PGR - 2:
        self.codes.globalReadIncrements = self.globalReadIncrementAB(kernel, None, None, self.states.unrollIdx, 0)

    if PGR >= 2:
      # PGR>=2 case NoLoadLoop(NLL) is generated twice
      # we need to distinguish them to generate proper code at each NLL
      if isNGLL:
        NLLlast = False
      else:
        # PGR=2 and not isNGLL means second NoLoadLoop for PGR2.
        # Need to avoid generating duplicated code which is already generated in NGLL(first NoLoadLoop for PGR=2)
        NLLfirst = False
    if isNGLL:
      self.codes.perIterLocalWrite = deepcopy(self.codes.perIterLocalWriteCodeNGLL)
      # perIterLocalWriteCodeNGLL may be generated before ldsWriteTokenIdx flips to
      # the current LDS buffer, so refresh each local-write instruction token here.
      localWriteMemToken = MemTokenData([self.states.ldsWriteTokenIdx])
      for _, localWriteCode in self.codes.perIterLocalWrite:
        for item in localWriteCode.flatitems():
          if sched_is_ds_store(item):
            item.setMemToken(localWriteMemToken)
            # Keep debug/comment text aligned with the actual updated memory token.
            if isinstance(item.comment, str):
              syncComment = "sync LDS%u"%(self.states.ldsWriteTokenIdx)
              item.comment = item.comment.replace("sync LDS0", syncComment).replace("sync LDS1", syncComment)
      self.states.perIterLocalWriteCanSkip = [ 0 for i in range (kernel["LoopIters"]) ]
      if kernel["ExpandPointerSwap"] == 1 or self.states.scheduleIterAlg==0:
        self.codes.globalReadA = StructuredModule() # empty
        self.codes.globalReadMXSA = StructuredModule() # empty
        self.codes.globalReadMXSB = StructuredModule() # empty
        self.codes.globalReadB = StructuredModule() # empty
    #else:
    if not isNGLL:
      self.codes.dtlsM0UpdateA = StructuredModule()
      self.codes.globalReadA = StructuredModule() # empty
      self.codes.dtlsM0UpdateMXSA = StructuredModule()
      self.codes.globalReadMXSA = StructuredModule() # empty
      self.codes.dtlsM0UpdateMXSB = StructuredModule()
      self.codes.globalReadMXSB = StructuredModule() # empty
      self.codes.dtlsM0UpdateB = StructuredModule()
      self.codes.globalReadB = StructuredModule() # empty
      # PGR2 + DTV case, we still need global read inc code in NLL
      tPAlocal = None
      tPBlocal = None
      if PGR == 2 and kernel["DirectToVgprA"]:
        tPAlocal = tensorParametersA # generate inc A code
      if PGR == 2 and kernel["DirectToVgprB"]:
        tPBlocal = tensorParametersB # generate inc B code
      if PGR <= 2:
        self.codes.globalReadIncrements = self.globalReadIncrementAB(kernel, tPAlocal, tPBlocal, self.states.unrollIdx, 0)
      self.codes.localWriteA = Module()
      self.codes.localWriteB = Module()

    # re-calculate loop counter for tailloopInNll
    if useTailloopInNll:
      module.add(self.calculateLoopNumIter(kernel, tensorParametersA, tensorParametersB, -1, tailloopInNll=True, NLLindex=NLLindex))

    openSum = self.openSumAtLeastUnroll(kernel, prefetch=False, isOptNLL=isOptNLL, isNGLL=isNGLL, NLLindex=NLLindex, NLLnum=NLLnum, \
                                        tailloopInNll=useTailloopInNll)
    module.add(openSum)

    papPriorSync = False
    if not self.states.numItersPLR and not kernel["UseCustomMainLoopSchedule"]:
      if kernel["DirectToLdsA"] or kernel["DirectToLdsB"]:
        vlcntVal = remainPgr if kernel["PrefetchGlobalRead"] >= 2 and isNGLL else 0
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, vlcntVal, -1, -1, "10wait for global read"))
      if not kernel["NoLdsWriteCode"]:
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, "4wait for local write"))
      elif (kernel["enableTDMA"] and kernel["enableTDMB"]
            and (not kernel.get("UseLoopModel", False) or useTailloopInNll)):
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "wait for TDM tensor loads"))
      module.add(self._syncThreads(kernel, "wait for local write done, sync"))
      papPriorSync = True
    elif (kernel["enableTDMA"] and kernel["enableTDMB"]
          and (not kernel.get("UseLoopModel", False) or useTailloopInNll)):
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "wait for tensor load to finish"))
      module.add(self._syncThreads(kernel, "wait for tensor load done, sync"))
      papPriorSync = True

    isPapNll = (not isOptNLL and not isNGLL and NLLindex == NLLnum - 1
                and self.isPrefetchAcrossPersistentEnabled(kernel))

    if isPapNll:
      module.add(self.prefetchAcrossPersistent(kernel, tensorParametersA, tensorParametersB,
                                               skipBarrier=papPriorSync))

    # generate no Load Loop Body code
    body = self.noLoadLoopBody(kernel, tensorParametersA, tensorParametersB, pack, packPre, isOptNLL, isNGLL, NLLfirst, NLLlast, NLLindex=NLLindex, \
                               NLLnum=NLLnum, useTailloopInNll=useTailloopInNll, remainPgr=remainPgr)
    if _loopReadsFeedOwnTrip(kernel, self.states.numItersPLR):
      # Without local-read prefetch the NGLL and NLL ds_loads feed their own WMMAs, as in the
      # unroll loop: there is no next trip to hide a held-back load, so StinkyTofu's DsSpread
      # must not pace them. With local-read prefetch they stay spread, the NLL included.
      body = noDsSpreadModule(body)
    module.add(body)

    if self.do["executeToLoopEnd"] and isOptNLL:
      module.add(self.functionEnd(kernel, addLabel=False))

    # Close code is necessary for both first and last (NGLL case(=NLLfirst) needs label)
    module.add(self.closeSumAtLeastUnroll(kernel, tensorParametersA, tensorParametersB, prefetch=False, isOptNLL=isOptNLL, isNGLL=isNGLL, \
                                          isNotLast=(NLLindex<(NLLnum-1)), tailloopInNll=useTailloopInNll, remainPgr=remainPgr))

    if self.states.FactorDim == 3:
      self.updateBranchPlaceHolder(module, ["skipOptNLL_placeholder", "skipOptNLL_scc1_placeholder"] , ["OptNLL_End", "OptNLL_End"], ["SCBranchSCC0", "SCBranchSCC1"])
    return module

  ##############################################################################
  # Loop Body
  # When UnrollLoopSwapGlobalReadOrder is enabled,
  # dsWriteBA is to do ds_write B first.
  # grBA is to do buffer_load B first.
  ##############################################################################
  def _loopBody( self, kernel, tensorParametersA, tensorParametersB, pack, packPre, lc, loopCopies, finalLoop, firstIter=False, dsWriteBA=False, grBA=False, isDTVGRSecondBuf=False, skipClose=False, nta=0, ntb=0, rapKTile=0 ):
    module = Module("loopBody")
    expand = kernel["ExpandPointerSwap"]
    # initialize SubTileIdx
    self.states.SubTileIdx = 1 if self.states.numItersPLR and kernel["numSubTiles"] else 0
    # RAP: this copy of the body owns one resident k-tile. The loop counter
    # arithmetic makes the shell run exactly once, so a copy and a k-tile are
    # one-to-one.
    self.states.rapKTileIdx = rapKTile

    # not generate openLoop for firstIter
    if not firstIter:
      module.addComment2("Unrolled Loop %u/%u - Begin" % (lc+1, loopCopies))
    if kernel["PrefetchGlobalRead"] and not self.states.numItersPLR and not kernel["_ScheduleIterAlg"] == 2 and not kernel["UseCustomMainLoopSchedule"]:
      if kernel["DirectToLdsA"] or kernel["DirectToLdsB"]:
        vlcntVal = kernel["PrefetchGlobalRead"] - 1 if kernel["PrefetchGlobalRead"] >= 2 else 0
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, vlcntVal, -1, -1, "11wait for global read"))
      if not kernel["NoLdsWriteCode"]:
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 1, 0, -1, "1wait for local write"))
      elif kernel["enableTDMA"] and kernel["enableTDMB"]:
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "wait for tensor load to finish"))
      module.add(self._syncThreads(kernel, "4sync for global read, PGR->LW needs sync"))
    elif (kernel["PrefetchGlobalRead"] and kernel["enableTDMA"] and kernel["enableTDMB"]
          and (not kernel.get("UseLoopModel", False) or self.states.inTailLoop)):
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "wait for tensor load to finish"))
      module.add(self._syncThreads(kernel, "wait for tensor load to finish, PGR->LW needs sync"))

    module.addComment1("Begin Each Unroll: Check VGPR.checkin for INT8 LW")

    # swap the order of global read (B->A)
    # - swapAB (grBA=True)
    # - isSwapGlobalReadOrderForDtvOrDtl is true
    tensorParameters1st, tensorParameters2nd = self._dcpThickThinIssueOrder(
      kernel, tensorParametersA, tensorParametersB)
    tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]
    tc1 = tensorParameters1st["tensorChar"]
    tc2 = tensorParameters2nd["tensorChar"]
    if (not self._dcpDivergent(kernel)
        and (grBA==True or self.isSwapGlobalReadOrderForDtvOrDtl(kernel))):
      tensorParameters1st, tensorParameters2nd = tensorParameters2nd, tensorParameters1st
      tc1, tc2 = tc2, tc1

    # unrolled loop: global read A, B
    # M0 update for directToLds, skip if using custom main loop schedule
    self.codes.dtlsM0UpdateA = self.directToLdsM0Update(kernel, 1, tensorParameters1st, kernel["UseCustomMainLoopSchedule"])
    if "MX" in tensorParameters1st:
      self.codes.dtlsM0UpdateMXSA = self.directToLdsM0Update(kernel, 1, tensorParameters1st["MX"], skipWait=True)
    else:
      self.codes.dtlsM0UpdateMXSA = StructuredModule()
    if "MX" in tensorParameters2nd:
      self.codes.dtlsM0UpdateMXSB = self.directToLdsM0Update(kernel, 1, tensorParameters2nd["MX"], skipWait=True)
    else:
      self.codes.dtlsM0UpdateMXSB = StructuredModule()
    # skip wait for DTL if global load 1st is DTL
    skip2ndWaitForDtl = kernel["DirectToLds%s"%tc1] or kernel["UseCustomMainLoopSchedule"]
    self.codes.dtlsM0UpdateB = self.directToLdsM0Update(kernel, 1, tensorParameters2nd, skip2ndWaitForDtl)
    tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]

    if kernel["PrefetchGlobalRead"] > 1:
      # swap Tensor memToken before doing global read
      self.states.ldsTensorTokenIdx = \
          self._nextLdsToken(self.states.ldsTensorTokenIdx)
      if self.states.dcpTokenGate:
        self._dcpAdvanceTokens("Tensor")

    g2lBufIdx1st = 0
    if kernel.get("UseLoopModel", False) and not kernel["UseCustomMainLoopSchedule"]:
      # GIR emits these reads. makeSchedule still wants the two increment names.
      self.codes.globalReadA = StructuredModule()
      self.codes.globalReadMXSA = StructuredModule()
      self.codes.globalReadMetadata = StructuredModule()
      self.codes.globalReadMXSB = StructuredModule()
      self.codes.globalReadB = StructuredModule()
      if kernel["PrefetchGlobalRead"] <= 1:
        self.states.ldsTensorTokenIdx = \
            self._nextLdsToken(self.states.ldsTensorTokenIdx)
        if self.states.dcpTokenGate:
          self._dcpAdvanceTokens("Tensor")
      self.codes.globalReadIncrements = Module("globalReadIncrementAB")
      self.codes.globalReadIncrements.add(Module("globalReadIncrementA"))
      self.codes.globalReadIncrements.add(Module("globalReadIncrementB"))
      globalReadIncACode = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementA")
      globalReadIncBCode = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementB")
    else:
      if grBA==True or (kernel["DirectToVgpr%s"%tc1] and isDTVGRSecondBuf):
        # use second buffer
        g2lBufIdx1st = 1
      self.codes.globalReadA = self.globalReadDo(kernel, 1, tensorParameters1st, unrollLoopIdx=lc, g2lBufIdx=g2lBufIdx1st, tPM=tPM)
    if "MX" in tensorParameters1st:
      g2lBufIdx1st = 0
      if grBA==True or (kernel["DirectToVgprMXS%s"%tc1] and isDTVGRSecondBuf):
        # use second buffer
        g2lBufIdx1st = 1
      self.codes.globalReadMXSA = self.globalReadDo(kernel, 1, tensorParameters1st["MX"], unrollLoopIdx=lc, g2lBufIdx=g2lBufIdx1st)
    else:
      self.codes.globalReadMXSA = StructuredModule()

    # unrolled loop: global read Metadata
    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"] and kernel["enableTDMMetadata"]:
      self.codes.globalReadMetadata = self.globalReadDo(kernel, 1, tPM, unrollLoopIdx=lc, g2lBufIdx=0)
    else:
      self.codes.globalReadMetadata = StructuredModule() # empty

    if "MX" in tensorParameters2nd:
      g2lBufIdx2nd = 0
      if grBA==True or (kernel["DirectToVgprMXS%s"%tc2] and isDTVGRSecondBuf):
        # use second buffer
        g2lBufIdx2nd = 1
      self.codes.globalReadMXSB = self.globalReadDo(kernel, 1, tensorParameters2nd["MX"], unrollLoopIdx=lc, g2lBufIdx=g2lBufIdx2nd)
    else:
      self.codes.globalReadMXSB = StructuredModule()
    g2lBufIdx2nd = 0
    if grBA==True or (kernel["DirectToVgpr%s"%tc2] and isDTVGRSecondBuf):
      # use second buffer
      g2lBufIdx2nd = 1
    self.codes.globalReadB = self.globalReadDo(kernel, 1, tensorParameters2nd, unrollLoopIdx=lc, g2lBufIdx=g2lBufIdx2nd, tPM=tPM)

    if self._dcpDivergent(kernel) and tc1 == "B":
      self.codes.dtlsM0UpdateA, self.codes.dtlsM0UpdateB = \
        self.codes.dtlsM0UpdateB, self.codes.dtlsM0UpdateA
      self.codes.dtlsM0UpdateMXSA, self.codes.dtlsM0UpdateMXSB = \
        self.codes.dtlsM0UpdateMXSB, self.codes.dtlsM0UpdateMXSA
      self.codes.globalReadA, self.codes.globalReadB = \
        self.codes.globalReadB, self.codes.globalReadA
      self.codes.globalReadMXSA, self.codes.globalReadMXSB = \
        self.codes.globalReadMXSB, self.codes.globalReadMXSA

    if kernel["PrefetchGlobalRead"] <= 1:
      # swap Tensor memToken after doing global read
      self.states.ldsTensorTokenIdx = \
          self._nextLdsToken(self.states.ldsTensorTokenIdx)
      if self.states.dcpTokenGate:
        self._dcpAdvanceTokens("Tensor")

    # unrolled loop: increment global read addresses
    self.codes.globalReadIncrements = self.globalReadIncrementAB(kernel, tensorParametersA, tensorParametersB, self.states.unrollIdx, 0)
    globalReadIncACode  = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementA")
    globalReadIncBCode  = self.codes.globalReadIncrements.findNamedItem("globalReadIncrementB")

    self.codes.gl2PrefetchIncrement = Module()
    self.codes.gl2Prefetch = Module()
    # SIA0 returns before it schedules these once GIR owns the steady issue, so building
    # them only raises the SGPR high-water. The pre-loop primes still emit.
    if kernel["PrefetchGL2"] and not kernel.get("UseLoopModel", False):
      self.codes.gl2PrefetchIncrement = self.gl2PrefetchIncrementFor(kernel, tensorParametersA, tensorParametersB)
      self.codes.gl2Prefetch = Module()
      self.codes.gl2Prefetch.add(self.gl2PrefetchIssueLoad(kernel, tensorParametersA, tensorParametersB))
      

    if not kernel["NoLdsWriteCode"]:
      self.codes.localWriteA = self.localWriteDo(kernel, tensorParametersA)
      if "MX" in tensorParametersA:
        self.codes.localWriteMXSA = self.localWriteDo(kernel, tensorParametersA["MX"])
      else:
        self.codes.localWriteMXSA = Module()
      if "MX" in tensorParametersB:
        self.codes.localWriteMXSB = self.localWriteDo(kernel, tensorParametersB["MX"])
      else:
        self.codes.localWriteMXSB = Module()
      self.codes.localWriteB = self.localWriteDo(kernel, tensorParametersB)
    else:
      self.codes.localWriteA = Module()
      self.codes.localWriteMXSA = Module()
      self.codes.localWriteMXSB = Module()
      self.codes.localWriteB = Module()

    # localWriteEndIter is used to determine which iteration to put sync
    # if PGR=0, GR,LW,sync,LR will put at front of loop.
    localWriteEndIter = kernel["LoopIters"] - self.states.numItersPLR - 1

    # Schedule the global read, global read inc, and writes:
    unrollLoopHeaderCodeScheduled = False
    if not kernel["PrefetchGlobalRead"]:
      unrollLoopHeaderCodeScheduled = True
      self.makeSchedule(kernel, tensorParametersA, tensorParametersB, localWriteEndIter, firstIter=firstIter)
      module.add(self.codes.unrollLoopHeader)

    # if not prefetch global, localWrite before mac's
    if not kernel["PrefetchGlobalRead"]:
      # unrolled loop: local write A, B
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "5wait for global read"))
      module.add(self._syncThreads(kernel, "PGR=0, prior iter done reading lds, LW wait LR, sync"))
      if not kernel["NoLdsWriteCode"]:
        module.addComment1("local write a")
        tempLWCodeModA = self.localWriteDo(kernel, tensorParametersA)
        module.add(tempLWCodeModA)
        if "MX" in tensorParametersA:
          module.addComment1("local write mxsa")
          tempLWCodeModMXSA = self.localWriteDo(kernel, tensorParametersA["MX"])
          module.add(tempLWCodeModMXSA)
        if "MX" in tensorParametersB:
          module.addComment1("local write mxsb")
          tempLWCodeModMXSB = self.localWriteDo(kernel, tensorParametersB["MX"])
          module.add(tempLWCodeModMXSB)
        module.addComment1("local write b")
        tempLWCodeModB = self.localWriteDo(kernel, tensorParametersB)
        module.add(tempLWCodeModB)
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, "2prefetch wait for local write"))
        module.add(self._syncThreads(kernel, "After LW code, sync"))
      # debug Local state
      """
      module.add("    /* print Local state */" + self.endLine)
      module.add("    for (unsigned int i = serial; i < LDS_NUM_ELEMENTS; i+=NUM_THREADS) {%s" % self.endLine)
      module.add("      printf(\\\"localMemory[%%06u] = %%.0f\\\\n\\\", i, localMemory[i]);%s" )
          % self.endLine
      module.add("    }" + self.endLine)
      """

    tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]

    # unrolled loop: prefetch local
    if self.states.numItersPLR and not kernel["PrefetchGlobalRead"]:
      for plrIdx in range(0, self.states.numItersPLR):
        pack[plrIdx] = Module()
        packPre[plrIdx] = Module()
        for iui in range(0,kernel["InnerUnroll"]):
          if iui*self.states.numReadsIterCoalescedA < kernel["InnerUnroll"]:
            module.addComment1("prefetch local a")
            localReadCodeA, packCodeA, packPreA = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadA, iui*self.states.numReadsIterCoalescedA, 0, tensorParametersA)
            module.add(localReadCodeA)
            pack[plrIdx].add(packPreA) # no packPre scheduling for PGR0
            pack[plrIdx].add(packCodeA)
          if kernel["ProblemType"]["MXBlockA"]:
            if iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"]:
              module.addComment1("prefetch local mxsa")
              localReadCodeMXSA, packCodeMXSA, packPreMXSA = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMXSA, iui*self.states.numReadsIterCoalescedMXSA, 0, tensorParametersA["MX"])
              module.add(localReadCodeMXSA)
              pack[plrIdx].add(packPreMXSA)
              pack[plrIdx].add(packCodeMXSA)
          if kernel["ProblemType"]["MXBlockB"]:
            if iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"]:
              module.addComment1("prefetch local mxsb")
              localReadCodeMXSB, packCodeMXSB, packPreMXSB = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMXSB, iui*self.states.numReadsIterCoalescedMXSB, 0, tensorParametersB["MX"])
              module.add(localReadCodeMXSB)
              pack[plrIdx].add(packPreMXSB)
              pack[plrIdx].add(packCodeMXSB)
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            if iui*self.states.numReadsIterCoalescedMetadata < kernel["InnerUnroll"]: # no local read code if DirectToVgpr is enabled
              module.addComment1("prefetch local metadata")
              localReadCodeM, packCodeM, packPreM = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMetadata, iui*self.states.numReadsIterCoalescedMetadata, 0, tPM)
              module.add(localReadCodeM)
              pack[plrIdx].add(packPreM) # no packPre scheduling for PGR0
              pack[plrIdx].add(packCodeM)
          if iui*self.states.numReadsIterCoalescedB < kernel["InnerUnroll"]:
            module.addComment1("prefetch local b")
            localReadCodeB, packCodeB, packPreB = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadB, iui*self.states.numReadsIterCoalescedB, 0, tensorParametersB)
            module.add(localReadCodeB)
            pack[plrIdx].add(packPreB) # no packPre scheduling for PGR0
            pack[plrIdx].add(packCodeB)

          if iui*self.states.numReadsIterCoalescedA < kernel["InnerUnroll"]:
            module.addComment0("local read increment a")
            module.add(self.localReadInc(kernel, iui, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            if iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"]:
              module.addComment0("local read increment mxsa")
              module.add(self.localReadInc(kernel, iui, tensorParametersA["MX"]))
          if kernel["ProblemType"]["MXBlockB"]:
            if iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"]:
              module.addComment0("local read increment mxsb")
              module.add(self.localReadInc(kernel, iui, tensorParametersB["MX"]))
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            numReadsIterCoalesced = self.states.numReadsIterCoalescedB if kernel["ProblemType"]["Sparse"] == 2 else self.states.numReadsIterCoalescedA
            if iui*numReadsIterCoalesced < kernel["InnerUnroll"]:
              module.addComment0("local read increment metadata")
              module.add(self.localReadInc(kernel, iui, tPM))
          if iui*self.states.numReadsIterCoalescedB < kernel["InnerUnroll"]:
            module.addComment0("local read increment b")
            module.add(self.localReadInc(kernel, iui, tensorParametersB))

    pflr = self.states.numItersPLR  # how many pf already done above

    # Store instruction streams across all iterations
    MfmaCodeAllIters = Module()
    LRSwapAAllIters = Module()
    LRSwapBAllIters = Module()
    LWSwapAAllIters = Module()
    LWSwapBAllIters = Module()
    LRCodeAAllIters = []
    LRCodeBAllIters = []
    PackCodeAAllIters = []
    PackCodeBAllIters = []
    # the loop model: accumulate the per-u order-independent scaffold (GR-inc + LDS swaps +
    # tokens) across the uIdx loop; emitted once after the walker's full unroll.
    LoopModelScaffold = Module("LoopModelScaffold")
    # GIR owns these reads. Keep the offset and the read count; do not build the modules this walk drops.
    self._recordScaffoldReads = kernel.get("UseLoopModel", False) and not kernel["UseCustomMainLoopSchedule"]

    ############################################################################
    # unrolled loop: mac iterations
    ############################################################################
    # double/quadruple the number of compute loop for each DepthU's worth of data read
    for uIdx in range(0, kernel["LoopIters"]):
      u = uIdx % kernel["LoopIters"]    #   u: index in compute loop (in contrast to the notion of global read loop)

      if kernel["UseCustomMainLoopSchedule"]:
        LRCodeAAllIters.append(Module())
        LRCodeBAllIters.append(Module())
        PackCodeAAllIters.append(Module())
        PackCodeBAllIters.append(Module())
      if u==0: # if at start of subloop...
        # ...update local write code
        if not kernel["NoLdsWriteCode"]:
          if dsWriteBA:
            self.codes.localWriteA = self.localWriteDo(kernel, tensorParametersB, swapAB=1)
            if "MX" in tensorParametersB:
              self.codes.localWriteMXSA = self.localWriteDo(kernel, tensorParametersB["MX"], swapAB=1)
            else:
              self.codes.localWriteMXSA = Module()
            if "MX" in tensorParametersA:
              self.codes.localWriteMXSB = self.localWriteDo(kernel, tensorParametersA["MX"], swapAB=1)
            else:
              self.codes.localWriteMXSB = Module()
            self.codes.localWriteB = self.localWriteDo(kernel, tensorParametersA, swapAB=1)
          else:
            self.codes.localWriteA = self.localWriteDo(kernel, tensorParametersA)
            if "MX" in tensorParametersA:
              self.codes.localWriteMXSA = self.localWriteDo(kernel, tensorParametersA["MX"])
            else:
              self.codes.localWriteMXSA = Module()
            if "MX" in tensorParametersB:
              self.codes.localWriteMXSB = self.localWriteDo(kernel, tensorParametersB["MX"])
            else:
              self.codes.localWriteMXSB = Module()
            self.codes.localWriteB = self.localWriteDo(kernel, tensorParametersB)
        else:
          self.codes.localWriteA = Module()
          self.codes.localWriteMXSA = Module()
          self.codes.localWriteMXSB = Module()
          self.codes.localWriteB = Module()

        if not unrollLoopHeaderCodeScheduled:
          self.makeSchedule(kernel, tensorParametersA, tensorParametersB, localWriteEndIter, firstIter=firstIter, lastLoop=False, lastLc=(lc==loopCopies-1))
          module.add(self.codes.unrollLoopHeader)

      # which loop iteration to reset the LRO,
      # note if PLR=0, isResetLroIter is False for all u
      isResetLroIter = 1 if kernel["ForceUnrollSubIter"] else (u == localWriteEndIter)
      isSwapAndResetLwoIter = (u == localWriteEndIter)
      isSwapLroIter = isResetLroIter
      if kernel["_ScheduleIterAlg"] == 3:
        isSwapAndResetLwoIter = (u == self.states.lwEndMfmaIndex//(self.states.numMfmaPerIter))
      if kernel["TDMPlusLdsBuf"]:
        isSwapAndResetLwoIter = (u == 0)
      extraComment = ""
      if isResetLroIter:
        extraComment += " (reset local read pointers iteration) "
      if isSwapAndResetLwoIter:
        extraComment += " (swap and reset local write pointers iteration) "
      if isSwapLroIter:
        extraComment += " (swap local read pointers iteration) "

      if kernel["ForceUnrollSubIter"]:
        module.addComment1("subiter %u"%(u))
      else:
        module.addComment1("iter %u%s"%(u,extraComment))

      plrIdx = (u+pflr) % self.states.numVgprBuffer
      plrIdxDTV = (u+pflr) % kernel["LoopIters"]
      packPreIdx = (u+pflr) % self.states.numPackBuffer
      packIdx = u % self.states.numPackBuffer
      # hack: full pack prefetch case, move local read for next loop 1 iter ahead (no change for CMS)
      uNext = u
      if kernel["ForceUnrollSubIter"] and self.states.doFullPackCodePrefetch and u >= self.states.numVgprBuffer and not kernel["UseCustomMainLoopSchedule"]:
        if u == kernel["LoopIters"] - 2:
          uNext = kernel["LoopIters"] - 1
          self.states.SubTileIdx = 0 # hack: force to idx0 for next loop
        elif u == kernel["LoopIters"] - 1:
          uNext = kernel["LoopIters"] - 2
      packStoreIdx = (uNext+pflr) % self.states.numPackBuffer

      # vregSetIdx for DTV
      # use oppsite side of GR buffer
      vregSetIdxMFMA = 1 if (kernel["DirectToVgprA"] or kernel["DirectToVgprB"]) and (not isDTVGRSecondBuf) else 0
      vregSetIdxLR = vregSetIdxMFMA
      if kernel["LoopIters"] > 1 and u+pflr >= kernel["LoopIters"]:
        # use next vregSet for the last loopIter (exception: LoopIters==1)
        # LoopIters==1 case, local read is for the current iteration and not for the next iteration
        vregSetIdxLR = (vregSetIdxLR + 1) % loopCopies
        # final loop case, use vregSetIdx for noLoadLoop (NGLL(PGR2) or NLL(PGR1))
        if finalLoop:
          # finalLoop case, this is for NoLoadLoop (NGLL(PGR2) or NLL(PGR1))
          # PGR2 case, next is NGLL. Use first set
          # PGR1 case, next is NLL. Use second set
          vregSetIdxLR = 0 if kernel["PrefetchGlobalRead"] >= 2 and kernel["PrefetchGlobalRead"] % 2 == 0 else 1

      localReads = Module()
      localReadsA = Module()
      localReadsMXSA = Module()
      localReadsMXSB = Module()
      localReadsB = Module()
      localReadsMXSB = Module()
      localReadsM = Module()
      localReadsSecondHalf = Module()

      pointerLWCode = Module()
      pointerLRCode = Module()
      waitCode = Module()  # may be overwritten (not added to) below
      macIterCode = Module()
      waitLWCode = Module()
      syncCode = Module()

      hasLiveLdsData = kernel["PrefetchGlobalRead"]
      # reads for current loop are done in previous iteration because of wider local read
      doReadA    = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadA - self.states.numItersPLR)
      doReadMXSA = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadMXSA - self.states.numItersPLR)
      doReadMXSB = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadMXSB - self.states.numItersPLR)
      doReadB    = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadB - self.states.numItersPLR)
      doReadM    = (u < kernel["LoopIters"]/self.states.numIterPerCoalescedReadMetadata - self.states.numItersPLR)

      if kernel["ForceUnrollSubIter"]:
        doReadA = 1 if u == 0 else 0
        doReadMXSA = 1 if u == 0 else 0
        doReadMXSB = 1 if u == 0 else 0
        doReadB = 1 if u == 0 else 0
        doReadM = 1 if u == 0 else 0

      # reads for next loop
      doNext = uNext > localWriteEndIter
      doReadA = doReadA or (hasLiveLdsData and doNext)
      doReadMXSA = doReadMXSA or (hasLiveLdsData and doNext)
      doReadMXSA = doReadMXSA and kernel["ProblemType"]["MXBlockA"]
      doReadMXSB = doReadMXSB or (hasLiveLdsData and doNext)
      doReadMXSB = doReadMXSB and kernel["ProblemType"]["MXBlockB"]
      doReadB = doReadB or (hasLiveLdsData and doNext)
      doReadM = doReadM or (hasLiveLdsData and doNext)
      doReadM = doReadM and (kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"])
      # RAP: the resident operand reads into its own k-tile's buffer set and skips
      # the reads the reuse copy already holds; past the last resident k-tile no
      # operand reads, since the section the lookahead feeds does not exist.
      rapIdxA = self.rapResidentBufferIdx(kernel, "A", u + pflr, plrIdx)
      rapIdxMXSA = self.rapResidentBufferIdx(kernel, "MXSA", u + pflr, plrIdx)
      rapIdxB = self.rapResidentBufferIdx(kernel, "B", u + pflr, plrIdx)
      rapIdxMXSB = self.rapResidentBufferIdx(kernel, "MXSB", u + pflr, plrIdx)
      rapPastBlock = self.rapLookaheadLeavesBlock(kernel, u + pflr)
      doReadA = doReadA and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "A")
      doReadMXSA = doReadMXSA and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "MXSA")
      doReadB = doReadB and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "B")
      doReadMXSB = doReadMXSB and not rapPastBlock and not self.rapSkipsResidentLoads(kernel, "MXSB")
      # Prefetch reads for next loop target LDS1; current iteration reads target LDS0
      if hasLiveLdsData and doNext and not self.states.lockLdsReadTokenSwap:
        # swap LR buffer
        self.states.ldsReadTokenIdx = self._nextLdsToken(self.states.ldsReadTokenIdx)
        if self.states.dcpTokenGate:
          self._dcpAdvanceTokens("Read")
      if kernel["_HalfPLR"]:
        self.states.halfPLRGroups = self.getHalfPLRGroups(kernel, lc, (u+pflr))
      for iui in range(0,kernel["InnerUnroll"]):
        reverseLocalReadSides = self.states.localReadSideOrder[0] == "B"
        emittedReadsA = Module() if reverseLocalReadSides else localReads
        emittedReadsB = Module() if reverseLocalReadSides else localReads
        emittedReadsM = Module() if reverseLocalReadSides else localReads
        emittedReadIncsA = Module() if reverseLocalReadSides else localReads
        emittedReadIncsB = Module() if reverseLocalReadSides else localReads
        emittedReadIncsM = Module() if reverseLocalReadSides else localReads
        # use full prefetch only for next loop
        usePLRPackA = self.states.doFullPackCodePrefetch and (doNext or u == 0)
        usePLRPackB = self.states.doFullPackCodePrefetch and (doNext or kernel["ForceUnrollSubIter"])
        usePLRPackBNext = usePLRPackB and (kernel["ForceUnrollSubIter"] and u == 0)
        doReadA = doReadA and iui*self.states.numReadsIterCoalescedA < kernel["InnerUnroll"]
        doReadMXSA = doReadMXSA and iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"]
        doReadMXSB = doReadMXSB and iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"]
        doReadB = doReadB and iui*self.states.numReadsIterCoalescedB < kernel["InnerUnroll"]
        doReadM = doReadM and iui*self.states.numReadsIterCoalescedMetadata < kernel["InnerUnroll"]
        if doReadA:
          emittedReadsA.addComment1("local read a")
          bufferIdx = rapIdxA*self.states.numIterPerCoalescedReadA
          if self.states.packDTVA or self.states.convDTVA:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadA + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeA, packCodeA, packPreA = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedA, 0, tensorParametersA)
          if kernel["HalfPLRA"]:
            lrCnt = countLocalRead(localReadCodeA)
            assert lrCnt % 2 == 0, "HalfPLR does not support odd number of local reads"
            halfCnt = lrCnt // 2
            readItems = localReadCodeA.flatitems()
            while readItems:
              item = readItems.pop(0)
              emittedReadsA.add(item)
              halfCnt -= countLocalRead(item)
              if halfCnt <= 0:
                assert halfCnt == 0, "two half not balanced"
                break
            tmpModule = Module()
            tmpModule.addItems(readItems)
            localReadsSecondHalf.add(tmpModule)
          else:
            emittedReadsA.add(localReadCodeA)
          localReadsA.add(localReadCodeA)
          # packPre code
          if doNext and self.states.doPackPreSchedulingNextLoop or self.states.doPackPreSchedulingThisLoop:
            # do pack pre scheduling for this loop. Put packPreCode to packPre
            packPre[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packPreA)
          else:
            # otherwise, put pack pre to pack
            pack[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packPreA)
          # pack code
          if usePLRPackA:
            # put pack code to packPre
            packPre[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packCodeA)
          else:
            pack[packStoreIdx*self.states.numIterPerCoalescedReadA].add(packCodeA)
          if kernel["UseCustomMainLoopSchedule"]:
            LRCodeAAllIters[uIdx].add(localReadCodeA)
            PackCodeAAllIters[uIdx].add(packPreA)
            PackCodeAAllIters[uIdx].add(packCodeA)
        if doReadMXSA:
          emittedReadsA.addComment1("local read maxa")
          bufferIdx = rapIdxMXSA*self.states.numIterPerCoalescedReadMXSA
          if self.states.packDTVA or self.states.convDTVA:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadMXSA + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeMXSA, packCodeMXSA, packPreMXSA = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedMXSA, 0, tensorParametersA["MX"])
          emittedReadsA.add(localReadCodeMXSA)
          localReadsMXSA.add(localReadCodeMXSA)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSA].add(packPreMXSA)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSA].add(packCodeMXSA)
          if kernel["UseCustomMainLoopSchedule"]:
            LRCodeAAllIters[uIdx].add(localReadCodeMXSA)
            PackCodeAAllIters[uIdx].add(packPreMXSA)
            PackCodeAAllIters[uIdx].add(packCodeMXSA)
        if doReadMXSB:
          emittedReadsB.addComment1("local read mxsb")
          bufferIdx = rapIdxMXSB*self.states.numIterPerCoalescedReadMXSB
          if self.states.packDTVB or self.states.convDTVB:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadMXSB + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeMXSB, packCodeMXSB, packPreMXSB = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedMXSB, 0, tensorParametersB["MX"])
          emittedReadsB.add(localReadCodeMXSB)
          localReadsMXSB.add(localReadCodeMXSB)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSB].add(packPreMXSB)
          pack[packStoreIdx*self.states.numIterPerCoalescedReadMXSB].add(packCodeMXSB)
          if kernel["UseCustomMainLoopSchedule"]:
            LRCodeAAllIters[uIdx].add(localReadCodeMXSB)
            PackCodeAAllIters[uIdx].add(packPreMXSB)
            PackCodeAAllIters[uIdx].add(packCodeMXSB)
        if doReadM:
          emittedReadsM.addComment1("local read metadata")
          plrIdxM = plrIdx*self.states.numIterPerCoalescedReadMetadata
          localReadCodeM, packCodeM, packPreM = self.localReadDo(kernel, plrIdxM, iui*self.states.numReadsIterCoalescedMetadata, 0, tPM)
          emittedReadsM.add(localReadCodeM)
          localReadsM.add(localReadCodeM)
          pack[plrIdxM].add(packPreM)
          pack[plrIdxM].add(packCodeM)
        if doReadB:
          emittedReadsB.addComment1("local read b")
          bufferIdx = rapIdxB*self.states.numIterPerCoalescedReadB
          if self.states.packDTVB or self.states.convDTVB:
            # DTV + pack or input conversion case, offset bufferIdx for local read packing instructions
            bufferIdx = plrIdxDTV*self.states.numIterPerCoalescedReadB + vregSetIdxLR * kernel["LoopIters"]
          localReadCodeB, packCodeB, packPreB = self.localReadDo(kernel, bufferIdx, iui*self.states.numReadsIterCoalescedB, 0, tensorParametersB)
          if kernel["HalfPLRB"]:
            lrCnt = countLocalRead(localReadCodeB)
            assert lrCnt % 2 == 0, "HalfPLR does not support odd number of local reads"
            halfCnt = lrCnt // 2
            readItems = localReadCodeB.flatitems()
            while readItems:
              item = readItems.pop(0)
              emittedReadsB.add(item)
              halfCnt -= countLocalRead(item)
              if halfCnt <= 0:
                assert halfCnt == 0, "two half not balanced"
                break
            tmpModule = Module()
            tmpModule.addItems(readItems)
            localReadsSecondHalf.add(tmpModule)
          else:
            emittedReadsB.add(localReadCodeB)
          localReadsB.add(localReadCodeB)
          # packPre code
          if doNext and self.states.doPackPreSchedulingNextLoop or self.states.doPackPreSchedulingThisLoop:
            # do pack pre scheduling for this loop. Put packPreCode to packPre
            packPre[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packPreB)
          else:
            # otherwise, put pack pre to pack
            pack[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packPreB)
          # pack code
          if usePLRPackB:
            # put pack code to packPre
            if usePLRPackBNext:
              # usePLRPackBNext case, put to the next pre pack
              packPre[(packStoreIdx+1)*self.states.numIterPerCoalescedReadB].add(packCodeB)
            else:
              packPre[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packCodeB)
          else:
            pack[packStoreIdx*self.states.numIterPerCoalescedReadB].add(packCodeB)
          if kernel["UseCustomMainLoopSchedule"]:
            LRCodeBAllIters[uIdx].add(localReadCodeB)
            PackCodeBAllIters[uIdx].add(packPreB)
            PackCodeBAllIters[uIdx].add(packCodeB)

        # Don't increment the LRO if we are going to reset them below:
        if not isResetLroIter or iui != kernel["InnerUnroll"]-1:
          if doReadA:
            emittedReadIncsA.addComment1("local read increment a")
            emittedReadIncsA.add(self.localReadInc(kernel, iui, tensorParametersA))
          if doReadMXSA:
            emittedReadIncsA.addComment1("local read increment mxsa")
            emittedReadIncsA.add(self.localReadInc(kernel, iui, tensorParametersA["MX"]))
          if doReadMXSB:
            emittedReadIncsB.addComment1("local read increment mxsb")
            emittedReadIncsB.add(self.localReadInc(kernel, iui, tensorParametersB["MX"]))
          if doReadM:
            emittedReadIncsM.addComment1("local read increment metadata")
            emittedReadIncsM.add(self.localReadInc(kernel, iui, tPM))
          if doReadB:
            emittedReadIncsB.addComment1("local read increment b")
            emittedReadIncsB.add(self.localReadInc(kernel, iui, tensorParametersB))
        if reverseLocalReadSides:
          localReads.add(emittedReadsB)
          localReads.add(emittedReadsM)
          localReads.add(emittedReadsA)
          localReads.add(emittedReadIncsB)
          localReads.add(emittedReadIncsM)
          localReads.add(emittedReadIncsA)

      if kernel["PrefetchGlobalRead"]:
        # wait code for DirectToVgpr
        if kernel["DirectToVgprA"] or kernel["DirectToVgprB"]:
          module.add(self.getWaitcntCodeForDirectToVgpr(kernel, tensorParametersA, tensorParametersB, localWriteEndIter, u))
        # put barrier at localWriteEndIter+1
        isBarrier = localWriteEndIter+1 if not self.states.doFullPackCodePrefetch else (u == self.states.syncPlrMfmaIndex // self.states.numMfmaPerIter)
        if (u == isBarrier) or \
           (self.states.doFullPackCodePrefetch and (u == self.states.syncPlrMfmaIndex // self.states.numMfmaPerIter)) or \
           (u == isBarrier%kernel["LoopIters"] and kernel["_ScheduleIterAlg"] == 2) or \
           (u == isBarrier%kernel["LoopIters"] and not self.states.numItersPLR \
            and kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["_ScheduleIterAlg"] == 0):
          # The 4th clause handles PLR=0 + TDM + SIA=0: numItersPLR==0 makes
          # isBarrier (= localWriteEndIter+1) equal to LoopIters, so the
          # canonical "u == isBarrier" emit above never fires inside the loop
          # body. The TDM tensor_load_to_lds issued at end of iter 0 would be
          # unsynced against the next trip's local reads from the swapped LDS
          # buffer. Emit the wait_tensorcnt+barrier at the wrapped position so
          # the previous trip's TDM has landed before this trip reads from it.
          # SIA gating is narrow on purpose: SIA=2 is handled above; SIA=3
          # relies on the loop-top tensor wait in _loopBody; SIA=1 isn't
          # exercised with TDM.
          if (kernel["DirectToLdsA"] or kernel["DirectToLdsB"]) and not self.states.scheduleGROverBarrier:
            vlcntVal = kernel["PrefetchGlobalRead"] - 1 if kernel["PrefetchGlobalRead"] >= 2 else 0
            waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, vlcntVal, -1, -1, \
                                      "wait for previous set of global reads"))
            waitLWCode.add(self._waitLocalReadsBeforeDirectToLdsBarrier(kernel, tensorParametersA, tensorParametersB))
          elif (kernel["enableTDMA"] and kernel["enableTDMB"]
                and (not kernel.get("UseLoopModel", False) or self.states.inTailLoop)):
            # TDM case: tensor_load_to_lds instructions (issued in prior iter) write to LDS via the
            # tensor counter. A s_wait_tensorcnt 0 is required before the barrier to guarantee all
            # TDM stores to LDS have landed before other waves read from that LDS buffer.
            waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, \
                                      "wait for TDM global reads"))
          # (no local write code. Global read wait for DirectToLds is already done)
          if not kernel["NoLdsWriteCode"]:
            waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, "3wait for local write"))
          elif (kernel["enableTDMA"] and kernel["enableTDMB"]
                and (not kernel.get("UseLoopModel", False) or self.states.inTailLoop)):
            waitLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, "wait for TDM tensor loads"))
          skipForceWaitcnt0 = False
          if kernel["DirectToVgprA"] or kernel["DirectToVgprB"] or kernel["DirectToLdsA"] or kernel["DirectToLdsB"] or \
             (kernel["enableTDMA"] and kernel["enableTDMB"]):
            # DTVA/B, DTLA/B, or TDM case: global read wait is handled above, skip force waitcnt0
            skipForceWaitcnt0 = True
          syncCode.add(self._syncThreads(kernel, "PGR, and wait until LW done to sync", skipForceWaitcnt0=skipForceWaitcnt0))
          if kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["PrefetchGlobalRead"] == 1:
            syncCode.add(self._syncThreads(kernel, "PGR1 and TDM, another wait to sync", skipForceWaitcnt0=skipForceWaitcnt0))

        if isSwapAndResetLwoIter: # ResetLroIter
          # Swap local write memory token
          self.states.ldsWriteTokenIdx = \
            self._nextLdsToken(self.states.ldsWriteTokenIdx)
          if kernel["ExpertSchedulingMode"] > 0:
            pointerLWCode.add(SWaitAlu(vm_vsrc=0, comment="wait for local read to vgpr complete"))
          if kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["_ScheduleIterAlg"] == 0 and \
             kernel["PrefetchGlobalRead"] == 2:
            pointerLWCode.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, -1, 0, \
              "wait for local read before cross-wave TDM swap sync"))
            pointerLWCode.add(self._syncThreads(
              kernel,
              "Waiting current LR finish for next GR(TDM), sync LDS%d"%self.states.ldsWriteTokenIdx,
              memoryToken=[self.states.ldsWriteTokenIdx]))
          # local write for next iter, used to have local writes here
          # Swap offsets A(MXSA)
          if kernel["enableTDMA"]:
            pointerLWCode.addComment1("tdm swap offsets a")
            pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tensorParametersA))
          else:
            pointerLWCode.addComment1("local write swap offsets a")
            pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            pointerLWCode.addComment1("local write swap offsets mxsa")
            if kernel["enableTDMA"]:
              pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tensorParametersA["MX"]))
            else:
              pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA["MX"]))
          # Swap offsets B(MXSB)
          if kernel["ProblemType"]["MXBlockB"]:
            if kernel["enableTDMA"] and kernel["enableTDMB"]:
              # On more waves MXSB's set swaps with its owner, unless that owner is a dead MXSA.
              swap = self.tdmSwapLdsOffset(kernel, tensorParametersB["MX"])
              if kernel["NumWaves"] == 1 or swap.items():
                pointerLWCode.addComment1("local write swap offsets mxsb")
                pointerLWCode.add(swap)
            elif not kernel["enableTDMB"]:
              pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB["MX"]))
          if kernel["enableTDMB"]:
            #TODO: TDM refactor
            if kernel["NumWaves"] == 1 or self.tdmSeparateABDescriptors(kernel):
              pointerLWCode.addComment1("tdm swap offsets b")
              pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tensorParametersB))
          else:
            pointerLWCode.addComment1("local write swap offsets b")
            pointerLWCode.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB))
            if kernel["UseCustomMainLoopSchedule"]:
              LWSwapAAllIters.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA))
              LWSwapBAllIters.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB))
          # Swap offsets Metadata
          if kernel["enableTDMMetadata"]:
              pointerLWCode.addComment1("tdm swap offsets metadata")
              pointerLWCode.add(self.tdmSwapLdsOffset(kernel, tPM))

        if isSwapLroIter: # ResetLroIter
          if kernel["ExpertSchedulingMode"] > 0:
            pointerLRCode.add(SWaitAlu(vm_vsrc=0, comment="wait for local read to vgpr complete"))
          # Swap, reset, or increment the LRO:
          if not kernel["ForceUnrollSubIter"] or (doReadA and (u<localWriteEndIter)):
            pointerLRCode.addComment1("local read swap offsets a")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, expand, tensorParametersA))
            if kernel["UseCustomMainLoopSchedule"]:
              LRSwapAAllIters.add(self.localReadSwapOffsets(kernel, expand, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"] and (not kernel["ForceUnrollSubIter"] or (doReadMXSA and (u<localWriteEndIter))):
            pointerLRCode.addComment1("local read swap offsets mxsa")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, expand, tensorParametersA["MX"]))
          if kernel["ProblemType"]["MXBlockB"] and (not kernel["ForceUnrollSubIter"] or (doReadMXSB and (u<localWriteEndIter))):
            pointerLRCode.addComment1("local read swap offsets mxsb")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, expand, tensorParametersB["MX"]))
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"] and\
             (not kernel["ForceUnrollSubIter"] or (doReadM and (u<localWriteEndIter))):
            pointerLRCode.addComment1("local read swap offsets metadata")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, expand, tPM))
          if not kernel["ForceUnrollSubIter"] or (doReadB and (u<localWriteEndIter)):
            pointerLRCode.addComment1("local read swap offsets b")
            pointerLRCode.add(self.localReadSwapOffsets(kernel, expand, tensorParametersB))
            if kernel["UseCustomMainLoopSchedule"]:
              LRSwapBAllIters.add(self.localReadSwapOffsets(kernel, expand, tensorParametersB))

      if isResetLroIter: # ResetLroIter
        pointerLRCode.addComment1("local read init pointers a")
        pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA))
        if kernel["ProblemType"]["MXBlockA"]:
          pointerLRCode.addComment1("local read init pointers mxsa")
          pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA["MX"]))
        if kernel["ProblemType"]["MXBlockB"]:
          pointerLRCode.addComment1("local read init pointers mxsb")
          pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB["MX"]))
        if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
          pointerLRCode.addComment1("local read init pointers metadata")
          pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tPM))
        pointerLRCode.addComment1("local read init pointers b")
        pointerLRCode.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB))
      if self.getConditionToSkipLocalReadWriteWait(kernel, u):
        # Flip the non-TDM hot-loop s_waitcnt to a mutable LogicalLeaf (see the
        # matching site in noLoadLoopBody); scheduler rewrites .dscnt afterwards.
        with logical_region("hotLoopWait"):
          waitCode = maybe_logical_leaf(self._wait(kernel, tensorParametersA, tensorParametersB, \
              -1, 0, 0, \
              "wait for prior local read local write"))

      luIdx = u % self.states.numVgprBuffer # local to use for MACs
      if kernel["EnableMatrixInstruction"]:
        mfmaIter = self.mfmaIter(kernel, tensorParametersA, tensorParametersB, u, kernel["InnerUnroll"], vregSetIdxMFMA, unrollLoopIdx=lc, unrollIdx = u)
        if kernel["UseCustomMainLoopSchedule"]:
          MfmaCodeAllIters.add(mfmaIter)
        else:
          macIterCode.add(mfmaIter)
      else:
        macIterCode.add(self.macIter(kernel, tensorParametersA, tensorParametersB, luIdx, kernel["InnerUnroll"], True))
      if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
        tP = tensorParametersA if kernel["ProblemType"]["BiasSrc"] == "A" else tensorParametersB
        macIterCode.add(self.exclasses.biasSumUnroll.loopSum(self, kernel, tP, u, kernel["InnerUnroll"]))

      ###### unroll loop efficiency implementation######################################
      # unroll loop efficiency implementation
      ## split A&B fetch&MAC code into multiple groups
      ## splitting strategy   based on TT size
      ## 6x4 -> split  MAC blob(s) into group of 8(s) and 16 FMA instructions.
      ##        LDS fetch(es) into group of A{1-2)B(0) , A(3),B(1) (not implemented yet)
      ## 4x6 -> split  MAC blob(s) into group of 8(s) and 16 FMA instructions.
      ##        LDS fetch(es) into group of B{1-2)A(0) , B(3),A(1)
      ## 4x4 -> split into group of 8 and 8  MAC(s)
      ## 6x6 -> split into group of 12 MAC(s)
      ## 8x4/4x8 -> split into group of 16 and 16  MAC(s)
      ## 8x8 -> split into group of 16 MAC(s)
      ## supports only PLR=0
      ###############################################################################

      # Is this test necessary because of the global variable this if was previously always true
      # after removing the global variable it is always false...
      # if self.states.numItersPLR:
      if kernel.get("UseLoopModel", False):
        _perLW = (self.codes.perIterLocalWrite[u][1]
                  if self.codes.perIterLocalWrite and u < len(self.codes.perIterLocalWrite)
                  else None)
        loopModelSteadyIter(self, kernel, tensorParametersA, tensorParametersB, module,
                            LoopModelScaffold, u, waitLWCode, syncCode, loopCopy=lc,
                            perIterLocalWrite=_perLW)
      elif not kernel["UseCustomMainLoopSchedule"]:
        subIterCode = self._makeSubIterSchedule(kernel, tensorParametersA, tensorParametersB, localReads, \
                      u, pointerLWCode, pointerLRCode, waitCode, macIterCode, waitLWCode, syncCode, pack[packIdx], packPre[packPreIdx], module, localReadsSecondHalf)
        module.add(subIterCode) # add scheduled "other", local reads, local writes

      self.states.SubTileIdx = (self.states.SubTileIdx + 1) % kernel["numSubTiles"]
      # reset pack/packPre code
      pack[packIdx] = Module()
      packPre[packPreIdx] = Module()

    self._recordScaffoldReads = False

    if kernel["UseCustomMainLoopSchedule"]:
      optSchedule, numCodePath = customMainLoopSchedule(self, kernel, tensorParametersA, tensorParametersB, globalReadIncACode, globalReadIncBCode, \
                                                   LRCodeAAllIters, PackCodeAAllIters, LRCodeBAllIters, PackCodeBAllIters, \
                                                   LRSwapAAllIters, LRSwapBAllIters, self.codes.globalReadA, self.codes.globalReadB, \
                                                   LWSwapAAllIters, LWSwapBAllIters, MfmaCodeAllIters, \
                                                   self.closeLoop(kernel, tensorParametersA, tensorParametersB, self.states.unrollIdx, False, nta=nta, ntb=ntb), nta=nta, ntb=ntb)
      module.add(optSchedule)
      module.add(self.simdSpecDispatch(kernel, numCodePath, nta=nta, ntb=ntb))

    # close unrolled loop
    endStr = ""
    if loopCopies == 2:
      finalStr = " (final)" if lc == 1 else ""
      endStr = " %u/%u%s"%(lc+1, loopCopies, finalStr)
    module.addComment2("Unrolled Loop - End%s"%(endStr))

    oddLabel = (lc == 0 and loopCopies == 2)
    if not skipClose and not kernel["UseCustomMainLoopSchedule"]:
      module.add(self.closeLoop(
          kernel, tensorParametersA, tensorParametersB,
          self.states.unrollIdx, finalLoop, oddLabel=oddLabel,
          nta=nta, ntb=ntb, loopCopy=lc))

    return module

  ##############################################################################
  # Creates a negative identity matrix for 4x4x4_16b MFMA
  # Each 4x4 block is set to this:
  # -1  0  0
  #  0 -1  0
  #  0  0 -1
  ##############################################################################
  def createNegIdentityMatrix(self, kernel):
    module = Module("NegIdentityMatrix")
    tmp = self.vgprPool.checkOut(1, tag="createNegIdentityMatrix_tmpVgpr")
    lane4 = self.vgprPool.checkOut(1, tag="createNegIdentityMatrix_lane4")
    mfmaHigh = vgpr(self.states.startVgprIdentityMatrix)
    mfmaLow = vgpr(self.states.startVgprIdentityMatrix+1)

    module.addComment0("Create a negative identity matrix used by TF32 MFMA emulation.")
    module.add(VAndB32(dst=vgpr(lane4),src0=3, src1=vgpr("Serial"), comment="lane % 4"))
    module.add(VMovB64(dst=vgpr(self.states.startVgprIdentityMatrix,2),src=0))
    module.add(VMovB32(dst=vgpr(tmp), src="0xbf80", comment=""))

    module.add(VCmpEQU32(dst=VCC(), src0=0, src1=vgpr(lane4), comment="Lane %4 == 0 ?"))
    module.add(SNop(1, comment=""))
    module.add(VCndMaskB32(dst=mfmaHigh, src0=mfmaHigh, src1=vgpr(tmp), src2= VCC(), comment=""))

    module.add(VCmpEQU32(dst=VCC(), src0=2, src1=vgpr(lane4), comment="Lane %4 == 2 ?"))
    module.add(SNop(1, comment=""))
    module.add(VCndMaskB32(dst=mfmaLow, src0=mfmaLow, src1=vgpr(tmp), src2= VCC(), comment=""))

    module.add(VMovB32(dst=vgpr(tmp), src="0xbf800000", comment=""))

    module.add(VCmpEQU32(dst=VCC(), src0=1, src1=vgpr(lane4), comment="Lane %4 == 1 ?"))
    module.add(SNop(1, comment=""))
    module.add(VCndMaskB32(dst=mfmaHigh, src0=mfmaHigh, src1=vgpr(tmp), src2= VCC(), comment=""))

    module.add(VCmpEQU32(dst=VCC(), src0=3, src1=vgpr(lane4), comment="Lane %4 == 3 ?"))
    module.add(SNop(1, comment=""))
    module.add(VCndMaskB32(dst=mfmaLow, src0=mfmaLow, src1=vgpr(tmp), src2= VCC(), comment=""))

    self.vgprPool.checkIn(tmp)
    self.vgprPool.checkIn(lane4)
    return module

  ##############################################################################
  # Create a Src vreg value for TF32 Inf check (v_cmp_class_f32)
  # 0x204 selects +Inf (bit 9) and -Inf (bit 2) for v_cmp_class_f32.
  ##############################################################################
  def createTF32ClassSrc(self, kernel):
    module = Module("TF32InfClassSrc")
    module.addComment0("Create a Src vreg value for TF32 Inf check")
    module.add(VMovB32(dst=vgpr(self.states.startVgprInfCheck), src="0x204", comment="inf check for cmp_class"))
    return module

  ##############################################################################
  # GSU bit-mask helper (introduced for AdaptiveGemmNTAB)
  ##############################################################################
  def gsuMaskHex(self, kernel):
    # GSU bit width depends on InternalArgsSupport.version/capabilities:
    #   v <  3: GSU is bits 0..13 (mask 0x3FFF)
    #   v >= 3: GSU narrowed to bits 0..11 (mask 0x0FFF) so bits 12/13
    #           can carry NTA / NTB for AdaptiveGemmNTAB.
    #   UseScaleAlphaVec scalar capability: GSU is further narrowed to bits 0..10
    #           (mask 0x07FF), reserving bit 11 for scalar/vector selection.
    isp = kernel.get("InternalSupportParams", {})
    version = isp.get("KernArgsVersion", 0) if isp else 0
    if scaleAlphaSupportsDeviceScalar(kernel["ProblemType"]["UseScaleAlphaVec"]):
      return hex(0x07FF)
    return hex(0x0FFF) if version >= 3 else hex(0x3FFF)

  ##############################################################################
  # Kernel Body - Subtiled version
  ##############################################################################
  def scalarPrefetchEnable(self, kernel):
    """gfx1250: s_prefetch_inst[_pc_rel] is a no-op unless MODE.SCALAR_PREFETCH_EN (hwreg 1, bit 24)
    is set, so set it whenever software instruction prefetch is enabled for this kernel."""
    module = Module("ScalarPrefetchEnable")
    if self.states.archCaps["HasScalarInstPrefetch"]:
      swpRelEn, swpAbsEn = resolveSwInstructionPrefetch(
          kernel.get("SwInstructionPrefetch", SW_INSTRUCTION_PREFETCH_AUTO),
          True,
          bool(isPersistent(kernel)),
          kernel["ProblemType"]["DataType"].isDouble())
      if swpRelEn or swpAbsEn:
        module.add(SSetRegIMM32B32(dst=HWRegContainer(reg="1", value=[24, 1]), src=1,
                                   comment="enable SCALAR_PREFETCH_EN for s_prefetch_inst"))
    return module

  def deferScalePrologue(self, kernel):
    """Whether the MXFP8 scale-tensor prologue moves behind the stage-0 A/B global reads.

    The scale set-up (group span, LDS write bases, SRDs, GR offsets) and the static grid's
    NextTile advance are not needed by the first A/B loads, so the preloop emits them in the
    shadow of those loads instead. Everything that reads or rewrites the moved state between
    the prologue and the preloop keeps the old order: the K offsets of StreamK, GSU and
    LocalSplitU (a subtile kernel never emits runtime stagger), the next-tile prefetch and
    resident-operand reuse, FusedA2A, and persistent kernels whose assignment is not the plain
    static grid. An ordinary kernel always has GSU on, and the GSU path of computeLoadSrd uses
    LoopCounterL as scratch, which the preloop has already set, so it keeps the old order too.
    """
    if not (isMxf8SubtilePath(kernel) and kernel["PrefetchGlobalRead"] >= 1):
      return False
    if (kernel["PrefetchAcrossPersistent"] or kernel["ReuseAcrossPersistent"]
        or persistentSpatialCluster(kernel) or kernel["GlobalSplitU"] != 0 or self.states.staggerUCode
        or isFusedA2A(kernel["ProblemType"]) or lsuEnabled(kernel) or kernel["DirectToVgprB"]):
      return False
    return isPersistentDataParallel(kernel) and hasStaticAssignment(kernel)

  def earlyWeightLoadsEnabled(self, kernel):
    """Whether the first A (weight) tile's loads issue before the kernarg wait.

    The loads need only kernel arguments the preload delivers: the sizes, the A address, the
    workgroup mapping. The wait then sinks to where the first other argument is read, so the
    argument load latency overlaps the weight loads. The set-up is the one deferScalePrologue
    already requires, plus a pre-shuffled A, DirectToLds or DirectToVgpr, whose address code,
    offsets and loads read nothing else, and a prologue that reads no argument before the A
    address code. Anything the checks below cannot place is left on the unchanged path.
    """
    pt = kernel["ProblemType"]
    if not self.deferScalePrologue(kernel) or kernel["NoTailLoop"]:
      return False
    # The flag lives in the StaggerU register, which is dead once the stagger code is off.
    if self.states.staggerUCode:
      return False
    # The early loads are the preloop's stage-0 A loads, which only a prefetching kernel issues.
    if kernel["PrefetchGlobalRead"] < 1:
      return False
    dtvA = kernel["DirectToVgprA"]
    if kernel["DirectToVgprB"] or not (dtvA or kernel["DirectToLdsA"]):
      return False
    if kernel["enableTDMA"] or kernel["enableTDMB"] or kernel["ExpertSchedulingMode"] != 0:
      return False
    if pt["GroupedGemm"] or not pt["SupportUserArgs"] or not pt["StridedBatched"] \
        or scaleAlphaSupportsDeviceScalar(pt["UseScaleAlphaVec"]):
      return False
    # Packed dimensions read their magic numbers in the prologue.
    if kernel["PackedC0IdxChars"][:-1] or kernel["PackedC1IdxChars"][:-1]:
      return False
    if self.states.preloadScaleA or self.states.preloadScaleB or self.states.probeKernArgOffset >= 0 \
        or clusterEnabled(kernel["ClusterDim"]):
      return False
    if dtvA and not self.earlyDirectToVgprAEligible(kernel):
      return False
    if not dtvA and not supportsGRTileAssignmentSplit(self.states.a.tileInfo, self.states.b.tileInfo):
      return False
    # The plain wait of defineAndResources is the one that sinks.
    preloadedArgs = max(0, self.states.numSgprPreload - self.states.userArgsInfo.commonArgsNum)
    if preloadedArgs > self.sgprs["Alpha"] - self.sgprs["SizesFree"]:
      return False
    return self.isKernArgPreloaded("SizesFree", 3) and self.isKernArgPreloaded("SizesSum") \
        and self.isKernArgPreloaded("AddressA", 2)

  def earlyDirectToVgprAEligible(self, kernel):
    """Whether a direct-to-VGPR A can issue its first loads early, decided from the kernel's parameters alone.

    The scheduler moves B's GR offset code to the top of the preloop, out of reach of the VGPRs the
    early loads write, so that code must be B's alone and must not feed state checked before the
    preloop exists: the "modtile" ownership of either operand registers its global read at that
    check. LocalSplitU moves the A SRD after the address code, and a direct-to-VGPR scale reads
    its own registers early. Those kernels keep the unchanged prologue.
    """
    if lsuEnabled(kernel) or kernel["DirectToVgprMXSA"] or kernel["DirectToVgprMXSB"]:
      return False
    if modTileDim(self, 0) is not None or modTileDim(self, 1) is not None:
      return False
    return supportsDeferredBGRTileAssignment(self.states.a.tileInfo, self.states.b.tileInfo)

  def kernArgInflightSgprs(self):
    """The SGPRs the kernarg loads still write until the wait: every argument the preload does not deliver."""
    preloadedArgs = max(0, self.states.numSgprPreload - self.states.userArgsInfo.commonArgsNum)
    first = self.sgprs["SizesFree"] + preloadedArgs
    return range(first, self.sgprs["SizesFree"] + self.argLoader.getOffset() // self.states.bpr)

  def checkClearOfInflightKernArgs(self, module):
    """Raise when module writes an SGPR the kernarg loads still target, which the wait would race."""
    window = self.kernArgInflightSgprs()
    for inst in module.flatitems():
      dst = getattr(inst, "dst", None)
      if dst is None or dst.regType != "s" or dst.regName is not None:
        continue
      if any(reg in window for reg in range(dst.regIdx, dst.regIdx + dst.regNum)):
        raise RuntimeError("early weight loads: %s writes in-flight kernarg SGPR s%u" % (inst.name, dst.regIdx))

  def earlyWeightGate(self, kernel):
    """Set the persistent flag that is 0 while the first tile may issue its weight loads early.

    A named ArgType other than 0, a batch other than 1 and K < DepthU all need arguments that
    have not arrived, or have no loads to issue, so they take the generic path. So does a null
    A address: hipBLASLt accepts one when alpha is 0, and the generic path waits and
    short-circuits alpha 0 before any load, so it never reads A. The flag
    lives in the register of sgprStaggerU, which is dead without stagger code (see
    earlyWeightLoadsEnabled), under its own name. Only the first
    tile of a persistent loop issues early: the next tile's prologue would otherwise have to
    keep clear of the previous tile's epilogue, and the loop has already hidden the argument
    latency by then.
    """
    module = Module("earlyWeightGate")
    module.addComment1("weight loads before the kernarg wait: the flag is 0 for a plain, single batch, K >= DepthU launch with A set")
    module.add(RegSet("s", "sgprEarlyWeightPending", "sgprStaggerU"))
    flag = sgpr("EarlyWeightPending")
    with self.allocTmpSgpr(1, tag="earlyWeightGate_tmpSgpr") as tmp:
      module.add(SAndB32(dst=flag, src0=sgpr("ArgType"), src1=hex(0xFF), comment="named ArgType domain, 0 for a plain gemm"))
      module.add(SSubU32(dst=sgpr(tmp.idx), src0=sgpr("SizesFree+2"), src1=1, comment="batch - 1"))
      module.add(SOrB32(dst=flag, src0=flag, src1=sgpr(tmp.idx), comment="0 iff ArgType 0 and one batch"))
    module.add(SCmpGeU32(src0=sgpr("SizesSum"), src1=kernel["DepthU"], comment="K >= DepthU?"))
    module.add(SCSelectB32(dst=flag, src0=flag, src1=1, comment="K < DepthU: no early loads"))
    module.add(SCmpEQU64(src0=sgpr("AddressA", 2), src1=0, comment="null A (alpha 0): no early loads"))
    module.add(SCSelectB32(dst=flag, src0=1, src1=flag, comment="null A: generic path waits and short-circuits alpha 0"))
    return module

  def earlyWeightBlock(self, kernel, tensorParametersA):
    """The first tile's A address code and offsets, with the A loads ahead of the kernarg wait.

    Returns that block and the GR offset code of B, which follows the wait. A direct-to-VGPR
    A has no GR offsets of its own: its block builds the lane offsets of the loads, and B's code
    is None because the scheduler builds it at the top of the preloop (see earlyDirectToVgprAEligible).

    The flag selects between the early arm and the generic arm. The early arm's address code
    skips the ArgType 3 and batch terms the gate has ruled out, and keeps the A stride in a
    scratch SGPR because sgprStrideA0I lives in the window the kernarg loads still write.
    The generic arm waits for the arguments itself, which later tiles find already done.
    """
    module = Module("earlyWeightBlock")
    genericLabel = Label(self.labels.getNameInc("EarlyWeightGeneric"), "")
    mergeLabel = Label(self.labels.getNameInc("EarlyWeightMerge"), "")
    flag = sgpr("EarlyWeightPending")
    module.add(SCmpEQU32(src0=flag, src1=0, comment="early weight loads pending?"))
    module.add(SCBranchSCC0(labelName=genericLabel.getLabelName(), comment="not pending: generic path"))

    # Checked out before the offsets are built, so their scratch SGPRs keep clear of it.
    strideSgpr = self.sgprPool.checkOut(1, tag="earlyWeightBlock_strideA", preventOverflow=False)
    atileInfo = self.states.a.tileInfo
    if atileInfo.isDirectToVgpr:
      offsetsA, offsetsB = initDtvOffsets(self, kernel, atileInfo, atileInfo.dtvOffsets), None
    else:
      offsetsA, offsetsB = graTileAssignmentSplit(self, kernel)
    module.add(RegSet("s", "sgprStrideA0I", strideSgpr))
    addressesA = self.graAddresses(kernel, tensorParametersA, singleBatch=True)
    self.checkClearOfInflightKernArgs(addressesA)
    self.checkClearOfInflightKernArgs(offsetsA)
    assert strideSgpr not in self.kernArgInflightSgprs(), "the scratch stride is in the kernarg window"
    module.add(addressesA)
    module.add(deepcopy(offsetsA))
    self.sgprPool.checkIn(strideSgpr)
    # The scheduler puts the stage-0 A global reads here.
    self.states.earlyWeightLoadsModule = Module("earlyWeightLoads")
    module.add(self.states.earlyWeightLoadsModule)
    module.add(RegSet("s", "sgprStrideA0I", "sgprStridesA", 0))
    module.add(deepcopy(self.kernArgWaitModule))
    module.add(self.alphaShortCircuit(kernel, self.labels.getNameInc("AlphaNonZero")))
    module.add(SBranch(labelName=mergeLabel.getLabelName(), comment="skip the generic A path"))

    module.add(genericLabel)
    module.add(deepcopy(self.kernArgWaitModule))
    module.add(self.alphaShortCircuit(kernel, self.labels.getNameInc("AlphaNonZero")))
    module.add(self.graAddresses(kernel, tensorParametersA))
    module.add(offsetsA)
    module.add(mergeLabel)
    return module, offsetsB

  def scaleGroupSpan(self, kernel):
    module = Module("scaleGroupSpan")
    # The scale GR steps one group per 32 rows of the free dim, so Strides<tc>
    # must hold that group's byte span, roundUp(ceil(K/mxBlock), 8) * rows, where
    # rows is the scale rows the host stores per group (32, or 1 for the 2D A
    # scale).  Both numbers are properties of the swizzled layout:
    # preSwizzleScalesGFX950 pads the K blocks to a multiple of 8 and groups
    # 32 rows of the free dim.  The span is therefore derived from K on every
    # layout rather than read back out of Strides<tc>+0, which only equals
    # paddedKBlocks when the free dim is the slow one and the host did pad -- an
    # assumption this code cannot check and which NoSwizzle breaks.  Costs five
    # SALU for the first scale and one for the second when both share the K blocks.
    K_BLOCK_PAD        = 8    # K blocks the host pads up to
    first = None    # (tc, mxBlock, scaleRows) of the span already in a register
    for tc in ("MXSA", "MXSB"):
      mxBlock = kernel["ProblemType"]["MXBlock%s" % tc[-1]]
      if not mxBlock:
        # No scales on this operand, so Strides<tc> is not a scale stride --
        # and may not be allocated at all.
        continue
      scaleRows = mxHostScaleRowsPerGroup(kernel, tc)
      # The ceil-divides below are shifts, so both have to be powers of two.
      assert mxBlock & (mxBlock - 1) == 0, \
             "MXBlock%s must be a power of two, got %u" % (tc[-1], mxBlock)
      # Spans of equal K blocks differ only by the rows factor, so the second is a shift of the first.
      if first and first[1] == mxBlock and isPow2(scaleRows) and isPow2(first[2]) and scaleRows >= first[2]:
        module.addComment("%s group span = %s group span * %u" % (tc, first[0], scaleRows // first[2]))
        shift = log2(scaleRows // first[2])
        if shift:
          module.add(SLShiftLeftB32(sgpr("Strides%s"%tc), shift, sgpr("Strides%s"%first[0]), comment="rows %u vs %u"%(scaleRows, first[2])))
        else:
          module.add(SMovB32(dst=sgpr("Strides%s"%tc), src=sgpr("Strides%s"%first[0]), comment="same group span"))
        continue
      first = first or (tc, mxBlock, scaleRows)
      module.addComment("%s group span = roundUp(ceil(K/%u), %u) * %u"
                        % (tc, mxBlock, K_BLOCK_PAD, scaleRows))
      module.add(SAddU32(dst=sgpr("Strides%s"%tc), src0=sgpr("SizesSum"), src1=(mxBlock - 1),
                         comment="K + %u - 1"%mxBlock))
      module.add(SLShiftRightB32(sgpr("Strides%s"%tc), mxBlock.bit_length() - 1, sgpr("Strides%s"%tc),
                                 comment="ceil(K/%u) = K blocks"%mxBlock))
      module.add(SAddU32(dst=sgpr("Strides%s"%tc), src0=sgpr("Strides%s"%tc), src1=(K_BLOCK_PAD - 1),
                         comment="+ %u - 1"%K_BLOCK_PAD))
      module.add(SLShiftRightB32(sgpr("Strides%s"%tc), K_BLOCK_PAD.bit_length() - 1, sgpr("Strides%s"%tc),
                                 comment="roundUp(K blocks, %u) / %u"%(K_BLOCK_PAD, K_BLOCK_PAD)))
      module.add(SLShiftLeftB32(sgpr("Strides%s"%tc),
                                (K_BLOCK_PAD * scaleRows).bit_length() - 1,
                                sgpr("Strides%s"%tc),
                                comment="* %u blocks * %u bytes"%(K_BLOCK_PAD, scaleRows)))
    return module

  def deferredScalePrologue(self, kernel, tensorParametersA, tensorParametersB):
    """The set-up deferScalePrologue moves, in the order the prologue would have emitted it.

    Built by the preloop so its temporaries are taken from the pools as they stand there,
    where the direct-to-VGPR offsets and the tile registers in flight are already allocated.
    """
    module = Module("DeferredScalePrologue")
    module.addComment1("scale prologue, issued in the shadow of the stage-0 A/B loads")
    partition = Component.TileProcessingStrategy.find(self).staticPartition()
    module.add(Component.WorkAssignment.find(self).advanceCursor(partition))
    module.add(self.scaleGroupSpan(kernel))
    module.add(globalReadScaleSwizzledDTLInitCommonSgpr(self, kernel))
    module.addComment1("global read addresses: addresses mxsa")
    module.add(self.graAddresses(kernel, tensorParametersA["MX"]))
    module.addComment1("global read addresses: addresses mxsb")
    module.add(self.graAddresses(kernel, tensorParametersB["MX"]))
    module.add(graTileAssignmentScaleSwizzled(self, kernel))
    return module

  def kernelBodySubtile(self, kernel, tensorParametersA, tensorParametersB):
    # Store tensor params so emitter can access them for TDM descriptor reprogramming
    self.tPA = tensorParametersA
    self.tPB = tensorParametersB
    # First VGPR of the D-tile accumulator allocation.  On gfx1250 (MIArchVgpr),
    # WMMA writes directly to regular VGPRs, so the post-loop store path aliases
    # ValuC to these VGPRs instead of allocating a separate range.
    self._subtileDtileBaseVgpr = None
    #expand = kernel["ExpandPointerSwap"]
    self.dontAppendCode = False
    self._epilogueHoist = None
    self._mx2dSplatGen = {}
    self._mx2dSplatEmitted = {}
    self._mx2dSplatGenSeen = {}

    tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]

    ####################################
    # Begin String
    moduleKernelBody = KernelBody("kernelBody")

    ####################################
    # Function Signature
    ####################################
    fs = self.functionSignature()
    moduleKernelBody.addSignature(fs)

    module = Module("body")
    module.add(Label("ASM_Start", "Main body of the asm kernel"))
    module.add(self.scalarPrefetchEnable(kernel))
    self.states.earlyWeightLoads = self.earlyWeightLoadsEnabled(kernel)
    self.states.earlyWeightLoadsModule = None
    module.add(self.defineAndResources(kernel, tensorParametersA, tensorParametersB, tPM))

    # Initialize stream-k loop
    module.add(Component.PersistentLoop.find(self).initialize(self, kernel))
    if self.isPrefetchAcrossPersistentEnabled(kernel):
      module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=0, comment="PrefetchAcrossPersistent: not primed at kernel entry"))
    if self.states.earlyWeightLoads:
      module.add(self.earlyWeightGate(kernel))

    self.states.deferScalePrologue = self.deferScalePrologue(kernel)
    self._buildDeferredScalePrologue = None
    self._buildDeferredGrOffsetsB = None
    # Swizzled layouts only; Solution.py rejects NoSwizzle under UseSubtileImpl.
    # TODO: Move this calculation to host-side?
    if (kernel["ProblemType"]["MXBlockA"] or kernel["ProblemType"]["MXBlockB"]) and kernel["UseSubtileImpl"] \
        and not self.states.deferScalePrologue:
      module.add(self.scaleGroupSpan(kernel))

    # Open persistent loop
    loopComponent = Component.PersistentLoop.find(self)

    # Snapshot the tensor base so each persistent iteration can re-base
    # Address{A,B} (advanced in place per iteration). PAP-off: PAP prefetches
    # next-tile addresses ahead, which a top-of-loop re-base would clobber.
    subtileTdmRebase = (kernel["enableTDMA"] and kernel["enableTDMB"]
                        and kernel["UseSubtileImpl"]
                        and not kernel["PrefetchAcrossPersistent"])
    if subtileTdmRebase:
      module.add(SMovB64(dst=sgpr("AddressABase", 2), src=sgpr("AddressA", 2),
                         comment="snapshot tensor base A"))
      module.add(SMovB64(dst=sgpr("AddressBBase", 2), src=sgpr("AddressB", 2),
                         comment="snapshot tensor base B"))

    if isTensorLoadNoopAtomic(kernel):
      module.add(tensorLoadNoopAtomic(self, kernel, "before the wave's first tensor load"))
    module.add(loopComponent.openPersistentLoop(self, kernel))

    atileInfo = self.states.a.tileInfo
    btileInfo = self.states.b.tileInfo
    # TODO: Need corresponding ctileInfo for GSU/StreamK
    dtileInfo = self.states.d.tileInfo
    mxsatileInfo = self.states.mxsa.tileInfo if kernel["ProblemType"].get("MXBlockA", 0) else None
    mxsbtileInfo = self.states.mxsb.tileInfo if kernel["ProblemType"].get("MXBlockB", 0) else None

    module.addComment0("Number of subtiles for A: %u"%(len(atileInfo.localSubtiles)))
    module.addComment0("Number of subtiles for B: %u"%(len(btileInfo.localSubtiles)))

    module.add(self.setupNewTile(kernel, tensorParametersA, tensorParametersB, isOptNLL=False))

    # Subtile defers TDM descriptor SGPR allocation until after setupNewTile
    # (which includes StreamK preLoop + graWorkGroup) so freed SK-constant
    # slots can serve as temps during those phases.
    if kernel.get("UseSubtileImpl"):
      module.addModuleAsFlatItems(self.defineTdmSgprs(kernel))
    module.add(self.removeGROffsetsVariableSgprsFromPool(kernel))
    #self.removeSgprVarFromPool("SrdD")
    #self.removeSgprVarFromPool("SrdC")

    ##
    # TODOBS: need to add init c code, and also init sum unroll code.
    #

    if not (kernel["enableTDMA"] and kernel["enableTDMB"]):
      module.add(globalReadDTLInitCommonSgpr(self, kernel))

    if mxsatileInfo != None and mxsbtileInfo != None and not self.states.deferScalePrologue:
      if not (kernel["enableTDMA"] and kernel["enableTDMB"]):
        module.add(globalReadScaleSwizzledDTLInitCommonSgpr(self, kernel))

    # TODOBS: globalWriteWorkGroupInit can be emitted here or later on, check..
    if self.states.doShadowInit:
      #module.add(self.openShadowInit())
      # SrdD/SrdC are used starting now, remove from sgpr pool
      self.removeSgprVarFromPool("SrdD")
      self.removeSgprVarFromPool("SrdC")
      self.removeSgprVarFromPool("SrdWS")
      module.add(self.globalWriteWorkGroupInit(kernel))
      #if self.states.doShadowInit == 2:
      #  module.add(self.initC(kernel)) # initC while waiting for global reads
      #  if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
      #    module.add(self.initSumUnroll(kernel))
      #module.add(self.closeShadowInit(kernel))


    hasTDM = kernel["enableTDMA"] and kernel["enableTDMB"]
    earlyWeights = self.states.earlyWeightLoads
    earlyDtvA = earlyWeights and atileInfo.isDirectToVgpr
    gprOffsetsB = None

    def printTileInfo():
      for tileInfo in [atileInfo, btileInfo, mxsatileInfo, mxsbtileInfo, dtileInfo]:
        if tileInfo != None:
          module.addComment0(str(tileInfo))

    def allocOffsetRegisters():
      for tileInfo in [atileInfo, btileInfo, mxsatileInfo, mxsbtileInfo]:
        if tileInfo is None:
          continue
        tileInfo.allocOffsetRegisters(self, kernel)
        module.addComment("Allocating v%s for %s GR"%(str(tileInfo.sharedVgprGROffset), tileInfo.tc))
        module.addComment("Allocating v%s for %s LR"%(str(tileInfo.sharedVgprLROffset), tileInfo.tc))
        module.addComment("Allocating v%s for %s LR Swap"%(str(tileInfo.sharedVgprLROffsetSwap), tileInfo.tc))

    module.addComment1("global read addresses: addresses a")
    if earlyWeights:
      # The A offsets land in the shared GR offset registers, so those are allocated first.
      printTileInfo()
      allocOffsetRegisters()
      earlyBlock, gprOffsetsB = self.earlyWeightBlock(kernel, tensorParametersA)
      module.add(earlyBlock)
    if not hasTDM:
      if not earlyWeights:
        module.add(self.graAddresses(kernel, tensorParametersA))
      if kernel["ProblemType"]["MXBlockA"] and not self.states.deferScalePrologue:
        module.addComment1("global read addresses: addresses mxsa")
        module.add(self.graAddresses(kernel, tensorParametersA["MX"]))
      module.addComment1("global read addresses: addresses b")
      module.add(self.graAddresses(kernel, tensorParametersB))
      if kernel["ProblemType"]["MXBlockB"] and not self.states.deferScalePrologue:
        module.addComment1("global read addresses: addresses mxsb")
        module.add(self.graAddresses(kernel, tensorParametersB["MX"]))
    module.add(self.a2aSetupSegments(kernel, tensorParametersA, tensorParametersB))


    # List of tiles that need to be read form
    readtileInfoList = [atileInfo, btileInfo, mxsatileInfo, mxsbtileInfo]

    if not earlyWeights:
      printTileInfo()
      # Allocate registers for GR/LR
      allocOffsetRegisters()
    if kernel["ProblemType"]["FusedA2A"] == "A2AGemm":
      self.states.a2aRowB = self.vgprPool.checkOut(1, tag="a2aRowB")
      self.states.a2aRowAdjB = []
      module.addComment("Allocating v[%u] for B's GR row" % self.states.a2aRowB)

    # Re-base Address{A,B} before this iteration's in-place offset adds (tile
    # offset + StreamK K-offset + main-loop advance).
    if subtileTdmRebase:
      module.add(SMovB64(dst=sgpr("AddressA", 2), src=sgpr("AddressABase", 2),
                         comment="re-base A to tensor base"))
      module.add(SMovB64(dst=sgpr("AddressB", 2), src=sgpr("AddressBBase", 2),
                         comment="re-base B to tensor base"))
    if hasTDM:
      module.add(tdmGlobalOffsetSubtile(self, kernel, tensorParametersA))
      module.add(initTDMDescriptorSubtile(self, kernel, tensorParametersA))
      module.add(tdmGlobalOffsetSubtile(self, kernel, tensorParametersB))
      module.add(initTDMDescriptorSubtile(self, kernel, tensorParametersB))
    if not hasTDM:
      if earlyDtvA:
        # B's offsets are built behind the early A loads, whose destination registers they must not touch.
        self._buildDeferredGrOffsetsB = lambda: graTileAssignment(self, kernel)
      else:
        module.add(gprOffsetsB if earlyWeights else graTileAssignment(self, kernel))
      module.add(emitLsuGroupKOffset(self, kernel))
    if atileInfo.isDirectToVgpr and not earlyWeights:
      module.add(initDtvOffsets(self, kernel, atileInfo, atileInfo.dtvOffsets))

    # Pre-loop scheduling (Change A): the A/B and scale LDS read-address setup
    # (lraTileAssignment -> v9/v14, the DTL swap-vgpr init that READS v9/v14, and
    # lraTileAssignmentScaleSwizzled -> v19/v22 + scale swaps) is pure loop-invariant
    # VALU whose only consumers are the post-barrier ds_reads and the main-loop LR
    # swaps. For any subtile kernel that prefetches (PGR>=1, no TDM) we DEFER these
    # three modules into the preloop so ~750 cycles of address math overlaps the
    # in-flight prefetch buffer_loads instead of sitting on the pre-main-loop critical
    # path. MXF4 builds them here, in the same order, so vgpr/sgpr-pool bookkeeping is
    # byte-identical -- only the emission position of the returned modules moves.
    # MXFP8 instead stores a builder that the preloop calls once the tile registers
    # and the epilogue hoist are allocated: scratch taken here would be reused by the
    # DTV tile registers whose loads are in flight at the new position.
    # localReadDTLInitCommonSwapVgpr consumes v9/v14 so it must travel WITH
    # lraTileAssignment; graTileAssignmentScaleSwizzled computes GR offsets (feeds the
    # prefetch) and stays inline. On the MXF4 fast path (K>=DepthU) lraDeferred lands
    # between initC and wait_gr as overlapping filler. On the NoTailLoop path (no
    # split) it lands before wait_gr. The slow path (K<DepthU) gets its own copy: the
    # tail loop reads LDS through these address registers. TDM / PGR==0 kernels emit
    # inline as before.
    _prefetches = kernel["PrefetchGlobalRead"] >= 1 and not hasTDM
    _deferLra = isMxf4SubtilePath(kernel) and _prefetches
    _deferLraLate = isMxf8SubtilePath(kernel) and _prefetches
    self._deferredPreloopLraModules = None
    self._buildDeferredPreloopLra = None
    if _deferLraLate:
      self._buildDeferredPreloopLra = lambda: [lraTileAssignment(self, kernel),
                                               localReadDTLInitCommonSwapVgpr(self, kernel),
                                               lraTileAssignmentScaleSwizzled(self, kernel)]
    else:
      _lraModule     = lraTileAssignment(self, kernel)
      _lraSwapModule = localReadDTLInitCommonSwapVgpr(self, kernel)
      if not _deferLra:
        module.add(_lraModule)
        module.add(_lraSwapModule)

    if self.states.deferScalePrologue:
      self._buildDeferredScalePrologue = lambda: self.deferredScalePrologue(kernel, tensorParametersA, tensorParametersB)
    elif not hasTDM:
      module.add(graTileAssignmentScaleSwizzled(self, kernel))
    if not _deferLraLate:
      _lraScaleModule = lraTileAssignmentScaleSwizzled(self, kernel)
      if _deferLra:
        self._deferredPreloopLraModules = [_lraModule, _lraSwapModule, _lraScaleModule]
      else:
        module.add(_lraScaleModule)

    module.add(self.calculateLoopNumIter(kernel, tensorParametersA, tensorParametersB, self.states.unrollIdx))

    # Apply StreamK K-offset to TDM global addresses.
    # calculateLoopNumIter sets StreamKLocalStart; offset Address{A,B} so
    # TDM reads from the correct K-slice when StreamK splits K across WGs.
    if hasTDM and isPersistent(kernel):
      module.add(tdmApplyTileKOffsetSubtile(self, kernel, tensorParametersA))
      module.add(tdmApplyTileKOffsetSubtile(self, kernel, tensorParametersB))

    dtileInfo.allocVgprTileRegisters_legacy(self, kernel)

    if dtileInfo.vgprTiles:
      self._subtileDtileBaseVgpr = dtileInfo.vgprTiles[0].regList.indices[0]

    for vtiles in dtileInfo.vgprTiles:
      regStr = "Vgpr" if vtiles.regList.pool == self.vgprPool else "Agpr"
      module.addComment("%ss used for %s mma tile %u: %s"%(regStr, dtileInfo.tc, dtileInfo.vgprTiles.index(vtiles), str(vtiles)))

    if self.do["executeToPrefetchEnd"]:
      module.add(self.functionEnd(kernel, addLabel=False))

    # PostLoopStoreInNll: compute the loop-invariant tail guard SGPR before the
    # main loop. calculateLoopNumIter(-1) only materializes the tail counter AFTER
    # emitMainAndExitLoops, but the fused-store front guard (emitted at the top of
    # the NLL, inside mainLoop) needs "does a tail run?" available up front. DepthU
    # is a power of two for every eligible (fp4 + UseSubtileImpl) config, so
    # (SizesSum % DepthU) reduces to a single AND: the result is 0 iff the NLL is
    # terminal (no tail). Beta is tested directly from the persistent sgprBeta at
    # the guard site (it stays live through the main loop), so no snapshot is made
    # here. The write-index VGPRs stay drain-anchored and are materialized in the
    # NLL builder (see emitMainAndExitLoops); the existing post-loop
    # notLocalSplitUGlobalWriteIndices call is kept intact for the fallback arm.
    # PostLoopStoreInNll SGPR-defer: no persistent pre-loop flags. The former
    # PostLoopHasTail (no-tail bit) is recomputed transiently inside the shared
    # emitFusedStoreGuard, and the former PostLoopStored (did-fuse dedup bit) is
    # eliminated -- the post-loop dedup re-evaluates the same guard instead of
    # carrying a bit across endSummation (see post-loop code below). Both flags being
    # persistent added +2 to the store-path SGPR peak (MT256x256 fp4 hit 104 > 102).

      # Step 4b (SGPR-defer): SrdD's value is NO LONGER hoisted before the main loop.
      # Hoisting required SrdD to be main-loop-resident (4 SGPRs across the loop),
      # overflowing MT256x256 fp4. Instead SrdD is computed lazily on each path that
      # needs it: the PLAIN / SkipToEnd post-loop store computes it after endSummation's
      # reclaim (globalWriteWorkGroupInit channels=None, baseline behavior), and the
      # FUSED NLL store defines a transient SrdD from the drain-era pool
      # (buildSubtileFusedStore). postLoopSrdDHoisted stays False so the post-loop init
      # emits the full C+D SRD compute.

    # PostLoopStoreInNll: precompute the structural fused-store predicate into the
    # persistent PostLoopFusedStore SGPR BEFORE the main loop. Alpha==1.0 and a null
    # ScaleAlphaVec pointer are part of that predicate; the fused epilogue stores
    # ValuC without a scalar or vector multiply.
    #
    # PLSIN guard-hoist (subtile fused-store path ONLY): when this kernel prefetches
    # global reads (PGR>=1), DEFER the fold into the preloop global-read shadow
    # (LogicalScheduler.emitMainAndExitLoops injects it right after the MT0 buffer_load
    # issue, before the wait_gr drain) so its loop-invariant SALU/VALU executes while
    # the prefetch loads are in flight instead of sitting on the pre-main-loop critical
    # path. PGR==0 (no shadow) and non-fused-store-eligible kernels emit here unchanged
    # -- computePostLoopFusedStore returns an empty module for the latter, so the
    # non-subtile / non-eligible code path is byte-identical.
    _plsinDeferFold = (self._plsinFusedFlagEligible(kernel)
                       and kernel["PrefetchGlobalRead"] >= 1)
    if not _plsinDeferFold:
      module.add(self.computePostLoopFusedStore(kernel))

    module.add(mainLoop(self, kernel))

    # Deallocate offset registers
    for tileInfo in [atileInfo, btileInfo, mxsatileInfo, mxsbtileInfo]:
      if tileInfo is None:
        continue
      tileInfo.deallocOffsetRegisters(self, kernel)
    if self.states.a2aRowB is not None:
      self.vgprPool.checkIn(self.states.a2aRowB)
      self.states.a2aRowB = None

    # For subtile kernels, free SGPRs that were only needed during the main loop
    self.states.storeAlign8 = False
    if kernel["UseSubtileImpl"]:
      # Remove SrdWS from the free pool before defineSgprIdx calls below,
      # otherwise checkOutAligned can grab registers overlapping SrdWS.
      if not self.states.doShadowInit and isStreamK(kernel) and kernel["StreamKAtomic"] == 0:
        self.removeSgprVarFromPool("SrdWS")

      result = self.undefineSubtileMainLoopSgprs(kernel)
      if result is not None:
        module.add(result)
      # Immediately allocate permanent SGPRs for subtile M/N guards.
      # Must be done here (before endSummation) so they get indices from
      # the freshly-freed swap/LocalWriteBaseAddr range.
      self.states.subtileM32ValidBlocksSgpr = self.defineSgprIdx("SubtileMGuard", 1)
      self.states.subtileN16ValidBlocksSgpr = self.defineSgprIdx("SubtileNGuard", 1)
      module.add(RegSet("s", "sgprSubtileMGuard", self.states.subtileM32ValidBlocksSgpr))
      module.add(RegSet("s", "sgprSubtileNGuard", self.states.subtileN16ValidBlocksSgpr))
      self.states.nonPostLoopSgpr.append("SubtileMGuard")
      self.states.nonPostLoopSgpr.append("SubtileNGuard")
      self.states.storeAlign8 = True

    module.add(self.a2aExitTally(kernel))

    # Start of post-loop code
    if 1:
      module.addComment0(" =============================================================== ")
      module.addComment0(" =================== Start of post-loop code =================== ")
      module.addComment0(" =============================================================== ")

      # ValuC aliases D-tile VGPRs on MIArchVgpr (see _subtileDtileBaseVgpr)
      # Held separately from states.c.startVgprValu because the LocalSplitU
      # reduction repoints that field at its own staging block; the register
      # checked out here is still ours to return.
      postLoopValuCVgpr = None
      if kernel["UseSubtileImpl"] and kernel["MIArchVgpr"] and self._subtileDtileBaseVgpr is not None:
        self.states.c.startVgprValu = self._subtileDtileBaseVgpr
      else:
        postLoopValuCVgpr = self.vgprPool.checkOutAligned(1, 4, tag="postLoop_startVgprValu")
        self.states.c.startVgprValu = postLoopValuCVgpr

      module.addComment0("ValuC range: [%u-%u), %s"%(self.states.c.startVgprValu, self.states.c.startVgprValu+self.states.c.numVgprValu, \
                             "serializedStore enabled" if self.states.serializedStore else ""))
      module.add(RegSet("v", "vgprValuC", self.states.c.startVgprValu))
      self.states.serializedStore = True


      # SrdWS must be removed from the free pool before endSummation so that
      # defineSgpr() calls within endSummation don't see it as Available while
      # defineMultiSgprIndex (checkOutMulti) may have grabbed those registers.
      if not self.states.doShadowInit:
        self.removeSgprVarFromPool("SrdWS")
      module.add(self.endSummation(kernel, tensorParametersA, tensorParametersB))
      if isPersistent(kernel):
        module.add(Component.TileProcessingStrategy.find(self).skipPhantomTileStore(self, kernel))

      # Opt-in lean D store: a runtime guard falls through to it, or branches over it to the generic
      # epilogue below, which is emitted as if the direct arm did not exist.
      directStoreEnd = None
      if self.directStoreEpilogueActive(kernel):
        directStoreEnd = Label("DirectStoreEnd", "")
        module.add(self.directStoreEpilogue(kernel, tensorParametersA, tensorParametersB, directStoreEnd))

      ####################################
      # NOT LocalSplitU
      ####################################



      # 4d-3a dedup (flag-free): re-evaluate the SAME fused-store guard. A WG whose
      # FUSED NLL already stored D re-passes the guard here and branches over the
      # whole post-loop store; any WG that took the PLAIN arm / K<DepthU SkipToEnd
      # fast-exit fails the guard (has-tail, or non-full-tile, or beta!=0) and falls
      # through to store normally. This replaces the persistent PostLoopStored flag
      # (all guard inputs are loop-invariant and still live post-endSummation). When
      # the feature is off, no guard/branch is emitted (byte-identical).
      #
      # Tail-reduction: the guard is emitted BEFORE the post-loop store-init (SrdC/SrdD
      # address math) so a fused full-tile owner branches over BOTH the store-init AND
      # the store body. Previously the store-init ran ahead of the guard, so a fused
      # owner paid the full ~SrdC/SrdD recompute in the exposed post-store tail even
      # though its store body was skipped. The store-init's SrdC/SrdD values are only
      # consumed by the (also-skipped) store body, so skipping the init for a fused
      # owner is runtime-safe; non-fused waves fall through doPostLoopStoreLabel and run
      # the full init + store unchanged.
      postLoopStoreDedupLabel = None
      if self.states.postLoopStoreInNll:
        postLoopStoreDedupLabel = Label("SkipPostLoopStore", "")
        doPostLoopStoreLabel = Label("DoPostLoopStore", "")
        # Guard branches target the adjacent doPostLoopStoreLabel -> short is fine.
        module.add(self.emitFusedStoreGuard(kernel, doPostLoopStoreLabel))
        # The skip jump spans the post-loop store-init + store body. That span is
        # tile-dependent and, measured, sits well inside the short-branch window
        # (85 KB / 15350 instructions of a 128 KB / 16384 budget on MT256x64, the
        # largest tile carrying the fused store), so it must not be hard-coded to
        # the 32-bit form: doing so took a 3-SGPR temp at the pool's high-water
        # mark, pushing 31 kernels past MaxSgpr. Leave a placeholder and let
        # updateBranchPlaceHolder choose from the measured distance once the body
        # has been emitted -- if it does pick the long form, the temp is allocated
        # there instead, after the store temps have been checked back in.
        dedupBranch = Module("postLoopStoreDedup_placeholder")
        dedupBranch.addComment1("FUSED NLL already stored D -> skip redundant post-loop store-init + store")
        module.add(dedupBranch)
        module.add(doPostLoopStoreLabel)

      # Post-loop store-init (SrdC/SrdD address math). Emitted AFTER the dedup guard so
      # a fused owner skips it (see tail-reduction note above). For non-PostLoopStoreInNll
      # builds no guard was emitted, so this runs inline exactly as before.
      # Step 4b-2: if SrdD's value was already hoisted before the main loop, the
      # post-loop copy must compute only SrdC (channels=["C"]) — SrdD is already
      # valid and re-emitting its SRD-init would duplicate the D labels. When the
      # hoist did not run (non-fused, doShadowInit, or SrdD pre-defined) fall back
      # to the full C+D init (channels=None), byte-identical to the legacy path.
      if not self.states.doShadowInit:
        self.removeSgprVarFromPool("SrdD")
        self.removeSgprVarFromPool("SrdC")
        module.add(self.buildSubtileStoreInitModule(
          kernel,
          channels=["C"] if self.states.postLoopSrdDHoisted else None))

      # Under LocalSplitU each group holds a partial sum over its own K slice,
      # so the groups are added together first.  The reduction leaves the
      # result in the same accumulators an unsplit kernel would have, which is
      # what lets everything below be the unsplit epilogue.  Where the tile
      # divides, each group reduces and stores only its own slice of the
      # output, as Components/LSU.py does: the slice lands in the leading
      # accumulators, notLocalSplitUGlobalWrite keeps the matching leading
      # elements, and ComputeStoreVgprs has already displaced coord 1 so those
      # elements address this group's slice.  Where it does not divide, every
      # group reduces and stores the whole tile, which is redundant but not
      # wrong.
      module.add(emitLsuTileReduction(self, kernel))

      module.addComment1("not-LocalSplitU: global write indices")
      module.add(self.notLocalSplitUGlobalWriteIndices(kernel))

      # global write
      #module.addComment1("not-LocalSplitU: global write")
      storeModule, deferredGSU0 = self.notLocalSplitUGlobalWrite(kernel, tensorParametersA, tensorParametersB)
      module.add(storeModule)
      if directStoreEnd is not None:
        module.add(directStoreEnd)
      if postLoopStoreDedupLabel is not None:
        module.add(postLoopStoreDedupLabel)
        # module now ends at the branch target, so the placeholder-to-end
        # instruction count that updateBranchPlaceHolder measures is the real span.
        self.updateBranchPlaceHolder(module, ["postLoopStoreDedup_placeholder"],
                                     [postLoopStoreDedupLabel.label], ["SBranch"])

      if postLoopValuCVgpr is not None:
        self.vgprPool.checkIn(postLoopValuCVgpr)
      releaseLsuTileReduction(self)

    # Deallocate registers used for C/D tiles after store code instructions are emitted
    dtileInfo.deallocVgprTileRegisters_legacy(self, kernel)

    hasDeferredGSU0 = deferredGSU0 and len(deferredGSU0.items()) > 0
    hasDeferredFixup = hasattr(self.states, 'deferredFixupModule') and self.states.deferredFixupModule is not None
    hasDeferredEdge = hasattr(self.states, 'deferredEdgeModules') and self.states.deferredEdgeModules
    hasDeferredPartials = hasattr(self.states, 'deferredPartialsModule') and self.states.deferredPartialsModule is not None
    hasDeferredActivation = hasattr(self.states, 'deferredActivationModules') and self.states.deferredActivationModules is not None
    hasAnyDeferred = hasDeferredGSU0 or hasDeferredFixup or hasDeferredEdge or hasDeferredPartials

    if hasAnyDeferred:
      loopComponent = Component.PersistentLoop.find(self)
      module.add(loopComponent.closePersistentLoop(self, kernel))
      # After persistent loop exits, skip over all deferred blocks
      kernelEndLabel = Label("KernelEnd", "")
      # Ending the program here instead of long-branching to a bare s_endpgm keeps the
      # executed path contiguous.  kernelEnd must stay side-effect free because it is now
      # evaluated before the deferred blocks are emitted.
      kernelEndModule = None
      if isPersistent(kernel):
        kernelEndModule = Component.TileProcessingStrategy.find(self).kernelEnd(self, kernel)
      kernelEndIsBare = not kernel["ProblemType"]["OutputAmaxD"] \
        and kernel["ProblemType"]["FusedA2A"] != "A2AGemm" \
        and (kernelEndModule is None or len(kernelEndModule.items()) == 0)
      if kernelEndIsBare:
        module.add(SEndpgm(comment="persistent loop done, skip deferred blocks"))
      else:
        with self.allocTmpSgpr(3, tag="kernelBodySubtile_tmpSgprInfo") as tmpSgprInfo:
          module.add(SLongBranchPositive(kernelEndLabel, tmpSgprInfo, comment="persistent loop done, skip deferred blocks"))
      module.addComment0("#" * 60)
      module.addComment0("#" * 60)
      module.addComment0("##")
      module.addComment0("##  DEFERRED BLOCKS START")
      module.addComment0("##  The following code blocks have been moved here from their")
      module.addComment0("##  original inline positions to keep the optimized NonEdge")
      module.addComment0("##  beta=0 store path close to the main loop.")
      module.addComment0("##  Each block is reached via unconditional branch from its")
      module.addComment0("##  original label stub and returns via branch-back.")
      module.addComment0("##")
      module.addComment0("#" * 60)
      module.addComment0("#" * 60)
      if hasDeferredFixup:
        module.appendModule(self.states.deferredFixupModule)
        self.states.deferredFixupModule = None
      if hasDeferredEdge:
        for edgeMod in self.states.deferredEdgeModules:
          module.appendModule(edgeMod)
        self.states.deferredEdgeModules = []
      if hasDeferredPartials:
        module.appendModule(self.states.deferredPartialsModule)
        self.states.deferredPartialsModule = None
        # writePartials pins vgprValuC to 0 for the duration of its block.
        if self.states.deferredPartialsValuCPinned:
          module.add(RegSet("v", "vgprValuC", self.states.c.startVgprValu))
          self.states.deferredPartialsValuCPinned = False
      if hasDeferredGSU0:
        module.appendModule(deferredGSU0)
      if hasDeferredActivation:
        module.add(SBranch(labelName=kernelEndLabel.getLabelName(), comment="skip over activation functions"))
        module.appendModule(self.states.deferredActivationModules)
        self.states.deferredActivationModules = None
      module.add(kernelEndLabel)
      if kernel["ProblemType"]["OutputAmaxD"]:
        module.add(self.insertAmaxD(kernel))
      # Mirror functionEnd's StreamK kernelEnd on the deferred-blocks epilogue.
      # Single-hop next-neighbor work stealing self-resets its per-queue counters via the
      # atomic_inc auto-reset bounds, so kernelEnd emits no explicit reset.
      if isPersistent(kernel):
        module.add(kernelEndModule)
      module.add(self.a2aDrainSendWait(kernel))
      module.add(SEndpgm(comment="Kernel End"))
    else:
      # If activation was deferred but no other deferred blocks exist, emit it before functionEnd
      if hasDeferredActivation:
        module.add(SBranch(labelName="KernelEnd", comment="skip over activation functions"))
        module.appendModule(self.states.deferredActivationModules)
        self.states.deferredActivationModules = None
      module.add(self.functionEnd(kernel, addLabel=True))

    # The grouped-gemm argument search runs once per launch of a grouped kernel, so it sits
    # past the kernel end instead of between the plain path and the main loop.
    if self.states.deferredMultiGemmModule is not None:
      module.addComment1("Grouped gemm argument search (out of line)")
      module.appendModule(self.states.deferredMultiGemmModule)
      self.states.deferredMultiGemmModule = None

    # Add a label at the end of the asm for indexing.
    module.add(Label("ASM_End", "The end of the kernel"))

    # Archs with RequiresVNopAfterTensorOp: a v_nop must follow every tensor op. StinkyTofu
    # places it for other kernels; this path skips it, so put one after each tensor op of the
    # final stream.
    if self.states.archCaps["RequiresVNopAfterTensorOp"]:
      module.setParent()
      for item in module.flatitems():
        if isinstance(item, (TensorLoadToLds, TensorStoreFromLds)):
          item.parent.add(VNop(1, "required after a tensor op"), item.parent.findIndex(item) + 1)

    moduleKernelBody.addBody(module)
    self.checkResources(kernel, moduleKernelBody) # check resource available or not
    self.applyOverflowVerdict(kernel, moduleKernelBody)


    # TODO: Check what does this do and enable this if needed
    # TensileLite instruction pass, temporarily disable due to build time.
    # Kernels with epilog especially with activation is too long (50000~ lines).
    # Need to refactor global write elements.
    #ripo = rocIsaPassOption()
    #ripo.removeDupFunc = bool(kernel["ActivationFuncCall"])
    #ripo.numWaves = kernel["NumThreads"] // kernel["WavefrontSize"]
    #if kernel["ProblemType"]["ActivationType"] == "all":
    #  ripo.removeDupAssign = False
    #if self.states.archCaps["HasSchedMode"]:
    #  ripo.insertDelayAlu = True
    #passResult = rocIsaPass(moduleKernelBody, ripo)
    #kernel["MathClocksUnrolledLoop"] = passResult.cycles


    error = self.states.overflowedResources
    print2(f"  found error code {error} with overflowed resources set to {self.states.overflowedResources}")

    return (error, str(moduleKernelBody))


  ##############################################################################
  # StreamK Constants In VGPRs
  ##############################################################################
  def isStreamKConstantsToVgprEnabled(self, kernel):
    # Variants that mark keepsConstantsInSgpr=True (the dynamic
    # per-XCD path references SK kernarg constants directly) cannot
    # cache them in VGPRs on gfx125x.
    return kernel["ISA"][:2] == (12, 5) and not self.states.streamK.keepsConstantsInSgpr

  def acquireStreamKConstSgpr(self, kernel, name):
    if self.isStreamKConstantsToVgprEnabled(kernel):
      idx = self.sgprPool.checkOut(1, name, preventOverflow=False)
      if idx + 1 > self.states.regCaps["MaxSgpr"]:
        self.setOverflowedResources(kernel, 2)
      return idx
    return name

  def releaseStreamKConstSgpr(self, nameOrIdx):
    if isinstance(nameOrIdx, int):
      self.sgprPool.checkIn(nameOrIdx)

  def skUsesRawQueueRank(self, kernel):
    """True when the per-XCD work-queue index must come from the RAW pre-remap
    launch WG rank, captured once into the reused persistent ``StreamKTileIdx``
    carrier (KernelWriterAssembly prologue) and read back in
    StreamK.graWorkGroup.

    The auto-reset wrap bound (tiles_q + W_q) assumes each queue's home-workgroup
    count equals distribute(skGrid, q), i.e. that the value feeding % numQueues
    densely covers [0, skGrid). Once WorkGroup0 has been remapped, its
    % numQueues is NOT count-preserving when the grid does not block evenly, so
    it skews the per-queue count and the counter drifts off 0. We therefore
    snapshot the raw launch id (== physical XCD rank) BEFORE any remap.

    ZERO additional persistent SGPRs are spent: the raw rank is stashed in the
    already-allocated ``StreamKTileIdx`` slot, which is provably dead in the
    [prologue, queue-read) window (see StreamK.usesRawQueueRank). A dedicated
    ``StreamKQueue`` SGPR was rejected because these SK4/SK5 kernels sit at the
    register ceiling and it overflowed the SGPR file on the tuned high-register
    SKXCC kernels (the unaligned-pool parity shift can cost up to 4 SGPRs).

    Two disjoint remap regimes need the raw rank:

      * WorkGroupMappingXCC == -1 -- the dynamic auto-WGM path, where the host
        picks WGMXCC = NUM_XCD > 1 at runtime and the wgmXCC CU-count remap skews
        the per-queue count.
      * StreamKXCCMapping != 0 with WorkGroupMappingXCC > 1 -- the SKXCC path,
        where the StreamKXCCMapping chiplet remap (plus the fixed WGMXCC > 1
        remap) rewrites WorkGroup0 non-count-preservingly. (SKXCC with WGMXCC ==
        1 is already count-preserving -- it stays on the cheap StreamKIdx %
        numQueues else-branch -- and WGMXCC == -1 is mutually exclusive with
        SKXCC, so the two disjuncts never overlap.)

    Fixed non-SKXCC WGMXCC solutions (== 1 no-op, or a tuned power-of-two > 1
    without SKXCC) are excluded: == 1 needs no fix (StreamKIdx already equals the
    raw rank). Single-XCD arches are trivially balanced; gfx12
    (WorkGroupIdFromTTM) re-reads the raw id from ttmp9. Kept in sync with
    StreamK.usesRawQueueRank."""
    return (kernel["StreamK"] in (4, 5)
            and self.states.archCaps["NumXCD"] > 1
            and not self.states.archCaps["WorkGroupIdFromTTM"]
            and (kernel["WorkGroupMappingXCC"] == -1
                 or (kernel["StreamKXCCMapping"] != 0
                     and kernel["WorkGroupMappingXCC"] > 1)))

  ##############################################################################
  # Move StreamK Constants to VGPRs
  ##############################################################################
  def moveStreamKConstantsToVgpr(self, kernel):
    """Move StreamK constant SGPRs (kernel args) to VGPRs to reduce SGPR pressure.

    Uses statically allocated VGPRs (startVgprSKConsts) that don't overlap with
    MXS/ValuAB/ValuC regions. At usage sites, v_readfirstlane_b32 brings values
    back to temp SGPRs as needed.
    """
    module = Module("Move StreamK constants to VGPRs")
    self.states.skConstVgprs = {}

    consts = ["ItersPerTile", "MagicNumberItersPerTile", "MagicShiftItersPerTile", "SKItersPerWG"]
    if kernel["StreamK"] == 3:
      consts += ["skGrid", "skTiles"]

    baseVgpr = self.states.startVgprSKConsts
    for i, name in enumerate(consts):
      v = baseVgpr + i
      self.states.skConstVgprs[name] = v
      module.add(VMovB32(dst=vgpr(v), src=sgpr(name), comment="Save %s to VGPR v%u" % (name, v)))

    # Fully free the SGPR slots so defineVariableSgprs can reuse them.
    # undefineSgpr checks them back into sgprPool (Available) AND emits
    # .set UNDEF so the assembler catches any stale references.
    # addSgprVarToPool would only put them in freeSgprVarPool which
    # defineSgpr intentionally blocks from reuse (see defineSgpr lines 514-518).
    for name in consts:
      module.add(self.undefineSgpr(name))

    # StreamKIdx is a var (not kernel arg) — value set later in preLoop
    v = baseVgpr + len(consts)
    self.states.skConstVgprs["StreamKIdx"] = v

    return module

  ##############################################################################
  # Persistent Compute Section
  #
  # Everything one persistent iteration does before the store: new-tile setup,
  # the prefetch prologue, the unroll loop, and the NGLL/NLL drain. Split out of
  # kernelBody so ReuseAcrossPersistent can emit it twice -- once for the first
  # tile, which fills the resident A registers, and once for the rest, which
  # reuse them -- while the store stays shared.
  #
  # Emits into the caller's module rather than returning its own: the StinkyTofu
  # backend finds the main-loop region by locating the last top-level module
  # named "loopBody", so an extra level of nesting would hide it.
  ##############################################################################
  def _persistentComputeSection(self, kernel, tensorParametersA, tensorParametersB, module, expand, tPM):
    module.add(self.setupNewTile(kernel, tensorParametersA, tensorParametersB, isOptNLL=False))

    if self.do["executeToPrefetchEnd"]:
      module.add(self.functionEnd(kernel, addLabel=False))
    self.states.numPackBuffer = 4 if kernel["ForceUnrollSubIter"] else self.states.numVgprBuffer # 2 buffers for ForceUnrollSubIter
    pack = [ Module() for i in range (self.states.numPackBuffer ) ]
    packPre = [ Module() for i in range (self.states.numPackBuffer ) ]
    self.preLoopLocalWriteCode = None
    preLoopLocalReadDrainEmitted = False

    # InitCIterWmma is resolved to 0/1 in SolutionStructs/Solution.py (-1 auto path).
    initCIterWmma = bool(kernel["InitCIterWmma"])

    if kernel["PrefetchGlobalRead"]:
      if self.states.doShadowInit:
        module.add(self.openShadowInit())
        # Setup moved behind the first TDM load (deferSetupPastFirstTdm); ahead of the
        # SrdD/SrdC removal so it can still use them as temporaries, as it did before.
        # The scheduler drops block comments here, so their headers ride on instruction comments.
        if self.deferGL2PrefetchCalcAddr(kernel):
          gl2 = Module("GL2 Prefetch Addresses")
          gl2.addComment2("GL2 Prefetch Addresses (after the first TDM load)")
          gl2.add(self.gl2PrefetchCalcAddr(kernel, tensorParametersA, tensorParametersB))
          for setup in _blockCommentsOnInstructions([gl2]):
            module.add(setup)
        if self.states.deferLdsAddrs:
          for setup in _blockCommentsOnInstructions([
              self.localReadAddresses(kernel, tensorParametersA, tensorParametersB, tPM),
              self.localWriteAddresses(kernel, tensorParametersA, tensorParametersB, tPM)]):
            module.add(setup)
        # SrdD/SrdC are used starting now, remove from sgpr pool
        self.removeSgprVarFromPool("SrdD")
        self.removeSgprVarFromPool("SrdC")
        module.add(self.globalWriteWorkGroupInit(kernel))
        if self.states.doShadowInit == 2:
          module.add(self.initC(kernel, initCIterWmma)) # initC while waiting for global reads
          if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
            module.add(self.initSumUnroll(kernel))
        module.add(self.closeShadowInit(kernel))

      # Wait for PGR code in setupNewTile
      if not kernel.get("UseLoopModel", False):
        module.add(self.getWaitcntCodeForPGR(
            kernel, tensorParametersA, tensorParametersB, "wait for global read"))
      # These cases loop back and run the prefetch loop again
      # we need an extra barrier to ensure that the ds_reads (either for SR or MFMA) from previous iteration
      # have finished before we generate the prefetch for the next summation index.
      # A single-wave TDM kernel has no other wave to order against, so it skips the barrier.
      if (isPersistent(kernel) or self.states.actualSummationLoops>1) \
         and not (kernel["NumWaves"] == 1 and (kernel["enableTDMA"] or kernel["enableTDMB"])):
        module.add(workgroupBarrier(kernel, "For stream-k / persistent loop"))

      # local write
      if not kernel["NoLdsWriteCode"]:
        preLoopLocalWriteCode = self.preLoopLocalWriteDo(kernel, tensorParametersA, tensorParametersB)
        module.add(preLoopLocalWriteCode)
      # elif kernel["enableTDMA"] and kernel["enableTDMB"]:
      #   preLoopLocalWriteCode = self.preLoopLocalWriteDoMX(kernel, tensorParametersA, tensorParametersB)
      #   module.add(preLoopLocalWriteCode)

      #TODO: TDM
      # Swap local ptrs A(MXSA)
      # GIR OWNS the copy-descriptor swap.  This pre-loop block rotates the TDM descriptor for
      # EVERY operand before the first prefetch group; GIR's prologue already carries the swap
      # Marks its dataflow placed (after chunk 0's copies, before chunk 1's), so emitting these too
      # rotates twice and lands chunk 0 in buffer 1 — inverting the whole ring against what the
      # reads expect.  Verified in the .s: two `s_xor tdm ^= 0x4000` ahead of the first
      # `tensor_load_to_lds`, with GIR's own swap+load pairs following.
      if not kernel.get("UseLoopModel", False) and kernel["enableTDMA"]:
        module.addComment1("TDM swap lds a")
        module.add(self.tdmSwapLdsOffset(kernel, tensorParametersA))
      else:
        module.addComment1("local write swap a")
        module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA))
      if "MX" in tensorParametersA and not kernel.get("UseLoopModel", False):
        module.addComment1("local write swap mxsa")
        if kernel["enableTDMA"]:
          module.add(self.tdmSwapLdsOffset(kernel, tensorParametersA["MX"]))
        else:
          module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA["MX"]))
      # Swap local ptrs B(MXSB)
      if "MX" in tensorParametersB and not kernel.get("UseLoopModel", False):
        module.addComment1("local write swap mxsb")
        if kernel["enableTDMA"] and kernel["enableTDMB"]:
          # On more waves MXSB's set swaps with its owner, unless that owner is a dead MXSA.
          swap = self.tdmSwapLdsOffset(kernel, tensorParametersB["MX"])
          if kernel["NumWaves"] == 1 or swap.items():
            module.add(swap)
        elif not kernel["enableTDMB"]:
          module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB["MX"]))

      if kernel.get("UseLoopModel", False):                # GIR owns the copy-descriptor swap (see above)
        pass
      elif kernel["enableTDMB"]:
        #TODO: TDM refactor
        if kernel["NumWaves"] == 1 or self.tdmSeparateABDescriptors(kernel):
          module.addComment1("TDM swap lds b")
          module.add(self.tdmSwapLdsOffset(kernel, tensorParametersB))
      else:
        module.addComment1("local write swap b")
        module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB))
      # Swap Metadata
      if kernel["enableTDMMetadata"] and not kernel.get("UseLoopModel", False):
          module.addComment1("TDM swap lds metadata")
          module.add(self.tdmSwapLdsOffset(kernel, tPM))
      # swap local write memory token
      self.states.ldsWriteTokenIdx = \
          self._nextLdsToken(self.states.ldsWriteTokenIdx)

      # prefetch global read for PGR>=2
      if kernel["PrefetchGlobalRead"] >= 2:
        for idxPgr in range(1, kernel["PrefetchGlobalRead"]):
          if kernel.get("UseLoopModel", False):
            # GIR OWNS the prefetch peel.  Its prologue block carries one copy Move per (operand,
            # buffer) plus the swap and gr_increment Marks its dataflows placed, and the prologue
            # fork realizes every one of them through the leaf emitters.  Emitting the scaffold's
            # PGR peel as well would issue each tensor_load TWICE and rotate both the descriptor
            # and the global-read address twice per chunk — which is exactly the double swap that
            # showed up in the prologue while the copies were still scaffold-owned and only the
            # swaps had moved to GIR.  One owner per phase; for the loop model that owner is GIR.
            continue
          module.add(self.openPrefetchGlobalRead2orMore(kernel, tensorParametersA, tensorParametersB, idxPgr))
          # For UnrollLoopSwapGlobalReadOrder, we also need to swap ds write A/B order.
          # In scheduling, we always schedule lwa first then lwb second,
          # Putting lwb in lwa's code object can easily change the order.
          # swap the order of global read (B->A)
          # - swapAB (grBA=True)
          # - isSwapGlobalReadOrderForDtvOrDtl is true
          tensorParameters1st, tensorParameters2nd = self._dcpThickThinIssueOrder(
            kernel, tensorParametersA, tensorParametersB)
          tc1 = tensorParameters1st["tensorChar"]
          tc2 = tensorParameters2nd["tensorChar"]
          if (not self._dcpDivergent(kernel)
              and (kernel["UnrollLoopSwapGlobalReadOrder"] == 1
                   or self.isSwapGlobalReadOrderForDtvOrDtl(kernel))):
            tensorParameters1st, tensorParameters2nd = tensorParameters2nd, tensorParameters1st
            tc1, tc2 = tc2, tc1
          # skip second PGR if DTV is true
          skip1st = kernel["DirectToVgpr%s"%tc1]
          skip2nd = kernel["DirectToVgpr%s"%tc2]

          # skip wait for DTL if global load 1st is DTL
          skip1stWaitForDtl = idxPgr > 1 or kernel["NoLdsWriteCode"]
          skip2ndWaitForDtl = kernel["DirectToLds%s"%tc1] or idxPgr > 1
          def emitPgrMx(tP):
            tc = tP["tensorChar"]
            if kernel["DirectToVgprMXS%s"%tc]:
              return
            g2lBufIdx = 0
            if kernel["UnrollLoopSwapGlobalReadOrder"] == 1:
              # use second buffer
              g2lBufIdx = 1
            module.add(self.directToLdsM0Update(kernel, 1, tP["MX"], skipWait=True))
            module.add(self.globalReadDo(kernel, 0, tP["MX"], g2lBufIdx=g2lBufIdx))
          def emitPgr1st():
            if not skip1st:
              g2lBufIdx1st = 0
              if kernel["UnrollLoopSwapGlobalReadOrder"] == 1 or kernel["DirectToVgpr%s"%tc1]:
                # use second buffer
                g2lBufIdx1st = 1
              module.add(self.directToLdsM0Update(kernel, 1, tensorParameters1st, skip1stWaitForDtl))
              module.add(self.globalReadDo(kernel, 0, tensorParameters1st, g2lBufIdx=g2lBufIdx1st, tPM=tPM))
          def emitPgr2nd():
            if not skip2nd:
              g2lBufIdx2nd = 0
              if kernel["UnrollLoopSwapGlobalReadOrder"] == 1 or kernel["DirectToVgpr%s"%tc2]:
                # use second buffer
                g2lBufIdx2nd = 1
              module.add(self.directToLdsM0Update(kernel, 1, tensorParameters2nd, skip2ndWaitForDtl))
              module.add(self.globalReadDo(kernel, 0, tensorParameters2nd, g2lBufIdx=g2lBufIdx2nd, tPM=tPM))
          _emitGlobalReadsSplatFirst(kernel, tensorParameters1st, tensorParameters2nd,
                                          emitPgr1st, emitPgrMx, emitPgr2nd)
          # Sparse: prefetch metadata global read for PGR>=2 (mirrors setupNewTile PGR=1 prefetch).
          if kernel["enableTDMMetadata"] and not kernel["DirectToVgprSparseMetadata"]:
            module.add(self.directToLdsM0Update(kernel, 1, tPM))
            module.add(self.globalReadDo(kernel, 0, tPM, g2lBufIdx=0))
          if idxPgr < kernel["PrefetchGlobalRead"] - 1:
            # generate GR inc code except for the last prefetch
            prefetchIdx = kernel["PrefetchGlobalRead"] - 1 - idxPgr
            module.add(self.globalReadIncrementAB(kernel, tensorParametersA, tensorParametersB, self.states.unrollIdx, prefetchIdx))
            # swap Tensor memToken
            self.states.ldsTensorTokenIdx = \
                self._nextLdsToken(self.states.ldsTensorTokenIdx)
            if self.states.dcpTokenGate:
              self._dcpAdvanceTokens("Tensor")

          # swap local ptrs again if DirectToLds is enabled
          skipMetaSwap = kernel["ProblemType"]["Sparse"] and not kernel["DirectToLdsMetadata"]
          if kernel["DirectToLdsA"]:
            module.addComment1("local write swap a")
            module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA, prefetch=True, skipMetaSwap=skipMetaSwap))
          if ("MX" in tensorParametersA) and kernel["DirectToLdsMXSA"]:
            module.addComment1("local write swap mxsa")
            module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA["MX"]))
          if ("MX" in tensorParametersB) and kernel["DirectToLdsMXSB"]:
            module.addComment1("local write swap mxsb")
            module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB["MX"]))
          if kernel["DirectToLdsB"]:
            module.addComment1("local write swap b")
            module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB, prefetch=True, skipMetaSwap=skipMetaSwap))
          # swap ldsDirectToLDSTokenIdx
          self.states.ldsDirectToLDSTokenIdx = \
            self._nextLdsToken(self.states.ldsDirectToLDSTokenIdx)

        # generate exit code.  Under the loop model the guard belongs at GIR's branch point, in the
        # prologue fork below; emitting the labels here would put the peel past both of them.
        if not kernel.get("UseLoopModel", False):
          for idxPgr in range(0, kernel["PrefetchGlobalRead"] + 1):
            module.add(self.closePrefetchGlobalRead2orMore(kernel, tensorParametersA, tensorParametersB, idxPgr))

      self.states.subTileIdx = 0

      # Init for 3LDSBlk. LRAddr related initialization
      if self.states.IncLdsBufSwitch:
        # init Sreg only. Call A only because Sreg is common for A and B
        module.add(self.lraAddressesInitFor3LDSBlk(kernel, tensorParametersA, True, False))

      # sync threads before prefetch-local
      if self.states.numItersPLR:
        # not generate wait for local write if LDS write code is not generated
        if not kernel["NoLdsWriteCode"]:
          module.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, "0prefetch wait for local write"))
        module.add(self._syncThreads(kernel, "LW to PLR, sync"))

        usePLRPack = self.states.doFullPackCodePrefetch or (kernel["UseCustomMainLoopSchedule"] and kernel["UsePLRPack"])

      # prefetch-local
      # GATE ON the loop model, NOT on numItersPLR.  GIR now owns the global prefetch (the scaffold's
      # prefetch-0 and PGR-peel sites are both off under the loop model), and the prologue block is
      # what emits it.  `numItersPLR` is `PrefetchLocalRead % LoopIters`, so PLR=0 — and PLR=1 with
      # LoopIters==1 — made it 0 and skipped the fork entirely: no copies before the loop at all,
      # and the steady body then reads uninitialised LDS.  The read-fill this replaces is PLR-shaped;
      # the COPIES are not, and they must be emitted for every PLR.
      if kernel.get("UseLoopModel", False):
        loopModelPrologue(self, kernel, tensorParametersA, tensorParametersB, module, pack, packPre,
                          self.openPrefetchGlobalRead2orMore, self.closePrefetchGlobalRead2orMore,
                          self.states.numItersPLR)
        self.states.SubTileIdx = (self.states.SubTileIdx + 1) % kernel["numSubTiles"]
      elif self.states.numItersPLR:
        # in some cases need an extra copy of the LDS read with appropriate double buffer offsets
        for plrIdx in range(0, self.states.numItersPLR):
          packPre[plrIdx] = Module()
          pack[plrIdx] = Module()
          # we need to create separate module for prefetch pack
          # pack[plrIdx] will be updated in loopBody and the new code added loopBody will be also added prefetch part
          # if we insert pack[plrIdx] here.
          packPrePrefetchA = Module("Pack pre A code for prefetch")
          packPrePrefetchB = Module("Pack pre B code for prefetch")
          if kernel["_HalfPLR"]:
            self.states.halfPLRGroups = self.getHalfPLRGroups(kernel, 0, 0)
          for espi in range(0, 1):
            for iui in range(0,kernel["InnerUnroll"]):
              prefetchReadsA = Module("prefetch local reads A set")
              prefetchReadsB = Module("prefetch local reads B set")
              # The prologue prefetch is a third read site, separate from the loop
              # body and the NGLL/NLL drain, and it needs the same RAP gate: the
              # reuse copy already has the resident operand.
              if iui*self.states.numReadsIterCoalescedA < kernel["InnerUnroll"] and not self.rapSkipsResidentLoads(kernel, "A"):
                prefetchReadsA.addComment1("local read prefetch a")
                localReadCodeA, packCodeA, packPreA = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadA, iui*self.states.numReadsIterCoalescedA, espi, tensorParametersA)
                prefetchReadsA.add(localReadCodeA)
                if self.states.doPackPreSchedulingNextLoop or usePLRPack:
                  packPrePrefetchA.add(packPreA)
                else:
                  pack[plrIdx].add(packPreA)
                if usePLRPack:
                  # usePLRPack case, generate all pack code at prefetch phase
                  # CMS only needs 1st PLRPack code insertion in preLoop, but localReadDo returns only 1st PLRPack code.
                  # No need to check iui==0
                  packPrePrefetchA.add(packCodeA)
                else:
                  pack[plrIdx].add(packCodeA)
              if kernel["ProblemType"]["MXBlockA"] and not self.rapSkipsResidentLoads(kernel, "MXSA"):
                if iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"]:
                  prefetchReadsA.addComment1("local read prefetch mxsa")
                  localReadCodeMXSA, packCodeMXSA, packPreMXSA = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMXSA, iui*self.states.numReadsIterCoalescedMXSA, espi, tensorParametersA["MX"])
                  prefetchReadsA.add(localReadCodeMXSA)
                  pack[plrIdx].add(packPreMXSA)
                  pack[plrIdx].add(packCodeMXSA)
              if kernel["ProblemType"]["MXBlockB"] and not self.rapSkipsResidentLoads(kernel, "MXSB"):
                if iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"]:
                  prefetchReadsB.addComment1("local read prefetch mxsb")
                  localReadCodeMXSB, packCodeMXSB, packPreMXSB = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMXSB, iui*self.states.numReadsIterCoalescedMXSB, espi, tensorParametersB["MX"])
                  prefetchReadsB.add(localReadCodeMXSB)
                  pack[plrIdx].add(packPreMXSB)
                  pack[plrIdx].add(packCodeMXSB)
              if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
                if iui*self.states.numReadsIterCoalescedMetadata < kernel["InnerUnroll"]:
                  # Keep metadata after MXSB on the B side.
                  prefetchReadsB.addComment1("local read prefetch metadata")
                  localReadCodeM, packCodeM, packPreM = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadMetadata, iui*self.states.numReadsIterCoalescedMetadata, espi, tPM)
                  prefetchReadsB.add(localReadCodeM)
                  # no packPre scheduling support for M
                  pack[plrIdx].add(packPreM)
                  pack[plrIdx].add(packCodeM)
              if iui*self.states.numReadsIterCoalescedB < kernel["InnerUnroll"] and not self.rapSkipsResidentLoads(kernel, "B"):
                prefetchReadsB.addComment1("local read prefetch b")
                localReadCodeB, packCodeB, packPreB = self.localReadDo(kernel, plrIdx*self.states.numIterPerCoalescedReadB, iui*self.states.numReadsIterCoalescedB, espi, tensorParametersB)
                prefetchReadsB.add(localReadCodeB)
                if self.states.doPackPreSchedulingNextLoop or usePLRPack:
                  packPrePrefetchB.add(packPreB)
                else:
                  pack[plrIdx].add(packPreB)
                if usePLRPack:
                  # usePLRPack case, generate all pack code at prefetch phase
                  # CMS only needs 1st PLRPack code insertion in preLoop, but localReadDo returns only 1st PLRPack code.
                  # No need to check iui==0
                  packPrePrefetchB.add(packCodeB)
                else:
                  pack[plrIdx].add(packCodeB)
              prefetchReadModules = {"A": prefetchReadsA, "B": prefetchReadsB}
              module.add(prefetchReadModules[self.states.localReadSideOrder[0]])
              module.add(prefetchReadModules[self.states.localReadSideOrder[1]])
              if not kernel["ForceUnrollSubIter"] and (iui*self.states.numReadsIterCoalescedA < kernel["InnerUnroll"]):
                module.addComment1("local read inc a")
                module.add(self.localReadInc(kernel, iui, tensorParametersA))
              if kernel["ProblemType"]["MXBlockA"] and (not kernel["ForceUnrollSubIter"] and (iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"])):
                if iui*self.states.numReadsIterCoalescedMXSA < kernel["InnerUnroll"]:
                  module.addComment1("local read inc mxsa")
                  module.add(self.localReadInc(kernel, iui, tensorParametersA["MX"]))
              if kernel["ProblemType"]["MXBlockB"] and (not kernel["ForceUnrollSubIter"] and (iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"])):
                if iui*self.states.numReadsIterCoalescedMXSB < kernel["InnerUnroll"]:
                  module.addComment1("local read inc mxsb")
                  module.add(self.localReadInc(kernel, iui, tensorParametersB["MX"]))
              if not kernel["ForceUnrollSubIter"] and (kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]):
                if iui*self.states.numReadsIterCoalescedMetadata < kernel["InnerUnroll"]: # no local read code if DirectToVgpr is enabled
                  module.addComment1("local read inc metadata")
                  module.add(self.localReadInc(kernel, iui, tPM))
              if not kernel["ForceUnrollSubIter"] and (iui*self.states.numReadsIterCoalescedB < kernel["InnerUnroll"]):
                module.addComment1("local read inc b")
                module.add(self.localReadInc(kernel, iui, tensorParametersB))
          # Gather A, B conversion code based on scheduling order
          packPrePrefetchItems = []
          self._interleavePackAB(kernel, packPrePrefetchA.flatitems(), packPrePrefetchB.flatitems(), packPrePrefetchItems, prefetch=True)
          if len(packPrePrefetchItems) > 0:
            module.add(SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="Wait for LRA and LRB to complete (for pre Pack code)"))
            preLoopLocalReadDrainEmitted = True

            module.addItems(packPrePrefetchItems)
          else:
            # no packPre code. Disable packPre scheduling
            self.states.doPackPreSchedulingThisLoop = False
            self.states.doPackPreSchedulingNextLoop = False

        self.states.SubTileIdx = (self.states.SubTileIdx + 1) % kernel["numSubTiles"]
      elif self.states.numItersPLR == 0 and kernel["UseCustomMainLoopSchedule"]:
        # For numItersPLR=0 and CMS we prefetch only half the local reads
        localReadCodeA = Module()
        localReadCodeB = Module()
        packCodeA = Module()
        packCodeB = Module()
        for espi in range(0, 1):
          localReadCodeA_, packCodeA_, packPreCodeA_ = self.localReadDo(kernel, 0, 0, espi, tensorParametersA)
          localReadCodeB_, packCodeB_, packPreCodeB_ = self.localReadDo(kernel, 0, 0, espi, tensorParametersB)
          localReadCodeA.add(localReadCodeA_)
          localReadCodeB.add(localReadCodeB_)
          packCodeA.add(packPreCodeA_)
          packCodeA.add(packCodeA_)
          packCodeB.add(packPreCodeB_)
          packCodeB.add(packCodeB_)
        localReadCodeA = localReadCodeA.flatitems()
        localReadCodeB = localReadCodeB.flatitems()
        packCodeA = packCodeA.flatitems()
        packCodeB = packCodeB.flatitems()

        module.add(self._syncThreads(kernel, "Wait for PGR1 of all waves to complete"))
        for lri in range(len(localReadCodeA) // 2):
          module.add(localReadCodeA[lri])
        for lri in range(len(localReadCodeB) // 2):
          module.add(localReadCodeB[lri])
        module.add(SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="Wait for LRA and LRB to complete"))
        preLoopLocalReadDrainEmitted = True
        if kernel["UsePLRPack"]:
          for pi in range(len(packCodeA) // 2):
            module.add(packCodeA[pi])
          for pi in range(len(packCodeB) // 2):
            module.add(packCodeB[pi])

      module.add(self.closeSumAtLeastUnroll(kernel, tensorParametersA, tensorParametersB, prefetch=True, isOptNLL=False, isNGLL=False))

    if kernel["PrefetchGL2"]:
      skipGL2Label = Label(self.rapLabel("Skip_GL2"), "")
      loopCounter = self.loopCounter(kernel, self.states.unrollIdx)
      pgr = kernel["PrefetchGlobalRead"]
      gl2 = kernel["PrefetchGL2"]
      gl2Fold = kernel.get("_TailFolding", False) and self.tailFoldingGL2Clamp(kernel)
      # TF0: no tmp sgpr, so its allocation and code stay unchanged
      with (self.allocTmpSgpr(1, tag="gl2FoldPreLoop") if gl2Fold else contextlib.nullcontext()) as tmp:
        if gl2Fold:
          # TailFolding: when K has a tail the last k-tile is partial, so every GL2 prefetch threshold
          # is one higher: PGR (+1) here, PGR+n (+1) below, PGR+GL2 (+1) recomputed in the loop.
          module.add(SAndB32(dst=sgpr(tmp.idx), src0=sgpr("SizesSum+%u" % self.states.unrollIdx), \
            src1=kernel["DepthU"] - 1, comment="TailFolding: SCC = (K %% %u != 0)" % kernel["DepthU"]))
          module.add(SAddCU32(dst=sgpr(tmp.idx), src0=pgr, src1=0, comment="TailFolding: pre-loop GL2 threshold = PGR (+1 if K tail)"))
          module.add(SCmpLeU32(src0=loopCounter, src1=sgpr(tmp.idx), comment="TailFolding: counterL <= PGR (+1 if K tail)"))
        else:
          gl2Stop = self.a2aGL2EarlyStop(kernel, tensorParametersB)
          module.add(SCmpLeU32(src0=loopCounter, src1=hex(pgr + gl2Stop), comment="counterL<=PGR"))
        module.add(SCBranchSCC1(labelName=skipGL2Label.getLabelName(), comment=""))
        module.add(self.gl2PrefetchSkipPGR(kernel, tensorParametersA, tensorParametersB))
        module.add(self.gl2PrefetchIssueLoad(kernel, tensorParametersA, tensorParametersB))
        # The prefetch runs PrefetchGL2 iterations ahead, so the prologue primes that many chunks:
        # one issue, then an advance-and-issue per further depth. Each is guarded on its own
        # counter, so a loop shorter than the depth just takes fewer primes.  The folded threshold
        # is carried in the tmp and stepped by one per prime, which is the same +1 the constant
        # form takes.
        for gl2Prime in range(1, gl2):
          if gl2Fold:
            module.add(SAddU32(dst=sgpr(tmp.idx), src0=sgpr(tmp.idx), src1=1, comment="TailFolding: pre-loop GL2 threshold = PGR+%u (+1 if K tail)"%gl2Prime))
            module.add(SCmpLeU32(src0=loopCounter, src1=sgpr(tmp.idx), comment="TailFolding: counterL <= PGR+%u (+1 if K tail)"%gl2Prime))
          else:
            module.add(SCmpLeU32(src0=loopCounter, src1=hex(pgr + gl2Prime + gl2Stop), comment="counterL<=PGR+%u"%gl2Prime))
          module.add(SCBranchSCC1(labelName=skipGL2Label.getLabelName(), comment=""))
          module.add(self.gl2PrefetchIncrementAddr(kernel, tensorParametersA, tensorParametersB))
          module.add(self.gl2PrefetchIssueLoad(kernel, tensorParametersA, tensorParametersB))
        module.add(skipGL2Label)

    loopCopies = 3 if kernel["_HalfPLR"] else 2 if expand else 1
    if kernel.get("UseLoopModel", False):
      # GIR's chain IS the unroll: a ring the trip does not close keeps turning, and emitting
      # fewer copies than it built leaves blocks whose frame edges name instructions nobody wrote.
      loopCopies = max(loopCopies, len(loopModelSteadyBlocks(self, kernel)))
    isDTV = (kernel["DirectToVgprA"] or kernel["DirectToVgprB"])
    isULSGRO = kernel["UnrollLoopSwapGlobalReadOrder"] == 1
    # DTLA+DTLB+PGR2 case, NGLL code is same and no need to genenerate even/odd NGLL
    isULSGROForNGLL = isULSGRO and (not (kernel["DirectToLdsA"] and kernel["DirectToLdsB"] and kernel["PrefetchGlobalRead"]>=2))
    needSecondLoop = (not expand) and (isULSGRO or isDTV) # need 2 MainLoop for 2 buffers (PGR1/2)
    needSecondNGLL = (not expand) and (isULSGROForNGLL or isDTV) and kernel["PrefetchGlobalRead"] >= 2# need 2 NGLL for 2 buffers (PGR>=2)
    if loopCopies == 1 and needSecondLoop:
      # force to generate 2 loop bodies
      loopCopies = 2
    self.states.unrollLoopCopies = loopCopies

    loopLabelToNoGRloopAfterABLoop = Label("NoGRloopAfterABLoop", "" )

    def _kernelBody(pack, packPre, nta, ntb):
      # open unrolled summation loop
      module.addComment2("Unrolled Loop(s) - Begin")
      if kernel["enableTDMA"] and kernel["enableTDMB"] and \
         (not kernel["PrefetchGlobalRead"] or decoupledSingleBuffered(kernel)):
        primeWhy = "PGR=0" if not kernel["PrefetchGlobalRead"] else "single LDS blk"
        module.add(SBarrier(comment=f"TDM {primeWhy}: prime barrier before loop"))
      if _needsPreLoopLocalReadDrain(kernel, self.states.numItersPLR,
                                     preLoopLocalReadDrainEmitted):
        module.add(SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1,
                            comment="complete one-time pre-loop local reads"))
      module.add(self.openLoop(kernel, tensorParametersA, tensorParametersB, self.states.unrollIdx, beginLabelOnly=False, nta=nta, ntb=ntb))

      loop = Module("loopBody")
      rapKTileCopies = self.rapUnrolledLoopCopies(kernel)
      if rapKTileCopies > 1:
        # One copy per resident k-tile that the NGLL/NLL sections cannot cover.
        # Chained the same way UnrollLoopSwapGlobalReadOrder chains its two
        # bodies: every copy but the last skips the close and gets a hand-written
        # decrement and exit test, so the shell still closes exactly once.
        loopCounter = self.loopCounter(kernel, self.states.unrollIdx)
        for lc in range(0, rapKTileCopies):
          finalLoop = lc == rapKTileCopies - 1
          loop.add(self._loopBody(kernel, tensorParametersA, tensorParametersB, pack, packPre,
                                  lc, rapKTileCopies, finalLoop, skipClose=not finalLoop,
                                  nta=nta, ntb=ntb, rapKTile=lc))
          if not finalLoop:
            if self.states.numItersPLR == 0:
              # The next section reads the next LDS buffer. Without the local-read
              # prefetch no read in the body advances the token to it, and a read
              # token left behind the tensor token lets the scheduler hoist that
              # section's TDM above the reads of the buffer it overwrites.
              self.states.ldsReadTokenIdx = self._nextLdsToken(self.states.ldsReadTokenIdx)
              if self.states.dcpTokenGate:
                self._dcpAdvanceTokens("Read")
            loop.add(SSubU32(dst=loopCounter, src0=loopCounter, src1=1,
                             comment="dec counterL (RAP k-tile %u of %u)"%(lc + 1, rapKTileCopies)))
            # Leave for the shared exit once this problem's K is used up, so one
            # kernel can serve every K up to the resident count. While the size
            # predicates still pin K to all of them this is never taken.
            #
            # Nothing of closeLoop's has to be repeated here: under RAP it emits
            # only this decrement, the counter test, the back edge and the end
            # label. The odd/even LDS pointer fixups all sit behind
            # ExpandPointerSwap, which RAP rejects, and the HalfPLR prefetch call is
            # empty with HalfPLR off.
            loop.add(SCmpEQU32(src0=loopCounter, src1=0,
                               comment="RAP: any resident k-tile left for this K?"))
            # getFormatting, not the bare name: this names a label closeLoop
            # defines, and rapLabel has already been applied by the helper.
            loop.add(SCBranchSCC1(
                labelName=Label.getFormatting(
                    self.unrollLoopEndLabelName(kernel, self.states.unrollIdx, nta, ntb)),
                comment="RAP k-tile %u of %u ends here, join the shared exit"
                        % (lc + 1, rapKTileCopies)))
        # Anything emitted after the sections -- the post-loop, the next copy's
        # prologue -- must not be read as belonging to the last section, or the
        # section-relative guards above would drop work those parts still need.
        self.states.rapKTileIdx = 0
      elif needSecondLoop and kernel["PrefetchGlobalRead"] >= 2:
        # force to generate 2 loop bodies (PGR2 only)
        # TODO: unify 2 loop bodies code generation with else case

        # second LW buffer check for UnrollLoopSwapGlobalReadOrder
        dsWriteBA = True if isULSGRO else False
        # second GR buffer check for DTV
        isDTVGRSecondBuf = True if isDTV else False
        loop.add(self._loopBody( kernel, tensorParametersA, tensorParametersB, pack, packPre, 0, loopCopies, False , dsWriteBA=dsWriteBA, isDTVGRSecondBuf=isDTVGRSecondBuf, skipClose=True, nta=nta, ntb=ntb))

        # loop counter decrement
        loopCounter = self.loopCounter(kernel, self.states.unrollIdx)
        loop.add(SSubU32(dst=loopCounter, src0=loopCounter, \
                           src1=1, \
                           comment="dec counterL"))
        endCounter = kernel["PrefetchGlobalRead"]
        loop.add(SCmpLeU32(src0=loopCounter, \
                             src1=hex(endCounter), \
                            comment="counteL<=%d"%endCounter))
        loop.add(SCBranchSCC1(labelName=loopLabelToNoGRloopAfterABLoop.getLabelName(), comment="exit LoopL" ))
        if kernel["ProblemType"]["FusedA2A"] == "A2AGemm":
          loop.add(self.a2aSecondCopyLabel(kernel, nta, ntb))
        # grBA check for UnrollLoopSwapGlobalReadOrder
        grBA = True if isULSGRO else False
        loop.add(self._loopBody( kernel, tensorParametersA, tensorParametersB, pack, packPre, 1, loopCopies, True , grBA=grBA, nta=nta, ntb=ntb))
      else:
        for lc in range(0, loopCopies):
          # second GR buffer check for DTV
          isDTVGRSecondBuf = True if isDTV and lc == 0 else False
          # loop body code generation
          finalLoop = lc == loopCopies - 1
          if lc == 1 and kernel["ProblemType"]["FusedA2A"] == "A2AGemm" and not kernel["SuppressNoLoadLoop"]:
            loop.add(self.a2aSecondCopyLabel(kernel, nta, ntb))
          loop.add(self._loopBody( kernel, tensorParametersA, tensorParametersB, pack, packPre, lc, loopCopies, finalLoop, isDTVGRSecondBuf=isDTVGRSecondBuf, nta=nta, ntb=ntb ))
          if self.states.numItersPLR == 0 and not finalLoop:
            # swap LDS read buffer
            self.states.ldsReadTokenIdx = self._nextLdsToken(self.states.ldsReadTokenIdx)
            if self.states.dcpTokenGate:
              self._dcpAdvanceTokens("Read")

      if _loopReadsFeedOwnTrip(kernel, self.states.numItersPLR):
        # Each trip reads its own k-tile from LDS, so a ds_load DsSpread holds back is waited
        # on by a WMMA of the same trip (an exposed s_wait_dscnt), as in the no-load loop.
        moveIntoNoDsSpread(loop)
      module.add(loop)
      module.add(self.a2aNextSegment(kernel, tensorParametersA, tensorParametersB,
                                     stepBack=kernel["PrefetchGlobalRead"] >= 2,
                                     targetLabel=self.a2aLoopLabel(kernel, "LoopBegin", nta, ntb),
                                     skipLabel=self.a2aLoopSkipLabel(kernel, nta, ntb)))
      module.add(self.emitHalfPlrPrefetchAcrossPersistentBlock(
          kernel, tensorParametersA, tensorParametersB))

    if kernel["AdaptiveGemmNTAB"] == 0:
      _kernelBody(pack, packPre, 0, 0)
    else:
      # AdaptiveGemmNTAB: dispatch is decided host-side and forwarded via
      # internalArg0 bits 12 (NTA) and 13 (NTB). Host clears those bits when
      # the chosen NT value would be 0, and only sets them after compressing
      # GSU into bits 0..11 (or 0..10 when bit 11 is reserved for device
      # scalar alpha). Requires InternalArgsSupport.version >= 3, which codegen
      # guarantees by bumping KernArgsVersion when AdaptiveGemmNTAB!=0.
      originalNta = tensorParametersA["NonTemporal"]
      originalNtb = tensorParametersB["NonTemporal"]

      hasTH = self.states.asmCaps.get("HasTHModifier", False)
      if hasTH:
        originalThA = tensorParametersA["TemporalHint"]
        originalThB = tensorParametersB["TemporalHint"]

      ntCombos = [[0, 0], [0, 4], [4, 0]]
      ntLabels = [Label("LoopBody_NTA{}_NTB{}".format(nta, ntb), "") for nta, ntb in ntCombos]
      ntLabelDone = Label("LoopBody_NTA_NTB_Done", "")

      # Bit layout in sgpr("GSU") (== internalArg0 low 16b):
      #   bit 12 -> NTA (1 means use NTA=4)
      #   bit 13 -> NTB (1 means use NTB=4)
      kNtaMask = 0x1000
      kNtbMask = 0x2000

      module.addComment1("AdaptiveGemmNTAB: 3-way bit-based dispatch from internalArg0")

      with self.allocTmpSgpr(1) as tmpNtBitsInfo:
        tmpNtBits = tmpNtBitsInfo.idx
        # Extract both NT bits then dispatch on the 3 combos.
        # ntCombos order: [0,0]=idx0, [0,4]=idx1, [4,0]=idx2
        # Use long branches because each kernelBody is large (>128KB possible).
        module.add(SAndB32(dst=sgpr(tmpNtBits), src0=sgpr("GSU"),
                           src1=hex(kNtaMask | kNtbMask), comment="extract NTA|NTB bits"))
        module.add(SCmpEQU32(src0=sgpr(tmpNtBits), src1=hex(kNtbMask),
                             comment="NTB=4 only ?"))
        module.add(self.longBranchScc1(ntLabels[1], 1, comment="-> NTA0_NTB4"))
        module.add(SCmpEQU32(src0=sgpr(tmpNtBits), src1=hex(kNtaMask),
                             comment="NTA=4 only ?"))
        module.add(self.longBranchScc1(ntLabels[2], 1, comment="-> NTA4_NTB0"))
        # Fall through to ntLabels[0] (NTA0_NTB0)

      # _kernelBody() mutates self.states (ldsWriteTokenIdx,
      # setMemTokenInsts, localReadDoCnt*, ...), the pack/packPre dicts
      # and the tensorParameters dicts as a side-effect of codegen.
      # Because only one body executes at runtime but all are emitted
      # back-to-back, we must checkpoint this state before the first
      # body and restore it before every subsequent body, otherwise the
      # later bodies are generated from a corrupted starting state
      # (e.g. wrong LDS swap buffer / local-read offsets) and produce
      # garbage at runtime.
      stateSnap   = deepcopy(self.states.__dict__)
      packSnap    = deepcopy(pack)
      packPreSnap = deepcopy(packPre)
      tPASnap     = deepcopy(tensorParametersA)
      tPBSnap     = deepcopy(tensorParametersB)

      def _restoreNtabState():
        # pack / packPre are lists of Module objects; tensorParameters* are dicts.
        # Rebuild contents in-place so references held by callers remain valid.
        # Also preserve aliases that existed before the NTAB snapshot. Codegen
        # often assumes kernel is self.states.kernel and mutates that shared
        # metadata in-place. If another restored metadata object must remain
        # aliased with an outer active object, explicitly rebind it here as well.
        self.states.__dict__.clear()
        self.states.__dict__.update(deepcopy(stateSnap))
        self.states.kernel = kernel
        pack[:]    = deepcopy(packSnap)
        packPre[:] = deepcopy(packPreSnap)
        tensorParametersA.clear(); tensorParametersA.update(deepcopy(tPASnap))
        tensorParametersB.clear(); tensorParametersB.update(deepcopy(tPBSnap))

      for idx, (nta, ntb) in enumerate(ntCombos):
        if idx > 0:
          _restoreNtabState()
        module.add(ntLabels[idx])
        tensorParametersA["NonTemporal"] = nta
        tensorParametersB["NonTemporal"] = ntb
        if hasTH:
          tensorParametersA["TemporalHint"] = 1 if nta else 0
          tensorParametersB["TemporalHint"] = 1 if ntb else 0
        _kernelBody(pack, packPre, nta, ntb)
        # All paths but the last one need to skip the rest. Use long
        # branches everywhere because each kernelBody can easily exceed
        # the +/-128KB reach of a short s_branch.
        if idx < len(ntCombos) - 1:
          with self.allocTmpSgpr(3) as tmpSgprInfo:
            module.add(SLongBranchPositive(ntLabelDone, tmpSgprInfo,
                                           comment="long jump to NTAB done"))

      module.add(ntLabelDone)

      tensorParametersA["NonTemporal"] = originalNta
      tensorParametersB["NonTemporal"] = originalNtb
      if hasTH:
        tensorParametersA["TemporalHint"] = originalThA
        tensorParametersB["TemporalHint"] = originalThB

    if kernel["ExpertSchedulingMode"] > 0:
      module.add(SSetRegIMM32B32(dst=HWRegContainer(reg="26", value=[0,2]), src=0x0, comment="enable hardware dependency checking"))
    if kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["_ScheduleIterAlg"] == 0 and kernel["PrefetchGlobalRead"] == 2:
      module.add(SSetRegIMM32B32(dst=HWRegContainer(reg="26", value=[0,2]), src=0x0, comment="disable expert scheduling mode = 0"))
    module.addComment1("Before NLL: Check VGPR.checkin for INT8 LW")

    # swap local write, read again before noLoadLoop if PrefetchGlobalRead and DirectToLds is enabled
    # In DirectToLds enabled case, local write address is necessary for prefetch global read (for m0).
    # However, even exit with DirectToLds will not pass with this code (limitation).
    if kernel["PrefetchGlobalRead"] and kernel["ExpandPointerSwap"]:
      # local write for next iter, used to have local writes here
      if(kernel["DirectToLdsA"]):
        module.addComment1("local write swap offsets a")
        module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA))
      if ("MX" in tensorParametersA) and (kernel["DirectToLdsMXSA"]):
        module.addComment1("local write swap offsets mxsa")
        module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersA["MX"]))
      if ("MX" in tensorParametersB) and (kernel["DirectToLdsMXSB"]):
        module.addComment1("local write swap offsets mxsb")
        module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB["MX"]))
      if(kernel["DirectToLdsB"]):
        module.addComment1("local write swap offsets b")
        module.add(self.localWriteSwapOffsets(kernel, expand, tensorParametersB))
      # swap ldsDirectToLDSTokenIdx
      self.states.ldsDirectToLDSTokenIdx = \
          self._nextLdsToken(self.states.ldsDirectToLDSTokenIdx)

    # RAP owns every resident k-tile in the loop shell, so the drain sections would
    # recompute the last two into the same accumulators. See rapUnrolledLoopCopies.
    # That is why derivation turns SuppressNoLoadLoop on for RAP, which is what
    # keeps the NGLL and NLL below from being emitted.
    rapOwnsWholeRange = kernel["ReuseAcrossPersistent"]
    if rapOwnsWholeRange:
      # The last body copy reads one k-tile ahead, as every copy does, but there is
      # no k-tile after it: the resident operand and its scales are dropped by
      # rapResidentBufferIdx, while the other operand's reads are issued and never
      # consumed. Drain them here, because its Valu block goes back to the pool
      # below and the store writes those registers --
      # a load still in flight would land on top of store data. The backend cannot
      # be relied on for this: the store's use is a physical-register reuse, not a
      # value dependence.
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, -1, 0,
                            "RAP: drain the last copy's unused lookahead local reads"))
      # PAP's next-tile prefetch used to live in the NLL, which RAP no longer emits.
      # Its window is "after the last k-tile's compute", which is exactly here. The
      # wait and sync mirror what noLoadLoop did for it, so skipBarrier holds.
      if self.isPrefetchAcrossPersistentEnabled(kernel):
        module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1,
                              "RAP: wait for tensor loads before the next-tile prefetch"))
        module.add(self._syncThreads(kernel, "RAP: sync before next-tile prefetch"))
        module.add(self.prefetchAcrossPersistent(kernel, tensorParametersA, tensorParametersB,
                                                 skipBarrier=True))
      # The NLL used to define this, after the prefetch, and the loop body branches
      # to it to skip that prefetch on its last iteration. Keep that order.
      module.add(Label(self.rapLabel("PrefetchGlobalLastIterEnd"), ""))

    def a2aNextSegmentAfterFirstCopy():
      # The first copy's early exit lands here; the next segment resumes in the second copy.
      return self.a2aNextSegment(kernel, tensorParametersA, tensorParametersB, stepBack=True,
                                 targetLabel=self.a2aSecondCopyLabel(kernel))

    for remainPgr in range(kernel["PrefetchGlobalRead"]-1, 0, -1) \
        if not kernel["SuppressNoLoadLoop"] else []:
      # NGLL code generation for PGR>=2
      NGLLindex = 0
      NGLLnum = 2 if needSecondNGLL else 1
      if needSecondNGLL:
        # generate extra NGLL for second GR buffer
        module.add(self.noLoadLoop(kernel, tensorParametersA, tensorParametersB, isOptNLL=False, isNGLL=True, pack=pack, packPre=packPre, \
                                   NLLindex=NGLLindex, NLLnum=NGLLnum, remainPgr=remainPgr))
        module.add(loopLabelToNoGRloopAfterABLoop)
        module.add(a2aNextSegmentAfterFirstCopy())
        if kernel["ExpertSchedulingMode"] > 0:
          module.add(SSetRegIMM32B32(dst=HWRegContainer(reg="26", value=[0,2]), src=0x0, comment="enable hardware dependency checking"))
        NGLLindex += 1
      elif isULSGRO and not isULSGROForNGLL and remainPgr == kernel["PrefetchGlobalRead"]-1:
        # generate loopLabelToNoGRloopAfterABLoop at first iteration of remainPgr
        # This is to jump to the same NGLL from even and odd main loop
        module.add(loopLabelToNoGRloopAfterABLoop)
        module.add(a2aNextSegmentAfterFirstCopy())
      module.add(self.noLoadLoop(kernel, tensorParametersA, tensorParametersB, isOptNLL=False, isNGLL=True, pack=pack, packPre=packPre, \
                                 NLLindex=NGLLindex, NLLnum=NGLLnum, remainPgr=remainPgr))

    # This "NoLoad" loop is a copy of the unroll loop but with global loads + LDS writes removed
    # doShadowInit is required since this pushes up the store SRD initialization before the NLL
    # OptNLL only allowed for single summation index  - for multiple summation we (currently)
    # execute the NLL inside each unroll iteration not just once at the end.
    if kernel["PrefetchGlobalRead"]:
      if not kernel["SuppressNoLoadLoop"]:
        if self.states.tailloopInNll:
          # deepCopy packCode for tailloopInNll
          backupPack = deepcopy(pack)
          backupPackPre = deepcopy(packPre)
        NeedNLLOddEven  = isDTV # need odd+even NLL for 2 buffers (PGR1/2)
        NLLnum = 2 if NeedNLLOddEven else 1
        gsuComponent = Component.GSU.find(self)
        module.add(gsuComponent.noLoadLoop(self, kernel, tensorParametersA, tensorParametersB, pack, packPre))
        for NLLindex in range(0, NLLnum):
          self.saveLocalPointers(kernel, tensorParametersA, tensorParametersB)
          # copy pack
          if NLLindex == NLLnum - 1 or (self.states.packDTVA or self.states.packDTVB or self.states.convDTVA or self.states.convDTVB):
            # last NLL or  pack DTV case, no deep copy for pack
            # pack code for local prefetch is generated in noLoadLoopBody and used for DTV even
            deepCopyPack = pack
            deepCopyPackPre = packPre
          else:
            # deepCopy packCode for OptNLL noLoadLoop
            deepCopyPack = deepcopy(pack)
            deepCopyPackPre = deepcopy(packPre)
          module.add(self.noLoadLoop(kernel, tensorParametersA, tensorParametersB, isOptNLL=False, isNGLL=False, pack=deepCopyPack, packPre=deepCopyPackPre, \
                                     NLLindex=NLLindex, NLLnum=NLLnum, useTailloopInNll=self.states.tailloopInNll))
          self.restoreLocalPointers(kernel, tensorParametersA, tensorParametersB)

        if self.states.tailloopInNll:
          # tailloopInNll case, generate another set of NoLoadLoop for tailloopInNll not applicable case
          # restore backup for pack code
          pack = backupPack
          packPre = backupPackPre
          for NLLindex in range(0, NLLnum):
            self.saveLocalPointers(kernel, tensorParametersA, tensorParametersB)
            # copy pack
            if NLLindex == NLLnum - 1 or (self.states.packDTVA or self.states.packDTVB or self.states.convDTVA or self.states.convDTVB):
              # last NLL or  pack DTV case, no deep copy for pack
              # pack code for local prefetch is generated in noLoadLoopBody and used for DTV even
              deepCopyPack = pack
              deepCopyPackPre = packPre
            else:
              # deepCopy packCode for OptNLL noLoadLoop
              deepCopyPack = deepcopy(pack)
              deepCopyPackPre = deepcopy(packPre)
            module.add(self.noLoadLoop(kernel, tensorParametersA, tensorParametersB, isOptNLL=False, isNGLL=False, pack=deepCopyPack, packPre=deepCopyPackPre, NLLindex=NLLindex, NLLnum=NLLnum))
            self.restoreLocalPointers(kernel, tensorParametersA, tensorParametersB)
    return pack

  ##############################################################################
  # MXScaleVgprInterleave
  # v_wmma_scale costs one cycle when its two scale VGPRs share a VGPR bank (index % 8).
  # Every MXSA scale of a buffer meets every MXSB scale of the buffers it pairs with, so the
  # interleaved layout puts paired MXSA and MXSB scales on disjoint banks. Each scale
  # block is cut into pieces (the whole block when a side's blocks are one size of up to 4
  # VGPRs, else 4-VGPR or local-read sized pieces that divide every block of the side; the
  # last block of a ragged ring is shorter); piece k > 0 of block vgprValuMXS<tc>_X<bi>_I<iui>
  # is addressed through vgprValuMXS<tc>_X<bi>_I<iui>_P<k> (see remapMXScaleInterleave). Both
  # BASE symbols point at the start of the shared region, so every block/piece offset is
  # relative to that start.
  ##############################################################################
  def _alignMXSB(self, kernel, idx):
    """Where the MXSB valu block starts when the MXSA part ends at idx."""
    # TODO: alignment hack, figure out a better solution
    if(self.states.archCaps["VgprBank"]):
      residual = (idx % 4)
      if (residual % 2) == 0:
        # if 2-aligned bank(bank0 and bank2), move to bank1 or bank3.
        idx += 1
      if kernel["ISA"][:2] == (12, 5):
        idx = ((idx+1)//2)*2
    else:
      idx = ((idx+1)//2)*2
    return idx

  def _layoutMXScaleVgprs(self, kernel, vgprIdx, papEnabled, regionLen=None):
    """Lay out the MX scale VGPRs from vgprIdx and return where the accumulators start.

    regionLen None is the default layout, an MXSA and an MXSB valu block. Otherwise the MXSA valu
    block is the regionLen-VGPR region MXScaleVgprInterleave shares with MXSB, whose valu block is
    empty. It only assigns states, so one layout can be tried and then replaced by another."""
    interleaved = regionLen is not None
    numValuMXSA = regionLen if interleaved else self.states.mxsa.numVgprValu
    numValuMXSB = 0 if interleaved else self.states.mxsb.numVgprValu

    if kernel["ProblemType"]["MXBlockA"]:
      self.states.mxsa.startVgprValu = vgprIdx
      vgprIdx += numValuMXSA
      numVgprValuPackMXSA = 0
      if not kernel["UnrollMajorLDSMXSA"]:
        self.states.mxsa.startVgprValuPack = vgprIdx
        if self.states.lrvwTileMXSA > 1:
          numVgprValuPackMXSA = ceil(kernel["VectorWidthMXSA"] / self.states.bpr) * kernel["MIWaveTileMXSA"] // kernel["VectorWidthMXSA"] * kernel["InnerUnroll"] * numVgprBufferFor(self.states, "MXSA") * kernel["MIInputPerThreadMXSA"]
          if self.states.packDTVA:
            # pack DTV case, double the number
            numVgprValuPackMXSA *= 2
        else:
          numVgprValuPackMXSA = self.states.mxsa.numVgprValuPerBlock * kernel["InnerUnroll"] * self.states.numVgprBufferPackMXSA * int(4 - 1)
      vgprIdx += numVgprValuPackMXSA
      self.states.mxsa.startVgprG2L = None
      if not kernel["DirectToLdsMXSA"] or self.do["KeepDirectToLdsAlloc"]:
        # DirectToVgpr + pack or input conversion case, overlap G2L and ValuPack
        if self.states.packDTVA and not papEnabled:
          self.states.mxsa.startVgprG2L = self.states.mxsa.startVgprValuPack
        elif self.states.convDTVA and not papEnabled:
          self.states.mxsa.startVgprG2L = self.states.mxsa.startVgprValu
        # if PGR = True, PAP could be possibly enabled, we move G2LA later to prevent it from being reclaimed
        # otherwise, put G2L here since it can overlap valu
        if (not kernel["PrefetchGlobalRead"]) and not papEnabled: # g2l can overlap valu
          self.states.mxsa.startVgprG2L = self.states.mxsa.startVgprValu
          vgprIdx = self.states.mxsa.startVgprValu  \
              + max(numValuMXSA + numVgprValuPackMXSA, self.states.mxsa.numVgprG2LAllocated)

    if kernel["ProblemType"]["MXBlockB"]:
      if not interleaved:
        vgprIdx = self._alignMXSB(kernel, vgprIdx)

      self.states.mxsb.startVgprValu = vgprIdx
      vgprIdx += numValuMXSB
      numVgprValuPackMXSB = 0
      if not kernel["UnrollMajorLDSMXSB"]:
        self.states.mxsb.startVgprValuPack = vgprIdx
        if self.states.lrvwTileMXSB > 1:
          numVgprValuPackMXSB = ceil(kernel["VectorWidthMXSB"] / self.states.bpr) * kernel["MIWaveTileMXSB"] // kernel["VectorWidthMXSB"] * kernel["InnerUnroll"] * numVgprBufferFor(self.states, "MXSB") * kernel["MIInputPerThreadMXSB"]
          if self.states.packDTVB:
            # pack DTV case, double the number
            numVgprValuPackMXSB *= 2
        else:
          numVgprValuPackMXSB = self.states.mxsb.numVgprValuPerBlock * kernel["InnerUnroll"] * self.states.numVgprBufferPackMXSB * int(4 - 1)
      vgprIdx += numVgprValuPackMXSB
      self.states.mxsb.startVgprG2L = None
      if not kernel["DirectToLdsMXSB"] or self.do["KeepDirectToLdsAlloc"]:
        # DirectToVgpr + pack or input conversion case, overlap G2L and ValuPack
        if self.states.packDTVB and not papEnabled:
          self.states.mxsb.startVgprG2L = self.states.mxsb.startVgprValuPack
        elif self.states.convDTVB and not papEnabled:
          self.states.mxsb.startVgprG2L = self.states.mxsb.startVgprValu
        # if PGR = True, PAP could be possibly enabled, we move G2LA later to prevent it from being reclaimed
        # otherwise, put G2L here since it can overlap valu
        if (not kernel["PrefetchGlobalRead"]) and not papEnabled: # g2l can overlap valu
          self.states.mxsb.startVgprG2L = self.states.mxsb.startVgprValu
          vgprIdx = self.states.mxsb.startVgprValu  \
              + max(numValuMXSB + numVgprValuPackMXSB, self.states.mxsb.numVgprG2LAllocated)
      if interleaved:
        # MXSB scales live in the shared region; its BASE symbol shares the MXSA start.
        self.states.mxsb.startVgprValu = self.states.mxsa.startVgprValu

    if kernel["ProblemType"]["MXBlockA"] and not papEnabled:
      if self.states.mxsa.startVgprG2L is None and self.states.mxsa.numVgprG2LAllocated > 0:
        # TODO: alignment hack, figure out a better solution
        vgprIdx = ((vgprIdx+1)//2)*2
        self.states.mxsa.startVgprG2L = vgprIdx;
        if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
          vgprIdx += self.states.mxsa.numVgprG2LAllocated * 2
        else:
          vgprIdx += self.states.mxsa.numVgprG2LAllocated

    if kernel["ProblemType"]["MXBlockB"] and not papEnabled:
      if self.states.mxsb.startVgprG2L is None and self.states.mxsb.numVgprG2LAllocated > 0:
        # TODO: alignment hack, figure out a better solution
        vgprIdx = ((vgprIdx+1)//2)*2
        self.states.mxsb.startVgprG2L = vgprIdx;
        if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
          vgprIdx += self.states.mxsb.numVgprG2LAllocated * 2
        else:
          vgprIdx += self.states.mxsb.numVgprG2LAllocated

    vgprIdx = (vgprIdx+1)//2*2
    self.states.lastValuMXSAB = vgprIdx
    return vgprIdx

  def _mxsInterleaveRegion(self, kernel, tPMXSA, tPMXSB, vgprIdx, papEnabled, accStart=None):
    """(plan, regionLen, reason): the interleave plan and the length of the region it takes from
    vgprIdx, or (None, 0, reason) when the kernel keeps the default layout.

    The region is the default MXSA + MXSB valu span whenever the conflict-free layout fits it, so
    the kernel's VGPR count does not grow. A longer one is taken when it is free -- when it does
    not move the accumulators, which accStart reports -- and otherwise only with the solution
    parameter MXScaleVgprInterleaveExtraVgpr; without it such a kernel keeps the default layout.
    Callers that pass no accStart cannot weigh that, and fall back to the layout with the fewest
    bank conflicts that fits (_mxsBudgetPlan)."""
    plan, reason = self._mxsInterleavePlan(kernel, tPMXSA, tPMXSB)
    if plan is None:
      return None, 0, reason
    mxsa, mxsb = self.states.mxsa, self.states.mxsb
    mxsbStart = self._alignMXSB(kernel, vgprIdx + mxsa.numVgprValu)
    defaultLen = mxsbStart + mxsb.numVgprValu - vgprIdx
    needed = sum(g["span"] for g in plan["groups"])
    stacked = plan
    if needed > defaultLen:
      # Stacked groups do not fit the default span: let the groups share their padding holes
      # (same bank-conflict freedom). Layouts that already fit are left as they are.
      shared, _ = self._mxsInterleavePlan(kernel, tPMXSA, tPMXSB, shareGroups=True)
      if shared is not None and sum(g["span"] for g in shared["groups"]) < needed:
        plan, needed = shared, sum(g["span"] for g in shared["groups"])
    allowExtraVgpr = bool(kernel["MXScaleVgprInterleaveExtraVgpr"])
    # accStart gives the accumulator start for a region of the given length, or the default at None.
    if needed > defaultLen and accStart is not None:
      start, longerStart = accStart(None), accStart(needed)
      if longerStart == start:
        allowExtraVgpr = True
      elif not allowExtraVgpr:
        return None, 0, ("the layout needs %u VGPRs, more than the default's %u, and would move "
                         "the accumulators from v%u to v%u" % (needed, defaultLen, start, longerStart))
    if needed > defaultLen and not allowExtraVgpr:
      plan = self._mxsBudgetPlan(kernel, stacked, defaultLen, mxsbStart - vgprIdx)
      needed = sum(g["span"] for g in plan["groups"])
    regionLen = max(needed, defaultLen)
    if (not kernel["PrefetchGlobalRead"]) and not papEnabled:
      # The default layout overlaps the MXSA G2L with its valu block; the shared region cannot
      # (it also holds the MXSB scales), which would grow the VGPR count.
      return None, 0, "the MXSA G2L cannot overlap the shared region"
    if vgprIdx + regionLen > 256:
      return None, 0, "the region would pass v255 (%u VGPRs)" % regionLen
    before, pairs = self._mxsLayoutConflicts(stacked, mxsbStart - vgprIdx)
    after = plan.get("conflicts", 0)
    print2("MXScaleVgprInterleave applied: scale bank conflicts %u -> %u of %u MXSA x MXSB scale pairs "
           "(%.1f%% -> %.1f%%), region %u VGPRs (default layout %u): %s"
           % (before, after, pairs, 100.0 * before / max(pairs, 1), 100.0 * after / max(pairs, 1),
              regionLen, defaultLen, self.states.kernelName))
    return plan, regionLen, None

  def _mxsDefaultBlocks(self, kernel, tc):
    """(bi, iui) -> offset of vgprValuMXS<tc>_X<bi>_I<iui> in the default layout, mirroring
    the RegSet loops of macroAndSet (aliased buffers share an offset)."""
    side = self.states.mxsa if tc == "A" else self.states.mxsb
    # The ring depth is per operand under the loop model, and MXSA and MXSB need not share one:
    # the shared scaffold count is only the fallback macroAndSet's valuBufferCount also takes.
    numBi = numVgprBufferFor(self.states, "MXS%s" % tc)
    resetPerBuffer = getattr(self.states, "lrvwTileMXS%s" % tc) > 1 and not kernel["UnrollMajorLDS%s" % tc]
    blocks, ri = {}, 0
    for bi in range(numBi):
      for iui in range(kernel["InnerUnroll"]):
        blocks[(bi, iui)] = ri
        ri += side.numVgprValuPerBlock
      if resetPerBuffer:
        ri = 0
    return blocks

  def _mxsInterleavePlan(self, kernel, tPMXSA, tPMXSB, shareGroups=False):
    """Group-local MXScaleVgprInterleave layout, or (None, reason) when it does not apply.

    The scales a WMMA reads come from the same (bi, iui) block pair, so blocks are grouped by
    pairing and each group is packed first-fit with its MXSA and MXSB pieces on disjoint banks.
    The groups are placed in the region later (placeMXScaleInterleave).

    shareGroups: only the MXSA and MXSB scales of one group are read by the same WMMA, so
    different groups need no bank separation from each other. Instead of stacking the groups,
    pack them into one shared set of VGPRs, trying for each group the free first-fit and the two
    bank splits (MXSA on banks 0-3 / MXSB on 4-7 and the reverse), and keeping the one that ends
    lowest. A group can then fill the bank-padding holes the others leave. The result is a single
    merged group; it is never longer than the stacked layout."""
    pt = kernel["ProblemType"]
    mxsa, mxsb = self.states.mxsa, self.states.mxsb
    if not (pt["MXBlockA"] and pt["MXBlockB"]):
      return None, "needs MX scales for A and B"
    if not (mxsa.numVgprValu and mxsb.numVgprValu):
      return None, "needs scale VGPRs for A and B"
    if kernel["ReuseAcrossPersistent"]:
      return None, "ReuseAcrossPersistent keeps MXSA as a resident prefix"
    if kernel["UseSubtileImpl"]:
      return None, "UseSubtileImpl allocates and finishes its scale VGPRs separately"
    if any(kernel["DirectToVgpr%s" % tc] for tc in ("A", "B", "MXSA", "MXSB")):
      return None, "DirectToVgpr is not supported"
    blocks = {"A": self._mxsDefaultBlocks(kernel, "A"), "B": self._mxsDefaultBlocks(kernel, "B")}
    # offset -> VGPRs of each distinct block. A ragged ring's last buffer is shorter than the
    # block the writer addresses: the side holds numVgprValu in all, so a block ends there.
    sizes = {tc: {off: min(side.numVgprValuPerBlock, side.numVgprValu - off)
                  for off in set(blocks[tc].values())}
             for tc, side in (("A", mxsa), ("B", mxsb))}
    for tc, side in (("A", mxsa), ("B", mxsb)):
      if min(sizes[tc].values()) <= 0:
        return None, "an MXS%s block starts past the %u VGPRs the side holds" % (tc, side.numVgprValu)
    piece = {}
    for tc, tP in (("A", tPMXSA), ("B", tPMXSB)):
      widths = sorted(set(sizes[tc].values()))
      lrWidth = max(1, int(ceil(tP["localReadInstruction"].blockWidth)))
      if widths[-1] <= 4 and len(widths) == 1:
        piece[tc] = widths[0]
      elif all(width % 4 == 0 for width in widths):
        piece[tc] = 4
      elif lrWidth <= 4 and all(width % lrWidth == 0 for width in widths):
        piece[tc] = lrWidth
      else:
        return None, "MXS%s block of %s VGPRs cannot be split into local-read pieces" % (
          tc, "/".join(map(str, widths)))
      if lrWidth > piece[tc] or piece[tc] % lrWidth:
        return None, "MXS%s local read (%u VGPRs) does not fit a %u-VGPR piece" % (tc, lrWidth, piece[tc])

    # The block pairs whose scales meet in one WMMA, only ever of the same inner-unroll index.
    # Without the loop model a side's buffers are its local-read stages, and sides with the same
    # buffers rotate together, so buffer bi meets buffer bi. The loop model also splits a ring by
    # free tile within one K step (MXSB's second buffer holds other N tiles than its first), and
    # gives each side its own ring depth, so there every buffer meets every buffer of the other
    # side. Every block meets one, so each reaches a group (else its symbol is never emitted).
    keys = {tc: sorted(blocks[tc]) for tc in ("A", "B")}
    if keys["A"] == keys["B"] and not kernel.get("UseLoopModel", False):
      meets = [(key, key) for key in keys["A"]]
    else:
      meets = [(ka, kb) for ka in keys["A"] for kb in keys["B"] if ka[1] == kb[1]]

    # Pairing components over the distinct blocks (aliased buffers share a block).
    parent = {}
    def find(x):
      while parent.setdefault(x, x) != x:
        x = parent[x]
      return x
    for ka, kb in meets:
      parent[find(("A", blocks["A"][ka]))] = find(("B", blocks["B"][kb]))
    groups, groupOf = [], {}
    for ka, kb in meets:
      root = find(("A", blocks["A"][ka]))
      if root not in groupOf:
        groupOf[root] = len(groups)
        groups.append({"A": [], "B": []})
      grp = groups[groupOf[root]]
      for tc, key in (("A", ka), ("B", kb)):
        if blocks[tc][key] not in grp[tc]:
          grp[tc].append(blocks[tc][key])

    # The B-slot scale of the WMMA (MXSA when SourceSwap swaps the sources) is also kept out
    # of the low 8 VGPRs of the WMMA's own C/D where the region allows it (placement step).
    slotTc = "A" if kernel["SourceSwap"] else "B"

    def pack(grp, used, allowed):
      """First-fit the pieces of grp into `used` (updated); each side keeps to the banks in
      `allowed` (None = any). Returns cells, or None when no slot exists."""
      lists = {tc: [(tc, off, k) for off in grp[tc] for k in range(sizes[tc][off] // piece[tc])]
               for tc in ("A", "B")}
      order = []
      for i in range(max(len(lists["A"]), len(lists["B"]))):
        order += [lst[i] for lst in (lists["A"], lists["B"]) if i < len(lst)]
      banks, cells = {"A": set(), "B": set()}, {}
      for pc in order:
        tc = pc[0]
        size = piece[tc]
        other = banks["B" if tc == "A" else "A"]
        step = 2 if size >= 2 else 1
        p = 0
        while any(c in used for c in range(p, p + size)) or {c % 8 for c in range(p, p + size)} & other \
              or (allowed is not None and not {c % 8 for c in range(p, p + size)} <= allowed[tc]):
          p += step
          if p >= 4096:
            assert allowed is not None, "MXScaleVgprInterleave: no bank-disjoint slot"
            return None
        used.update(range(p, p + size))
        banks[tc].update(c % 8 for c in range(p, p + size))
        cells[pc] = p
      return cells

    def finish(grp, cells, used):
      grp["cells"] = cells
      grp["span"] = (max(used) + 2) // 2 * 2  # groups start on even VGPRs
      grp["slot"] = sorted(c for pc, p in cells.items() if pc[0] == slotTc for c in range(p, p + piece[slotTc]))

    if shareGroups and len(groups) > 1:
      low, high = set(range(4)), set(range(4, 8))
      splits = (None, {"A": low, "B": high}, {"A": high, "B": low})
      shared, used = {"A": [], "B": [], "cells": {}}, set()
      for grp in groups:
        best = None
        for allowed in splits:
          trial = set(used)
          cells = pack(grp, trial, allowed)
          if cells is not None and (best is None or max(trial) < max(best[1])):
            best = (cells, trial)
        used = best[1]
        shared["cells"].update(best[0])
        for tc in ("A", "B"):
          shared[tc] += grp[tc]
      finish(shared, shared.pop("cells"), used)
      groups = [shared]
    elif kernel.get("UseLoopModel", False):
      # The loop model's rings make groups that the one free first fit cannot fit in the default
      # span. Trying every bank split finds the tightest; it is not taken off this path, where
      # the kernels are already laid out by the first fit.
      for grp in groups:
        lists = {tc: [(tc, off, k) for off in grp[tc] for k in range(sizes[tc][off] // piece[tc])]
                 for tc in ("A", "B")}
        cells, span = KernelWriter._mxsPackGroup(lists, piece)
        grp["cells"], grp["span"] = cells, span
        grp["slot"] = sorted(c for pc, p in cells.items() if pc[0] == slotTc
                             for c in range(p, p + piece[slotTc]))
    else:
      for grp in groups:
        used = set()
        finish(grp, pack(grp, used, None), used)
    return {"piece": piece, "blocks": blocks, "sizes": sizes, "groups": groups}, None

  def _mxsLayoutConflicts(self, stacked, bBase, pos=None):
    """(conflicts, pairs) of a layout of the planned MXS pieces: the default layout (MXSA from 0,
    MXSB from bBase) when pos is None, else pos {(tc, blockOff, k): offset}. `pairs` counts every
    (MXSA VGPR, MXSB VGPR) combination a pairing group's WMMAs read, `conflicts` those that share
    a bank (index % 8), so conflicts / pairs is the share of v_wmma_scale that pay the extra cycle."""
    piece = stacked["piece"]
    numPieces = {"A": self.states.mxsa.numVgprValuPerBlock // piece["A"],
                 "B": self.states.mxsb.numVgprValuPerBlock // piece["B"]}
    conflicts = pairs = 0
    for grp in stacked["groups"]:
      count = {"A": [0] * 8, "B": [0] * 8}
      for tc in ("A", "B"):
        for off in grp[tc]:
          for k in range(numPieces[tc]):
            p = (0 if tc == "A" else bBase) + off + k * piece[tc] if pos is None else pos[(tc, off, k)]
            for c in range(p, p + piece[tc]):
              count[tc][c % 8] += 1
      conflicts += sum(a * b for a, b in zip(count["A"], count["B"]))
      pairs += sum(count["A"]) * sum(count["B"])
    return conflicts, pairs

  def _mxsBudgetPlan(self, kernel, stacked, budget, bBase, trace=None):
    """Fewest-bank-conflict layout of the planned MXS pieces inside [0, budget), as one group.

    A v_wmma_scale pays a cycle when its MXSA and MXSB scale VGPRs share a bank (index % 8), and
    every MXSA scale of a pairing group meets every MXSB scale of that group, so the cost is, per
    group, the sum over banks of (#MXSA VGPRs on the bank) * (#MXSB VGPRs on the bank). It starts
    from the default layout (MXSB from bBase, so never worse than keeping the default layout) and
    from a greedy placement, then relocates and swaps pieces while that lowers the cost.
    `stacked` supplies the pieces and the pairing groups; the result has a "conflicts" total.
    `trace`, when a list, receives ("start"|"move"|"swap"|"end", ...) events for documentation/debugging."""
    piece, blocks, pairing = stacked["piece"], stacked["blocks"], stacked["groups"]
    numPieces = {"A": self.states.mxsa.numVgprValuPerBlock // piece["A"],
                 "B": self.states.mxsb.numVgprValuPerBlock // piece["B"]}
    groupOf, keys = {}, []
    for gi, grp in enumerate(pairing):
      for tc in ("A", "B"):
        for off in grp[tc]:
          for k in range(numPieces[tc]):
            groupOf[(tc, off, k)] = gi
            keys.append((tc, off, k))
    keys.sort()

    def groupCost(count):
      return sum(a * b for a, b in zip(count["A"], count["B"]))

    def evaluate(pos):
      count = [{"A": [0] * 8, "B": [0] * 8} for _ in pairing]
      for key, p in pos.items():
        for c in range(p, p + piece[key[0]]):
          count[groupOf[key]][key[0]][c % 8] += 1
      return count

    def climb(pos):
      count = evaluate(pos)
      cost = [groupCost(c) for c in count]
      occupied = {c for key, p in pos.items() for c in range(p, p + piece[key[0]])}
      def bump(key, p, sign):
        for c in range(p, p + piece[key[0]]):
          count[groupOf[key]][key[0]][c % 8] += sign
      for _ in range(32):
        improved = False
        for key in keys:
          if key not in pos:
            continue
          size, gi, cur = piece[key[0]], groupOf[key], pos[key]
          own = set(range(cur, cur + size))
          bump(key, cur, -1)
          bestP, bestCost = cur, None
          for p in range(0, budget - size + 1, 2 if size >= 2 else 1):
            cells = set(range(p, p + size))
            if p != cur and (cells & (occupied - own)):
              continue
            bump(key, p, 1)
            cst = groupCost(count[gi])
            bump(key, p, -1)
            if bestCost is None or cst < bestCost:
              bestP, bestCost = p, cst
          if bestCost is not None and bestCost < cost[gi]:
            occupied -= own
            occupied |= set(range(bestP, bestP + size))
            pos[key] = bestP
            cost[gi] = bestCost
            improved = True
            if trace is not None:
              trace.append(("move", key, cur, bestP, sum(cost)))
          bump(key, pos[key], 1)
        # swap two pieces of the same size (a fully packed region has no free cell to move into)
        for i, k1 in enumerate(keys):
          for k2 in keys[i + 1:]:
            if k1 not in pos or k2 not in pos or piece[k1[0]] != piece[k2[0]] or pos[k1] == pos[k2]:
              continue
            if groupOf[k1] == groupOf[k2] and k1[0] == k2[0]:
              continue  # exchanging two scales of one side of one group changes nothing
            g1, g2 = groupOf[k1], groupOf[k2]
            before = cost[g1] + (cost[g2] if g2 != g1 else 0)
            bump(k1, pos[k1], -1); bump(k2, pos[k2], -1)
            bump(k1, pos[k2], 1); bump(k2, pos[k1], 1)
            after = groupCost(count[g1]) + (groupCost(count[g2]) if g2 != g1 else 0)
            if after < before:
              pos[k1], pos[k2] = pos[k2], pos[k1]
              cost[g1] = groupCost(count[g1]); cost[g2] = groupCost(count[g2])
              improved = True
              if trace is not None:
                trace.append(("swap", k1, k2, sum(cost)))
            else:
              bump(k1, pos[k2], -1); bump(k2, pos[k1], -1)
              bump(k1, pos[k1], 1); bump(k2, pos[k2], 1)
        if not improved:
          break
      return sum(cost), pos

    # Start 1: the default layout.
    starts = [{key: (0 if key[0] == "A" else bBase) + key[1] + key[2] * piece[key[0]] for key in keys}]
    # Start 2: greedy, biggest pieces first, each at the lowest slot adding the fewest conflicts.
    greedy, occupied = {}, set()
    count = [{"A": [0] * 8, "B": [0] * 8} for _ in pairing]
    for key in sorted(keys, key=lambda kk: (-piece[kk[0]], kk)):
      size, gi = piece[key[0]], groupOf[key]
      best = None
      for p in range(0, budget - size + 1, 2 if size >= 2 else 1):
        if any(c in occupied for c in range(p, p + size)):
          continue
        other = count[gi]["B" if key[0] == "A" else "A"]
        add = sum(other[c % 8] for c in range(p, p + size))
        if best is None or add < best[0]:
          best = (add, p)
      if best is None:
        greedy = None
        break
      p = best[1]
      greedy[key] = p
      occupied.update(range(p, p + size))
      for c in range(p, p + size):
        count[gi][key[0]][c % 8] += 1
    if greedy is not None:
      starts.append(greedy)

    results = []
    for name, st in zip(("default", "greedy"), starts):
      if trace is not None:
        trace.append(("start", name, dict(st), self._mxsLayoutConflicts(stacked, bBase, st)[0]))
      results.append(climb(dict(st)))
      if trace is not None:
        trace.append(("end", name, dict(results[-1][1]), results[-1][0]))
    conflicts, pos = min(results, key=lambda r: r[0])
    slotTc = "A" if kernel["SourceSwap"] else "B"
    merged = {"A": [off for grp in pairing for off in grp["A"]], "B": [off for grp in pairing for off in grp["B"]],
              "cells": pos, "span": max(p + piece[key[0]] for key, p in pos.items()),
              "slot": sorted(c for key, p in pos.items() if key[0] == slotTc for c in range(p, p + piece[slotTc]))}
    return {"piece": piece, "blocks": blocks, "sizes": stacked["sizes"], "groups": [merged],
            "conflicts": conflicts}

  @staticmethod
  def _mxsPackGroup(lists, piece):
    """(cells, span) of one group: every piece of `lists` at a start, MXSA and MXSB on disjoint
    banks, in as few VGPRs as that allows.

    A VGPR has one bank, so sides kept to disjoint banks can never share a register and pack
    independently. Every split of the eight banks is tried and the tightest kept, the first found
    on a tie."""
    best = None
    for mask in range(1, 255):
      sideBanks = {"A": {b for b in range(8) if mask >> b & 1}}
      sideBanks["B"] = set(range(8)) - sideBanks["A"]
      starts = {tc: KernelWriter._mxsPackSide(len(lists[tc]), piece[tc], sideBanks[tc]) for tc in ("A", "B")}
      if None in starts.values():
        continue
      top = max(p + piece[tc] - 1 for tc in ("A", "B") for p in starts[tc])
      if best is None or top < best[0]:
        best = (top, starts)
    assert best is not None, "MXScaleVgprInterleave: no bank-disjoint split"
    top, starts = best
    cells = {pc: p for tc in ("A", "B") for pc, p in zip(lists[tc], starts[tc])}
    return cells, (top + 2) // 2 * 2  # groups start on even VGPRs

  @staticmethod
  def _mxsPackSide(count, size, banks):
    """First-fit starts of `count` pieces of `size` VGPRs kept to `banks` (index % 8), or None
    when no start is. A piece of two or more VGPRs starts on an even VGPR."""
    step = 2 if size >= 2 else 1
    residues = [r for r in range(0, 8, step) if all((r + i) % 8 in banks for i in range(size))]
    if not residues:
      return None
    starts, nextFree, row = [], 0, 0
    while len(starts) < count:
      for r in residues:
        if len(starts) < count and row + r >= nextFree:
          starts.append(row + r)
          nextFree = row + r + size
      row += 8
    return starts

  def placeMXScaleInterleave(self, kernel, plan, regionStart, regionEnd, cStart):
    """Place the planned groups in [regionStart, regionEnd): each at the first even offset that
    keeps its B-slot scales clear of every accumulator's low 8 VGPRs (mod 256) without
    pushing the later groups past regionEnd; where none exists, keep the packed offset."""
    accStep = max(1, kernel["MatrixInstM"] * kernel["MatrixInstN"] // kernel["WavefrontSize"])
    accBases = {(cStart + accStep * j) % 256 for j in range(max(1, self.states.c.numVgprValu // accStep))}
    def clear(base, slot):
      return all(not (d <= (base + r) % 256 <= d + 7) for d in accBases for r in slot)
    offsets = {}
    nextBase = regionStart
    groups = plan["groups"]
    for gi, grp in enumerate(groups):
      lastFree = regionEnd - sum(g["span"] for g in groups[gi:])
      base = next((b for b in range(nextBase, max(nextBase, lastFree) + 1, 2) if clear(b, grp["slot"])), nextBase)
      for pc, p in grp["cells"].items():
        offsets[pc] = base + p - regionStart
      nextBase = base + grp["span"]
    assert nextBase <= regionEnd, "MXScaleVgprInterleave: region overflow"
    plan["offsets"] = offsets
    plan["regionLen"] = regionEnd - regionStart
    return nextBase

  def mxsInterleaveSets(self, tc):
    """[(symbol, offset from the shared BASE)] for every MXS<tc> block and piece."""
    plan = self.states.mxsInterleave
    out = []
    for (bi, iui), off in sorted(plan["blocks"][tc].items()):
      for (ptc, poff, k), rel in sorted(plan["offsets"].items()):
        if ptc == tc and poff == off:
          out.append(("vgprValuMXS%s_X%u_I%u%s" % (tc, bi, iui, "_P%u" % k if k else ""), rel))
    return out

  def remapMXScaleInterleave(self, module):
    """MXScaleVgprInterleave: point every MXS reference at the block and piece that now hold its
    register (vgprValuMXS*_X*_I*, _P<k> for piece k > 0). A reference must stay inside one piece.

    An offset is a position in the default layout, where a side's blocks sit back to back, so
    code may name a later block through an earlier one's symbol (X0_I0 + 4 for X1_I0). The
    interleave does not keep blocks adjacent, so such a reference is moved to the block the
    default layout puts it in, not read as a piece of its own."""
    plan = self.states.mxsInterleave
    sizes = plan["sizes"]
    where, owner = {}, {}
    for tc in ("A", "B"):
      for (bi, iui), off in sorted(plan["blocks"][tc].items()):
        name = "ValuMXS%s_X%u_I%u" % (tc, bi, iui)
        where[name] = (tc, off)
        owner.setdefault((tc, off), name)
    def visit(mod):
      for item in mod.items():
        if sched_is_module(item):
          visit(item)
          continue
        if not sched_is_instruction(item):
          continue
        # logical-IR migration (Phase 4): this pass rewrites register operands
        # (getParams()/mxsa/mxsb/regName) -- rocisa-only surgery a LogicalLeaf
        # cannot answer. A LogicalLeaf (trial path, eagerly converted) is skipped
        # here and rewritten instead by the StinkyTofu asm-layer port of this pass
        # (remapMxScaleInterleaveSymbols, fed MxScaleInterleavePlan). The remaining
        # rocisa items on the lazy path are still rewritten below, so every MXS
        # scale operand is remapped exactly once across the two paths.
        if not hasattr(item, "getParams"):
          continue
        # MX WMMAs keep their scale operands in mxsa/mxsb, outside getParams().
        params = list(item.getParams()) + [getattr(item, attr, None) for attr in ("mxsa", "mxsb")]
        seen = set()
        for param in params:
          if not sched_is_register_container(param) or param.regName is None or id(param) in seen:
            continue
          seen.add(id(param))
          name = param.regName.name
          if name not in where:
            continue
          tc, base = where[name]
          offset = sum(param.regName.getOffsets())
          if not 0 <= offset < sizes[tc][base]:
            at = base + offset
            base = max((o for t, o in owner if t == tc and o <= at), default=None)
            assert base is not None and at - base < sizes[tc][base], \
              "MXScaleVgprInterleave: reference outside every MXS%s block: %s" % (tc, str(item))
            name, offset = owner[(tc, base)], at - base
          size = plan["piece"][tc]
          num = max(1, int(ceil(param.regNum)))
          k, local = divmod(offset, size)
          assert local + num <= size, \
            "MXScaleVgprInterleave: reference crosses a %u-VGPR piece: %s" % (size, str(item))
          if k or name != param.regName.name:
            param.regName = RegName("%s_P%u" % (name, k) if k else name, [local])
    visit(module)

  ##############################################################################
  # Kernel Body
  ##############################################################################
  def kernelBody( self, kernel, tensorParametersA, tensorParametersB ):
    # Store tensor params so emitters (e.g. multi-wave TDMSplit increment
    # recompute) can access both A and B outside their own call context.
    self.tPA = tensorParametersA
    self.tPB = tensorParametersB
    # Use the same effective option for leaf creation, dedup ownership, and conversion.
    stinky_overrides = applyStinkyTofuOverrides(
        {}, globalParameters.get("StinkyTofuModuleOptions") or {},
        kernel.get("_StinkyTofuParameters") or {})
    stinky_opt_level = kernel.get("_StinkyTofuOptLevel")
    stinky_supported = (stinky_opt_level is not None
                        and rocisa.isSupportedByStinkyTofu(self.states.version))
    lower_via_logical_ir = bool(stinky_overrides.get(
        "LowerViaLogicalIR", globalParameters.get("StinkyTofuLowerViaLogicalIR", True)))
    _set_kernel_logical_disabled(not (stinky_supported and lower_via_logical_ir))
    expand = kernel["ExpandPointerSwap"]
    self.dontAppendCode = False
    self._mx2dSplatGen = {}
    self._mx2dSplatEmitted = {}
    self._mx2dSplatGenSeen = {}

    tPM = tensorParametersA["tpsMetadata"] if tensorParametersA["is_sparse"] else tensorParametersB["tpsMetadata"]

    ####################################
    # Begin String
    moduleKernelBody = KernelBody("kernelBody")

    ####################################
    # Function Signature
    ####################################
    fs = self.functionSignature()
    moduleKernelBody.addSignature(fs)

    module = Module("body")
    module.add(Label("ASM_Start", "Main body of the asm kernel"))
    module.add(self.scalarPrefetchEnable(kernel))
    module.add(self.defineAndResources(kernel, tensorParametersA, tensorParametersB, tPM))
    module.add(self.disableWmmaArbStall(kernel))

    # gfx1250 moves SK constants to VGPRs inside defineAndResources so the
    # freed SGPR slots can be reused before defineVariableSgprs runs.

    # Initialize stream-k loop. PersistentLoop.initialize delegates to
    # WorkAssignment/StreamK partition setup: a prologue subtree of neutral SALU
    # (SMov/SAdd/SAnd/SLShift...) interleaved with control flow (longBranch to
    # KernelEnd) and non-_MIGRATED ops (VMov/SCmpLtU32). Opening a logical_region
    # flips only the _MIGRATED SALU to LogicalLeaf; branches/labels/VMov/SCmpLt
    # and any s_load stay rocisa. This runs before the main loop, so no main-loop
    # scheduling seam applies, and the KernelEnd long-branch distance measurement
    # is already leaf-aware (P3-13). subtile uses its own emitter/scheduler and
    # never opens a region, so guard the region on not-subtile (the KW:5555
    # subtile call site is intentionally left as pure rocisa).
    skInitRegion = (logical_region("persistentLoopInit")
                    if not kernel["UseSubtileImpl"] else contextlib.nullcontext())
    with skInitRegion:
      module.add(Component.PersistentLoop.find(self).initialize(self, kernel))
    if self.isPrefetchAcrossPersistentEnabled(kernel):
      module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=0, comment="PrefetchAcrossPersistent: not primed at kernel entry"))

    # MFMA F32XEmulation negative identity matrix
    if kernel["UseMFMAF32XEmulation"]:
      module.add(self.createNegIdentityMatrix(kernel))
    # TF32 Emu Inf support: init the v_cmp_class_f32 source constant
    if self.states.useTF32EmuInfSupport:
      module.add(self.createTF32ClassSrc(kernel))

    # Open persistent loop
    loopComponent = Component.PersistentLoop.find(self)

    if isTensorLoadNoopAtomic(kernel):
      module.add(tensorLoadNoopAtomic(self, kernel, "before the wave's first tensor load"))
    module.add(loopComponent.openPersistentLoop(self, kernel))
    pack = loopComponent.compute(self, kernel, tensorParametersA, tensorParametersB, module, expand, tPM)

    if kernel["TDMPlusLdsBuf"] == 1 and not kernel.get("UseLoopModel", False) \
       and not self.girContractActive():
      # Memory tokens cannot order a 3-buffer rotation. Solution keeps 3 buffers only where
      # a frame contract applies, so a parameter settled after that check (1LDSBuffer)
      # took this kernel out of its reach. UseLoopModel brings its own contract.
      self.states.overflowedResources = 13
    self.postMainLoopBarrierCheckAndReset(kernel, module)

    if self.states.actualSummationLoops>1 and self.states.staggerUCode:
      module.addComment1("remove stagger offsets")
      module.add(self.removeStaggerAB(kernel, tensorParametersA, tensorParametersB))

    # mfma->valu data hazard v_nop. Reserve its tree position with a holder now; the
    # VNop is only materialized below on the non-StinkyTofu path (the converted path
    # leaves it empty, InsertCoexecHazardPass owns the hazard). The VNop's count is
    # not Python-settable (rocisa C++ binding exposes no count), hence the holder.
    miValuHazardHolder = Module("mfma->valu data hazard v_nop")
    module.add(miValuHazardHolder)
    reclaimRanges = self.rapReclaimableValuABRanges(kernel)
    for reclaimStart, reclaimSize in reclaimRanges:
      self.vgprPool.add(reclaimStart, reclaimSize, "ValuAB")
      module.addComment1("Tail: add ValuA/B vgpr buffer [%u...%u) to pool" % \
          (reclaimStart, self.rapPoolRangeEnd(reclaimStart, reclaimSize, self.states.lastValuAB, self.states.lastValuAB)))
    residentAB = self.rapResidentValuABRange(kernel)
    if residentAB is not None:
      module.addComment1("RAP: Valu%s vgpr [%u...%u) held resident across persistent iterations" % \
          ((self.rapResidentTcs(kernel)[0],) + residentAB))
    if not self.isPrefetchAcrossPersistentEnabled(kernel):
      self.vgprPool.add(self.states.lastValuAB , \
          self.states.lastVgprForReads - self.states.lastValuAB, "address vgpr")
      module.addComment1("Tail: add address/G2L vgpr [%u...%u) to pool" % \
          (self.states.lastValuAB, self.states.lastVgprForReads))
    else:
      module.addComment1("PAP: G2L vgpr [%u...%u) held for prefetched data" % \
          (self.states.lastValuAB, self.states.lastVgprForReads))

    self.removeSgprVarFromPool("SrdWS")

    # The L2 prefetch increments are set again for every tile and nothing after the main loop
    # reads them. Give them back when the 4 temporaries of the tail loop no longer fit.
    if kernel["PrefetchGL2"] and not self.tmpSgprFits(4):
      for tc in ("A", "B", "MXSA", "MXSB", "Metadata"):
        if "GL2PrefetchInc%s" % tc in self.sgprs:
          module.add(self.undefineSgpr("GL2PrefetchInc%s" % tc))

    if not kernel["NoTailLoop"]:
      ########################################
      # Tail Loop
      # which means tail loop needed.
      ########################################
      assert not kernel["ReuseAcrossPersistent"], \
        "ReuseAcrossPersistent tail-folds the K remainder into the main loop and has no tail loop"
      self.states.inTailLoop = True
      module.addComment2("Tail Loop")

      # F32XEmu case, need to disable index transpose and generate transpose code for wider local read
      # Disable doFullPackCodePrefetchas.
      # Not TF32EmuInterleaveTreg case, disable useDirect32XEmulationNext
      if kernel["UseF32XEmulation"]:
        self.states.doFullPackCodePrefetch = False
        if not self.states.a.TF32EmuInterleaveTreg:
          self.states.a.useDirect32XEmulationThis = False
          self.states.a.useDirect32XEmulationNext = False
        if self.states.lrvwTileA > 1:
          self.states.a.useTransposeCodeThis = True
          self.states.a.useTransposeCodeNext = True
        if not self.states.b.TF32EmuInterleaveTreg:
          self.states.b.useDirect32XEmulationThis = False
          self.states.b.useDirect32XEmulationNext = False
        if self.states.lrvwTileB > 1:
          self.states.b.useTransposeCodeThis = True
          self.states.b.useTransposeCodeNext = True

      # need to unroll tail loop for the following cases
      mEnd = 1
      if kernel["ProblemType"]["Sparse"] and kernel["DirectToVgprSparseMetadata"]:
        mEnd = kernel["LoopIters"]
      if (kernel["DirectToVgprA"] or kernel["DirectToVgprB"] or kernel["DirectToLdsA"] or kernel["DirectToLdsB"]):
        mEnd = kernel["DepthU"]//(kernel["MatrixInstK"]*kernel["LocalSplitU"])

      # Update local write pointers in case the upcoming global reads are writing directly to LDS:
      if kernel["PrefetchGlobalRead"]:
        module.add(self.localWriteResetOffsetsAB(kernel, tensorParametersA, tensorParametersB))

      # tail: global read
      # Check out VGPR for DTVA
      vDtvResources = self.tailLoopAllocDTVVgpr(kernel, tensorParametersA, tensorParametersB)
      for item in vDtvResources:
        if item[0] != -1:
          module.add(item[1])

      # Check out VGPR for G2l
      moduleMacroG2lVgpr, vgprG2L = self.tailLoopAllocG2LVgpr(kernel)
      module.add(moduleMacroG2lVgpr)

      # Check out VGPR for LW
      moduleMacroDTLLWVgpr, vgprLW = self.tailLoopAllocDTLLWVgpr(kernel)
      module.add(moduleMacroDTLLWVgpr)

      # Ahead of removeStaggerAB, which consumes GlobalReadIncs and then UNDEFs it.  Per tensor,
      # in removeStaggerAB's order: a scale owes its own chunks.
      if kernel.get("UseLoopModel", False) and kernel["PrefetchGlobalRead"] >= 2 \
         and kernel["SuppressNoLoadLoop"]:
        _tailTPs = [tensorParametersA]
        _tailTPs += [tP["MX"] for tP in (tensorParametersA, tensorParametersB) if "MX" in tP]
        _tailTPs.append(tensorParametersB)
        _tailUndo = [self.tdmTailUndoSkippedPrefetch(kernel, tP) for tP in _tailTPs]
        if any(m.count() for m in _tailUndo):
          _skipSkipped = Label(self.labels.getNameInc("SkipTdmTailSkippedPrefetch"), "")
          module.add(SCmpEQU32(
              src0=sgpr("OrigLoopCounter"), src1=0,
              comment="the main loop never ran: no prefetch arm to undo"))
          module.add(SCBranchSCC1(
              labelName=_skipSkipped.getLabelName(), comment="K < DepthU"))
          for _m in _tailUndo:
            module.add(_m)
          module.add(_skipSkipped)

      is_wmma_v3 = self.states.asmCaps.get("HasWMMA_V3", False)
      if not is_wmma_v3:
        module.add(self.calculateLoopNumIter(kernel, tensorParametersA, tensorParametersB, -1))
      if self.states.actualSummationLoops==1 and self.states.staggerUCode:
        module.addComment1("remove stagger offsets for tail loop")
        if is_wmma_v3:
          skipRemoveStaggerLabel = Label("SkipRemoveStagger", "")
          module.add(SCmpEQU32(src0=sgpr("OrigLoopCounter"), src1=0, comment="skip if main loop was not executed"))
          module.add(SCBranchSCC1(labelName=skipRemoveStaggerLabel.getLabelName(), comment="skip removeStagger"))
        module.add(self.removeStaggerAB(kernel, tensorParametersA, tensorParametersB))
        if is_wmma_v3:
          module.add(skipRemoveStaggerLabel)
      if is_wmma_v3:
        module.add(self.calculateLoopNumIter(kernel, tensorParametersA, tensorParametersB, -1))

      tensorParameters1st, tensorParameters2nd = self._dcpThickThinIssueOrder(
        kernel, tensorParametersA, tensorParametersB)
      tailLoopOpt1st = kernel["tailLoopOpt%s" % tensorParameters1st["tensorChar"]] and \
        self.do["GlobalRead%s" % tensorParameters1st["tensorChar"]]
      tailLoopOpt2nd = kernel["tailLoopOpt%s" % tensorParameters2nd["tensorChar"]] and \
        self.do["GlobalRead%s" % tensorParameters2nd["tensorChar"]]

      tc1 = tensorParameters1st["tensorChar"]
      tc2 = tensorParameters2nd["tensorChar"]

      # if swapGlobalRoad is true, swap the order of global read (B->A)
      if not self._dcpDivergent(kernel) and self.isSwapGlobalReadOrderForDtvOrDtl(kernel):
        tensorParameters1st, tensorParameters2nd = tensorParameters2nd, tensorParameters1st
        tailLoopOpt1st, tailLoopOpt2nd = tailLoopOpt2nd, tailLoopOpt1st
        tc1, tc2 = tc2, tc1

      # globalReadMode = 2 -> optimized by using more vgpr to reorder GR, waitcnt, v_or_b32 instructions.
      # globalReadMode = 3 -> optimized by using wider global read instructions.
      globalReadMode1st = 2 if (((tensorParameters1st["glvw"] * tensorParameters1st["bpeGR"]) < 4) or \
                               tailLoopOpt1st == False) else 3
      globalReadMode2nd = 2 if (((tensorParameters2nd["glvw"] * tensorParameters2nd["bpeGR"]) < 4) or \
                               tailLoopOpt2nd == False) else 3

      globalReadMode1st = 3 if tensorParameters1st["isSwizzled"] else globalReadMode1st
      globalReadMode2nd = 3 if tensorParameters2nd["isSwizzled"] else globalReadMode2nd

      # Use mode 3 for ss_bss type
      if tensorParameters1st["bpeGR"] == 4 and tensorParameters1st["bpeDS"] == 2:
        globalReadMode1st = 3
      if tensorParameters2nd["bpeGR"] == 4 and tensorParameters2nd["bpeDS"] == 2:
        globalReadMode2nd = 3

      # Flat loads (BL=0) must use mode 2 (globalReadGuardK) for K-edge
      # exec-mask bounds checking — mode 3 relies on buffer load SRD limits.
      if not kernel["BufferLoad"]:
        globalReadMode1st = 2
        globalReadMode2nd = 2

      if kernel["DirectToLdsA"] and kernel["NonDTLTailLoopA"]:
        if tc1 == 'A':
          globalReadMode1st = 2
        elif tc2 == 'A':
          globalReadMode2nd = 2

      if kernel["DirectToLdsB"] and kernel["NonDTLTailLoopB"]:
        if tc1 == 'B':
          globalReadMode1st = 2
        elif tc2 == 'B':
          globalReadMode2nd = 2

      if (kernel["enableTDMA"] or kernel["enableTDMB"]) and not kernel["1LDSBuffer"]:
        module.add(self._syncThreads(kernel, "Barrier before tail TDM loads (WAR hazard with NLL LDS reads)"))

      if kernel["enableTDMA"] and kernel["enableTDMB"]:
        if kernel["NumWaves"] > 1:
          # SAME GROUPS, SAME RANGES as the descriptor init and the increment seed.  Resetting
          # (A,B) then (MXSA,MXSB) instead re-spells the pairing, so under a partial grouping the
          # reset runs a parity dispatch over a 3-member group and waves reset different tensor
          # dims on one descriptor.
          _tpT = {"A": tensorParametersA, "B": tensorParametersB}
          if kernel["ProblemType"]["MXBlockA"]:
            _tpT["MXSA"] = tensorParametersA["MX"]
          if kernel["ProblemType"]["MXBlockB"]:
            _tpT["MXSB"] = tensorParametersB["MX"]
          _groupsT = tdmFusedGroups(kernel)
          if self.isPrefetchAcrossPersistentEnabled(kernel):
            # papTdmRefreshPairs resolves the grouping itself, from the DATA pair; the default
            # row keeps the scales apart, so they need their own call.
            module.add(self.papResetTDMDescriptorForTailWaveSeparated(
                kernel, tensorParameters1st, tensorParameters2nd))
            if kernel["ProblemType"]["MXBlockA"] and kernel["ProblemType"]["MXBlockB"]:
              module.add(self.papResetTDMDescriptorForTailWaveSeparated(
                  kernel, tensorParameters1st["MX"], tensorParameters2nd["MX"]))
          elif (len(tdmLiveScales(kernel)) == 1
                and tdmGrouping(kernel).name != TDM_GROUPING_DEFAULT):
            # A lone scale is reset by the guarded dispatch that set it up, not a group walk.
            module.add(self.resetTDMDescriptorForTailWaveSeparated(
                kernel, tensorParameters1st, tensorParameters2nd))
            module.add(self.resetTDMDescriptorForTailWaveSeparated(
                kernel, tensorParameters1st.get("MX"), tensorParameters2nd.get("MX")))
          else:
            for _g in _groupsT:
              module.add(self.resetTDMDescriptorForTailWaveSeparatedGroup(
                  kernel, [_tpT[m] for m in _g], tdmGroupWaveRanges(kernel, _g)))
            # An operand in no group owns its descriptor and every wave cooperates on it -- which
            # is NOT the same as owing no per-wave offset. `tdmPairOnEveryWave` (TDMFuse=1 with
            # no scale to pair) still cuts the member's K axis across those waves, and the
            # descriptor init already starts each wave at its own K offset, so a tlu member whose
            # K is the dim the tail shrinks must subtract that offset back out here. Hand those
            # to the same arm the fused sets use -- a one-member set is a single contiguous range
            # -- so there is one reset body, not a second spelling of it.
            for _n, _p in _tpT.items():
              if any(_n in _g for _g in _groupsT):
                continue
              if kernel["NumWaves"] > 1 and self.tdmTailOwesWaveKOffset(kernel, _p):
                module.add(self.resetTDMDescriptorForTailWaveSeparatedGroup(
                    kernel, [_p], tdmGroupWaveRanges(kernel, (_n,))))
              else:
                module.add(self.resetTDMDescriptorForTail(kernel, _p))
        else:
          module.add(self.resetTDMDescriptorForTail(kernel, tensorParameters1st))
          module.add(self.resetTDMDescriptorForTail(kernel, tensorParameters2nd))
          if kernel["ProblemType"]["MXBlockA"] and kernel["ProblemType"]["MXBlockB"]:
            module.add(self.resetTDMDescriptorForTail(kernel, tensorParameters1st["MX"]))
            module.add(self.resetTDMDescriptorForTail(kernel, tensorParameters2nd["MX"]))
        # Metadata always uses the non-wave-separated descriptor (see initTDMDescriptor),
        # regardless of NumWaves, so its tail reset is unconditional on the branch above.
        if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"] and kernel["enableTDMMetadata"]:
          module.add(self.resetTDMDescriptorForTail(kernel, tPM))

      # LDS mem tokens: baseline buffer 0 for tail-loop codegen
      self.resetLdsTokensForTailLoop()
      module.addComment1("Update M0 for DTLDS")
      moduleTmp = self.directToLdsM0Update(kernel, 2, tensorParameters1st)
      module.add(replaceHolder(moduleTmp, 0))
      module.addComment1("Tail global read %s"%tc1)
      if tailLoopOpt1st and (globalReadMode1st == 2):
        module.add(self.doTailLoopOpt(kernel, tensorParameters1st))
        module.addComment1("Update M0 for DTLDS")
        moduleTmp = self.directToLdsM0Update(kernel, 1, tensorParameters2nd, True)
        module.add(replaceHolder(moduleTmp, 0))
        module.addComment1("Tail global read %s"%tc2)
        if tailLoopOpt2nd and (globalReadMode2nd == 2):
          module.add(self.doTailLoopOpt(kernel, tensorParameters2nd))
        else:
          module.add(self.globalReadDo(kernel, globalReadMode2nd, tensorParameters2nd))
      else:
        # skip wait for DTL if global load 1st is DTL
        skip2ndWaitForDtl = kernel["DirectToLds%s"%tc1]
        def emitTailMx(tP):
          is1st = tP is tensorParameters1st
          tailLoopOpt = tailLoopOpt1st if is1st else tailLoopOpt2nd
          globalReadMode = globalReadMode1st if is1st else globalReadMode2nd
          module.addComment1("Update M0 for DTLDS")
          moduleTmp = self.directToLdsM0Update(kernel, 1, tP["MX"], skipWait=skip2ndWaitForDtl)
          module.add(replaceHolder(moduleTmp, 0))
          module.addComment1("Tail global read MXS%s"%tP["tensorChar"])
          if tailLoopOpt and (globalReadMode == 2):
            module.add(self.doTailLoopOpt(kernel, tP["MX"]))
          else:
            module.add(self.globalReadDo(kernel, globalReadMode, tP["MX"]))

        def emitTail2nd():
          module.addComment1("Update M0 for DTLDS")
          moduleTmp = self.directToLdsM0Update(kernel, 2, tensorParameters2nd, skip2ndWaitForDtl)
          module.add(replaceHolder(moduleTmp, 0))
          module.addComment1("Tail global read %s"%tc2)
          if tailLoopOpt2nd and (globalReadMode2nd == 2):
            module.add(self.doTailLoopOpt(kernel, tensorParameters2nd))
          else:
            module.add(self.globalReadDo(kernel, globalReadMode2nd, tensorParameters2nd))

        _emitGlobalReadsSplatFirst(
          kernel, tensorParameters1st, tensorParameters2nd,
          lambda: module.add(self.globalReadDo(kernel, globalReadMode1st, tensorParameters1st)),
          emitTailMx, emitTail2nd)

      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"] and kernel["enableTDMMetadata"]:
        module.addComment1("Update M0 for DTLDS")
        moduleTmp = self.directToLdsM0Update(kernel, 1, tPM)
        module.add(replaceHolder(moduleTmp, 0))
        module.addComment1("Tail global read metadata")
        if tailLoopOpt2nd and (globalReadMode2nd == 2):
          module.add(self.doTailLoopOpt(kernel, tPM))
        else:
          module.add(self.globalReadDo(kernel, globalReadMode2nd, tPM))

      doA = False
      doB = False
      if globalReadMode1st == 3:
        if tc1 == 'A':
          doA = True if (tensorParameters1st["bpeGR"] % 4 != 0) and (not kernel["ProblemType"]["TLU%s"%(tc1)]) else False
        else:
          doB = True if (tensorParameters1st["bpeGR"] % 4 != 0) and (not kernel["ProblemType"]["TLU%s"%(tc1)]) else False
      if globalReadMode2nd == 3:
        if tc2 == 'A':
          doA = True if (tensorParameters2nd["bpeGR"] % 4 != 0) and (not kernel["ProblemType"]["TLU%s"%(tc2)]) else False
        else:
          doB = True if (tensorParameters2nd["bpeGR"] % 4 != 0) and (not kernel["ProblemType"]["TLU%s"%(tc2)]) else False
      if kernel["ProblemType"]["MXBlockA"]:
        doA = False
      if kernel["ProblemType"]["MXBlockB"]:
        doB = False

      if doA or doB:
        if tc1 == 'A':
          module.add(self.tailLoopGlobalRead(kernel, tensorParameters1st, tensorParameters2nd, doA, doB))
        else:
          module.add(self.tailLoopGlobalRead(kernel, tensorParameters2nd, tensorParameters1st, doA, doB))
      # GIR owns only the modeled main-loop phases.  Tail TDM loads are emitted here, so their
      # completion wait must remain scaffold-owned even when the loop model is enabled.
      module.add(self._wait(kernel, tensorParameters1st, tensorParameters2nd, 0, -1, -1, "2wait for global read"))
      module.add(self._syncThreads(kernel))

      # init local write offsets to nondtl loads in tail loop.
      module.add(self.lwaInitAddressesForDTLTailLoop(kernel, tensorParameters1st))
      module.add(self.lwaInitAddressesForDTLTailLoop(kernel, tensorParameters2nd))
      if kernel["ProblemType"]["MXBlock%s"%tc1]:
        module.add(self.lwaInitAddressesForDTLTailLoop(kernel, tensorParameters1st["MX"]))
      if kernel["ProblemType"]["MXBlock%s"%tc2]:
        module.add(self.lwaInitAddressesForDTLTailLoop(kernel, tensorParameters2nd["MX"]))
      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        module.add(self.lwaInitAddressesForDTLTailLoop(kernel, tPM))

      # the following read/write addresses could be modified in recalcLocal(Read|Write)Addresses due to policy change
      self.oriLraA = None # back up original local read address vgpr
      self.oriLraB = None
      self.oriLraM = None
      self.oriLwaA = None # back up original local write address vgpr
      self.oriLwaB = None
      self.oriLwaM = None
      if not kernel["NoLdsWriteCode"] or kernel["NonDTLTailLoopA"] or kernel["NonDTLTailLoopB"] or kernel["NonDTLTailLoopMetadata"]:
        # TODO: Check correctness for TDM
          # Tail: local write A(MXSA)
          if kernel["ProblemType"]["MacDataTypeA"].is6bitFloat() or kernel["ProblemType"]["MacDataTypeB"].is6bitFloat():
            module.add(self.shiftVgpr6bitFloat(tensorParametersA, tensorParametersB))
          module.addComment1("local write a")
          if not kernel["enableTDMA"]:
            tempLWCodeModA = self.localWriteDo(kernel, tensorParametersA)
            module.add(tempLWCodeModA)
          if "MX" in tensorParametersA:
            module.addComment1("local write mxsa")
            if not kernel["enableTDMA"]:
              tempLWCodeModMXSA = self.localWriteDo(kernel, tensorParametersA["MX"])
              module.add(tempLWCodeModMXSA)
          # Tail: local write B(MXSB)
          if "MX" in tensorParametersB:
            module.addComment1("local write mxsb")
            if not kernel["enableTDMB"]:
              tempLWCodeModMXSB = self.localWriteDo(kernel, tensorParametersB["MX"])
              module.add(tempLWCodeModMXSB)
          module.addComment1("local write b")
          if not kernel["enableTDMB"]:
            tempLWCodeModB = self.localWriteDo(kernel, tensorParametersB)
            module.add(tempLWCodeModB)
      # recalcLocalReadAddressesAB() below resets numReadsIterCoalesced{A,B} to 1,
      # so capture the wider-local-read state first.
      tdm = kernel["enableTDMA"] and kernel["enableTDMB"]
      tdmTailWasWiderLR = (self.states.numReadsIterCoalescedA > 1 or
                           self.states.numReadsIterCoalescedB > 1)
      # TDM tail may keep using whichever LDS buffer the swap parity left it in
      # (no forced buffer 0), unless wider local read needs the offset recomputed.
      # the loop model always resets: it must match the write-side rebind in
      # resetTDMDescriptorForTail, and the token reset that is already unconditional.
      # Both sides are set to buffer 0 absolutely, so the pair cannot be left disagreeing.
      needResetLROffsets = not kernel["1LDSBuffer"] and (
          not tdm or tdmTailWasWiderLR or kernel.get("UseLoopModel", False))
      # change local read policy from wider local read to one unit of K at a time
      # DirectToVgpr case, use original wider local read instead of recalculating local read address
      if not (kernel["DirectToVgprA"] or kernel["DirectToVgprB"]):
        module.addComment1("Recalc local read offsets")
        module.add(self.recalcLocalReadAddressesAB(kernel, tensorParametersA, tensorParametersB))
        # The recalc above rebuilt LocalReadAddr for one-K-at-a-time reads, but with
        # 3+ LDS buffers LocalReadAddrOrig is the base that every later swap and reset
        # derives from, and it still holds the wider-read address. Without this
        # re-snapshot, localReadResetOffsets below copies Orig back over the
        # recalculated address and the tail reads the wrong LDS layout. The 2-buffer
        # reset masks the address in place instead, which is why only 3+ buffers care.
        # Guards match the recalc's own: tail loop, not UseDotInstruction, wider reads.
        if self.states.IncLdsBufSwitch and tdmTailWasWiderLR \
            and not kernel["UseDotInstruction"]:
          module.addComment1("Tail: re-snapshot LocalReadAddrOrig after recalc")
          if self.states.a.numVgprLocalReadAddr > 0:
            module.add(self.lraAddressesInitFor3LDSBlk(kernel, tensorParametersA, False, True))
          if kernel["ProblemType"]["MXBlockA"] and self.states.mxsa.numVgprLocalReadAddr > 0:
            module.add(self.lraAddressesInitFor3LDSBlk(kernel, tensorParametersA["MX"], False, True))
          if self.states.b.numVgprLocalReadAddr > 0:
            module.add(self.lraAddressesInitFor3LDSBlk(kernel, tensorParametersB, False, True))
          if kernel["ProblemType"]["MXBlockB"] and self.states.mxsb.numVgprLocalReadAddr > 0:
            module.add(self.lraAddressesInitFor3LDSBlk(kernel, tensorParametersB["MX"], False, True))
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, "5wait for local write"))
      module.add(self._syncThreads(kernel, "Tail loop LW->LR, sync LDS0", memoryToken=self._tailLoopBarrierTokens(kernel)))
      #module.add(self.dumpLds(kernel, 0, 8))

      # tail: free G2L Vgpr
      module.add(self.tailLoopFreeVgpr(vgprG2L, moduleMacroG2lVgpr))

      # tail: free Vgpr for local writes
      module.add(self.tailLoopFreeVgpr(vgprLW, moduleMacroDTLLWVgpr))

      # Check out VGPR for ALU
      valuResources = self.tailLoopAllocValuVgpr(kernel, tensorParametersA, tensorParametersB, tPM)
      for item in valuResources:
        if item[0] != -1:
          module.add(item[1])

      # tail: re-init local read addresses
      if kernel["PrefetchGlobalRead"]:
        # Main-loop pointer swaps can leave LROs in the Blk half. Reset before
        # tail MACs for every scheduler; localReadResetOffsets is empty for
        # 1LDSBuffer / DirectToVgpr cases.
        if needResetLROffsets or isPersistent(kernel):
          module.addComment1("Tail: local read reset offsets a")
          module.add(self.localReadResetOffsets(kernel, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            module.addComment1("Tail: local read reset offsets mxsa")
            module.add(self.localReadResetOffsets(kernel, tensorParametersA["MX"]))
          if kernel["ProblemType"]["MXBlockB"]:
            module.addComment1("Tail: local read reset offsets mxsb")
            module.add(self.localReadResetOffsets(kernel, tensorParametersB["MX"]))
          module.addComment1("Tail: local read reset offsets b")
          module.add(self.localReadResetOffsets(kernel, tensorParametersB))

        module.addComment1("Tail: local read init pointers a")
        module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA))
        if kernel["ProblemType"]["MXBlockA"]:
          module.addComment1("Tail: local read init pointers mxsa")
          module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersA["MX"]))
        if kernel["ProblemType"]["MXBlockB"]:
          module.addComment1("Tail: local read init pointers mxsb")
          module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB["MX"]))
        module.addComment1("Tail: local read init pointers b")
        module.add(self.localReadInitPointers(kernel, tensorParametersA, tensorParametersB))

        if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
          if needResetLROffsets or isPersistent(kernel):
            module.addComment1("local read reset offsets metadata")
            module.add(self.localReadResetOffsets(kernel, tPM))
          module.addComment1("local read init pointers metadata")
          module.add(self.localReadInitPointers(kernel, tensorParametersA, tPM))

        if (kernel["enableTDMA"] and kernel["enableTDMB"]
            and self.isPrefetchAcrossPersistentEnabled(kernel)):
          module.add(self.papTdmShiftTailLdsBank(kernel, tensorParametersA, tensorParametersB))

      # tail: macs
      module.addComment1("tail loop: macs")
      module.add(self.openLoop(kernel, tensorParametersA, tensorParametersB, -1, None))

      # Try to use InnerUnroll in the tail loop if allowed:
      KinInnerUnroll = kernel["InnerUnroll"]
      if kernel["EnableMatrixInstruction"]:
        KinInnerUnroll *= kernel["MatrixInstK"]

      tailLoopInnerUnroll = 1
      # dot2: currently force tailLoopInnerUnroll = 1
      if (not kernel["UseDotInstruction"]) and (kernel["AssertSummationElementMultiple"] % KinInnerUnroll == 0):
        tailLoopInnerUnroll = kernel["InnerUnroll"]

      self.states.SubTileIdx = 0 # reset SubTileIdx before TailLoop local read
      for mValue in range(mEnd):
        shiftK = Module()
        if mEnd > 1:
          # print tail loop counter if mEnd>1 (means do tail loop unroll)
          module.addComment1("tail loop unroll iter %u"%(mValue))
        pack[0] = Module()
        for iui in range(0, tailLoopInnerUnroll):
          packCodeA = Module()
          packCodeB = Module()
          packPreA = Module()
          packPreB = Module()
          # local read buffer id. No prefetch in tail loop case.
          bufIdx = mValue % self.states.numVgprBuffer
          # DTV case, use different bufIdx for all loop iterations
          bufIdxDTV = mValue % kernel["LoopIters"]
          bufIdxA = (bufIdxDTV if kernel["DirectToVgprA"] else bufIdx) // self.states.numReadsIterCoalescedA
          if kernel["ProblemType"]["MXBlockA"]:
            bufIdxMXSA = (bufIdxDTV if kernel["DirectToVgprMXSA"] else bufIdx) // self.states.numReadsIterCoalescedMXSA
          if kernel["ProblemType"]["MXBlockB"]:
            bufIdxMXSB = (bufIdxDTV if kernel["DirectToVgprMXSB"] else bufIdx) // self.states.numReadsIterCoalescedMXSB
          bufIdxB = (bufIdxDTV if kernel["DirectToVgprB"] else bufIdx) // self.states.numReadsIterCoalescedB
          tailLocalReads = {"A": Module("tail local reads A"),
                            "B": Module("tail local reads B")}
          if mValue < mEnd and mValue % self.states.numReadsIterCoalescedA == 0:
            # Reading 16-bit data from LDS requires packing when ECC enabled
            tailLocalReads["A"].addComment1("local read a")
            localReadCodeA, packCodeA, packPreA = self.localReadDo(kernel, bufIdxA*self.states.numIterPerCoalescedReadA, iui*self.states.numIterPerCoalescedReadA, 0, tensorParametersA)
            tailLocalReads["A"].add(localReadCodeA)
            if not kernel["UseF32XEmulation"]:
              pack[0].add(packCodeA)
          if kernel["ProblemType"]["MXBlockA"]:
            if mValue < mEnd and mValue % self.states.numReadsIterCoalescedMXSA == 0:
              # Reading 16-bit data from LDS requires packing when ECC enabled
              tailLocalReads["A"].addComment1("local read maxa")
              localReadCodeMXSA, packCodeMXSA, packPreMXSA = self.localReadDo(kernel, bufIdxMXSA*self.states.numIterPerCoalescedReadMXSA, iui*self.states.numIterPerCoalescedReadMXSA, 0, tensorParametersA["MX"])
              tailLocalReads["A"].add(localReadCodeMXSA)
              pack[0].add(packPreMXSA)
              pack[0].add(packCodeMXSA)
          if kernel["ProblemType"]["MXBlockB"]:
            if mValue < mEnd and mValue % self.states.numReadsIterCoalescedMXSB == 0:
              # Reading 16-bit data from LDS requires packing when ECC enabled
              tailLocalReads["B"].addComment1("local read maxb")
              localReadCodeMXSB, packCodeMXSB, packPreMXSB = self.localReadDo(kernel, bufIdxMXSB*self.states.numIterPerCoalescedReadMXSB, iui*self.states.numIterPerCoalescedReadMXSB, 0, tensorParametersB["MX"])
              tailLocalReads["B"].add(localReadCodeMXSB)
              pack[0].add(packPreMXSB)
              pack[0].add(packCodeMXSB)
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            if mValue*self.states.numIterPerCoalescedReadMetadata < mEnd:
              # Keep metadata after MXSB on the B side.
              tailLocalReads["B"].addComment1("local read metadata")
              localReadCodeM, packCodeM, packPreM = self.localReadDo(kernel, bufIdx*self.states.numIterPerCoalescedReadMetadata, iui*self.states.numReadsIterCoalescedMetadata, 0, tPM)
              tailLocalReads["B"].add(localReadCodeM)
              pack[0].add(packPreM)
              pack[0].add(packCodeM)
          if mValue < mEnd and mValue % self.states.numReadsIterCoalescedB == 0:
            tailLocalReads["B"].addComment1("local read b")
            localReadCodeB, packCodeB, packPreB = self.localReadDo(kernel, bufIdxB*self.states.numIterPerCoalescedReadB, iui*self.states.numIterPerCoalescedReadB, 0, tensorParametersB)
            tailLocalReads["B"].add(localReadCodeB)
            if not kernel["UseF32XEmulation"]:
              pack[0].add(packCodeB)
          for tc in self._dcpThickThinIssueOrder(kernel):
            module.add(tailLocalReads[tc])
          if kernel["UseF32XEmulation"]:
            # Gather A, B conversion code based on scheduling order
            if len(packPreA.flatitems()) or len(packPreB.flatitems()):
              # pack Pre
              packPreABItems = []
              self._interleavePackAB(kernel, packPreA.flatitems(), packPreB.flatitems(), packPreABItems, prefetch=True)
              pack[0].addItems(packPreABItems)
            # pack
            packABItems = []
            # use interleave only for mfma (cvt_sub/dot2 causes tmp vgpr overlapping)
            if kernel["UseMFMAF32XEmulation"]:
              self._interleavePackAB(kernel, packCodeA.flatitems(), packCodeB.flatitems(), packABItems, prefetch=True)
            else:
              # cvt_sub/dot2 case, add A and B separately (call _interleavePackAB twice for A and B separately)
              emptyModule = Module()
              self._interleavePackAB(kernel, packCodeA.flatitems(), emptyModule.flatitems(), packABItems, prefetch=True)
              self._interleavePackAB(kernel, emptyModule.flatitems(), packCodeB.flatitems(), packABItems, prefetch=True)
            shiftK.addItems(packABItems)

          # adjustment for DirectToLds case
          iuiParam = iui + tailLoopInnerUnroll * mValue//self.states.numReadsIterCoalescedA
          if mValue < mEnd and mValue % self.states.numReadsIterCoalescedA == 0:
            module.addComment1("local read inc a")
            module.add(self.localReadInc(kernel, iuiParam, tensorParametersA))
          if kernel["ProblemType"]["MXBlockA"]:
            iuiParam = iui + tailLoopInnerUnroll * mValue//self.states.numReadsIterCoalescedMXSA
            if mValue < mEnd and mValue % self.states.numReadsIterCoalescedMXSA == 0:
              module.addComment1("local read inc mxsa")
              module.add(self.localReadInc(kernel, iuiParam, tensorParametersA["MX"]))
          if kernel["ProblemType"]["MXBlockB"]:
            iuiParam = iui + tailLoopInnerUnroll * mValue//self.states.numReadsIterCoalescedMXSB
            if mValue < mEnd and mValue % self.states.numReadsIterCoalescedMXSB == 0:
              module.addComment1("local read inc mxsb")
              module.add(self.localReadInc(kernel, iuiParam, tensorParametersB["MX"]))
          iuiParam = iui + tailLoopInnerUnroll * mValue
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            module.addComment1("local read inc metadata")
            module.add(self.localReadInc(kernel, iuiParam, tPM))
          iuiParam = iui + tailLoopInnerUnroll * mValue//self.states.numReadsIterCoalescedB
          if mValue < mEnd and mValue % self.states.numReadsIterCoalescedB == 0:
            module.addComment1("local read inc b")
            module.add(self.localReadInc(kernel, iuiParam, tensorParametersB))
        # [E] tail-loop per-iteration local-read wait: flip to a LogicalLeaf like
        # the main/NGLL hot loop (hotLoopWait). skipGlobalRead=-1 so _wait always
        # returns a bare SWaitCnt (never tdmWait); this is an inline emit (not
        # scheduled), so its .dscnt is never rewritten -- byte-identical SWaitCnt
        # leaf lowering (§10.11 2b). No-op off region/gfx1250/trial.
        with logical_region("tailLoopWait"):
          module.add(maybe_logical_leaf(self._wait(kernel, tensorParametersA, tensorParametersB, -1, -1, 0, "4wait for local read")))
        self.states.SubTileIdx = (self.states.SubTileIdx + 1) % kernel["numSubTiles"]

        module.add(pack[0])
        pack[0] = Module()

        if kernel["EnableMatrixInstruction"]:
          # always use vregSetIdx=0 for DirectToVgpr + tail loop
          vregSetIdxMFMA = 0
          module.add(self.mfmaIter(kernel, tensorParametersA, tensorParametersB, mValue, tailLoopInnerUnroll, vregSetIdxMFMA, 0, tail = True, unrollIdx = mValue, postShiftK = shiftK))
        else: # mac instruction
          module.add(self.macIter(kernel, tensorParametersA, tensorParametersB, mValue, tailLoopInnerUnroll, True, True))
        if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
          tP = tensorParametersA if kernel["ProblemType"]["BiasSrc"] == "A" else tensorParametersB
          module.add(self.exclasses.biasSumUnroll.loopSum(self, kernel, tP, 0, tailLoopInnerUnroll))

        finalLoop = mValue == mEnd - 1
        module.add(self.closeLoop(kernel, tensorParametersA, tensorParametersB, -1, finalLoop, skipCondJumpCounter=mValue))
      # always emit the skip-tail-loop label
      module.add(self.closeLoop(kernel, tensorParametersA, tensorParametersB, -1, None, emitEndLabelOnly=True))

      # Check in VGPR for VALU
      for item in valuResources:
        if item[0] != -1:
          module.add(self.tailLoopFreeVgpr(item[0], item[1]))

      # Check in VGPR for DTV
      for item in vDtvResources:
        if item[0] != -1:
          module.add(self.tailLoopFreeVgpr(item[0], item[1]))

      # tail: close
      self.states.inTailLoop = False

      # FIXME: Add back.
      if mEnd == 1:
        module.add(self._releaseMiscAndLocalReadAddrVgprs())
    elif self.states.tailloopInNll:
      # always emit the skip-tail-loop label for NoTailLoop + tailloopInNll
      module.add(self.closeLoop(kernel, tensorParametersA, tensorParametersB, -1, None, emitEndLabelOnly=True))
    elif kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
      # TailFolding: the main loop already ran the K tail, so release the VGPRs the tail
      # loop would have released (a tail-folding kernel has no DTV/DTL/sparse, so mEnd is 1).
      # Holding them raises the store's VGPR peak and can cost occupancy.
      module.add(self._releaseMiscAndLocalReadAddrVgprs())

    if self.states.tailloopInNll:
      # generate wait code for early exit
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, 0, -1, -1, " tailloopInNll: wait for global read"))
      module.add(self._wait(kernel, tensorParametersA, tensorParametersB, -1, 0, -1, " tailloopInNll: wait for local read"))
      module.add(self._syncThreads(kernel, "tailloopInNll: wait until LR done, sync LDS0", memoryToken=self._tailLoopBarrierTokens(kernel)))

    if self.states.lastValuMXSAB:
      mxsRanges = self.rapReclaimableValuMXSABRanges(kernel)
      for mxsStart, mxsSize in mxsRanges:
        self.vgprPool.add(mxsStart, mxsSize, "ValuMXSAB")
        module.addComment1("Tail: add ValuA/B vgpr buffer [%u...%u) to pool" % \
            (mxsStart, self.rapPoolRangeEnd(mxsStart, mxsSize, self.states.lastValuMXSAB, self.states.lastValuMXSAB)))
      if kernel["ReuseAcrossPersistent"]:
        # The resident scale block's own bounds; for MXSA the withheld prefix also
        # covers whatever sits below it.
        mxsTc = self.rapResidentTcs(kernel)[1]
        mxsState = getattr(self.states, mxsTc.lower())
        module.addComment1("RAP: Valu%s vgpr [%u...%u) held resident across persistent iterations" % \
            (mxsTc, mxsState.startVgprValu, mxsState.startVgprValu + mxsState.numVgprValu))

    if self.do["executeToLoopEnd"]:
      module.add(self.functionEnd(kernel, addLabel=False))

    # extra summation loops: global increment and close
    for i in reversed(range(self.states.otherSummationLoops)):
      module.addComment1("global read inc AB")
      module.add(self.globalReadIncrementAB(kernel, tensorParametersA, tensorParametersB, i, 0))
      # swap Tensor memToken
      self.states.ldsTensorTokenIdx = \
          self._nextLdsToken(self.states.ldsTensorTokenIdx)
      if self.states.dcpTokenGate:
        self._dcpAdvanceTokens("Tensor")
      module.add(self.closeLoop(kernel, tensorParametersA, tensorParametersB, i, True))

    module.add(self.a2aExitTally(kernel))

    module.add(self.endSummation(kernel, tensorParametersA, tensorParametersB))
    if isPersistent(kernel):
      module.add(Component.TileProcessingStrategy.find(self).skipPhantomTileStore(self, kernel))
    if not self.states.doShadowInit:
      module.add(self.globalWriteWorkGroupInit(kernel))

    ####################################
    # Shift Vector Components
    ####################################
    # TODO: support edge case for dot2
    if kernel["EdgeType"] == "ShiftPtr" and not kernel["UseDotInstruction"]:
      # GuaranteeNoPartial means each component in the vector loads is always valid.  In this case we
      # don't need the unshift code

      # shift vector components d0
      if not kernel["GuaranteeNoPartialA"] and tensorParametersA["rtv"]:
        module.addComment1("shift vector components d0")
        module.add(self.shiftVectorComponents(kernel, tensorParametersA))

      # shift vector components d1
      if not kernel["GuaranteeNoPartialB"] and tensorParametersB["rtv"]:
        module.addComment1("shift vector components d1")
        module.add(self.shiftVectorComponents(kernel, tensorParametersB))

    # dot2: WaveSplitK reduction
    if kernel["NumWaveSplitK"] > 1:
      module.add(self.waveSplitKReduction(kernel))

    ####################################
    # LocalSplitU reduction
    ####################################
    #if kernel["NumThreads"]%kernel["MacroTile0"] == 0:
    if kernel["LocalSplitU"] > 1:
      module.addComment1("LocalSplitU: local write and read")
      lsuComponent = Component.LSU.find(self)
      module.add(lsuComponent.writeReadReduction(self, kernel))
      if kernel.get("_BiasSumAfterLSU", False):
        module.add(self.storeBiasSum(kernel, tensorParametersA, tensorParametersB))

      # LocalSplitU: global write indices
      module.addComment1("LocalSplitU: global write indices")
      module.add(lsuComponent.globalWriteIndices(self, kernel))

      # LocalSplitU: global write
      module.addComment1("LocalSplitU: global write")
      module.add(lsuComponent.globalWrite(self, kernel, tensorParametersA, tensorParametersB))

    else:
      ####################################
      # NOT LocalSplitU
      ####################################

      # global write indices
      module.addComment1("not-LocalSplitU: global write indices")
      module.add(self.notLocalSplitUGlobalWriteIndices(kernel))

      # global write
      module.addComment1("not-LocalSplitU: global write")
      storeModule, _ = self.notLocalSplitUGlobalWrite(kernel, tensorParametersA, tensorParametersB)
      module.add(storeModule)

    # Emit any deferred activation modules (set during globalWriteElements)
    if hasattr(self.states, 'deferredActivationModules') and self.states.deferredActivationModules is not None:
      module.add(SBranch(labelName="KernelEnd", comment="skip over activation functions"))
      module.appendModule(self.states.deferredActivationModules)
      self.states.deferredActivationModules = None

    module.add(self.functionEnd(kernel, addLabel=True))

    # Add a label at the end of the asm for indexing.
    module.add(Label("ASM_End", "The end of the kernel"))

    if self.states.mxsInterleave:
      self.remapMXScaleInterleave(module)

    moduleKernelBody.addBody(module)
    # Judge, defer, act. The middle step is this path's alone: it runs the
    # allocation pipeline below and resolves the deferral.
    self.checkResources(kernel, moduleKernelBody) # check resource available or not
    self.deferRegisterOverflowForAllocation(kernel)
    self.applyOverflowVerdict(kernel, moduleKernelBody)

    # TensileLite instruction pass, temporarily disable due to build time.
    # Kernels with epilog especially with activation is too long (50000~ lines).
    # Need to refactor global write elements.
    ripo = rocIsaPassOption()
    ripo.removeDupFunc = bool(kernel["ActivationFuncCall"])
    ripo.numWaves = kernel["NumThreads"] // kernel["WavefrontSize"]

    if kernel["ProblemType"]["ActivationType"] == "all":
      ripo.removeDupAssign = False
    run_stinky = stinky_supported and self.states.overflowedResources == 0
    # Both lazy and eager logical lowering dedup the complete stream once.
    # Keep rocISA's register resolution and statistics. The direct/rocISA-only
    # paths still use the native dedup.
    ripo.deferDupAssign = run_stinky and lower_via_logical_ir
    if self.states.archCaps["HasSchedMode"]:
      ripo.insertDelayAlu = True
      # logical-IR migration: delay-alu insertion is owned by StinkyTofu's lowering
      # layer. Whenever the StinkyTofu backend scheduler runs, it strips every
      # delay_alu before scheduling (RemoveDelayAluPass) and re-inserts them after
      # (InsertDelayAluPass, Gfx1250Backend), so this rocisa in-path insertDelayAlu
      # is redundant on that path (proven byte-identical by an A/B strip experiment).
      # Skip it there so the logical-IR path does not depend on the rocisa frontend
      # for delay-alu; a pure logical-IR frontend gets delay-alu from lowering alone.
      # Keep it where StinkyTofu does NOT re-insert and it is still load-bearing:
      # subtile (pure rocisa, never calls toStinkyTofuModule), non-StinkyTofu archs,
      # OptLevel 0 (backend runs no scheduler -> no strip/re-insert), and rejected
      # kernels (not converted). overflowedResources is finalized by applyOverflowVerdict above.
      stinkyOptLevel = kernel.get("_StinkyTofuOptLevel")
      stinkyReinsertsDelayAlu = (not kernel["UseSubtileImpl"]
                                 and self.states.overflowedResources == 0
                                 and stinkyOptLevel not in (None, 0)
                                 and rocisa.isSupportedByStinkyTofu(self.states.version))
      if stinkyReinsertsDelayAlu:
        ripo.insertDelayAlu = False

    # mfma->valu data hazard v_nop is owned by StinkyTofu's InsertCoexecHazardPass
    # (wmmaToValuOverlap; unconditional in Gfx1250Backend, runs at EVERY OptLevel,
    # and StinkyRemoveNopPass strips any front-end copy before the scheduler). So on
    # the converted path leave the holder empty (a pure logical-IR frontend gets this
    # hazard from lowering alone); only materialize the front-end VNop where StinkyTofu
    # does NOT run and it stays load-bearing (subtile / non-StinkyTofu arch / rejected).
    # No OptLevel clause: unlike delay-alu's scheduler-gated reinsert, coexec runs even
    # at OptLevel 0. overflowedResources is finalized by applyOverflowVerdict above.
    stinkyCoversMiValuHazard = (not kernel["UseSubtileImpl"]
                                and self.states.overflowedResources == 0
                                and rocisa.isSupportedByStinkyTofu(self.states.version))
    if not stinkyCoversMiValuHazard:
      miValuHazardHolder.add(VNop(self.states.miVALUInstrDataHazard, "Add v_nop before releasing ValuA/B"))

    passResult = rocIsaPass(moduleKernelBody, ripo)
    kernel["MathClocksUnrolledLoop"] = passResult.cycles

    # Post-rocIsaPass: use the O(1) max-VGPR count from the register graph the
    # pass already built (passResult.maxVgpr) to update the kernel descriptor
    # and CUOccupancy.  Replaces the previous O(assembly-size) str()+regex scan.
    self.updateOccupancyFromMaxVgpr(kernel, moduleKernelBody, passResult.maxVgpr)

    # Initialize stModule as None (will be set for supported architectures)
    stModule = None

    # Run StinkyTofu conversion for supported architectures
    t0_start = time.perf_counter()
    if run_stinky:
      print2(f"StinkyTofu: Converting kernel to stinkytofu IR for gfx{self.states.version[0]}{self.states.version[1]}{self.states.version[2]}...")

      moduleKernelBody.body.setParent()

      # Resolve the SwInstructionPrefetch bitmask (int; legacy bool accepted as a
      # deprecated alias) to the (relative, absolute) enable pair the StinkyTofu
      # passes read. Auto resolves to Absolute on gfx1250 non-Stream-K, Relative
      # otherwise. Absolute gating (Stream-K / non-gfx1250 / GSU) is enforced
      # downstream by the baseSgpr=-1 reservation gate and the C++ passes.
      swpRelEnable, swpAbsEnable = resolveSwInstructionPrefetch(
          kernel.get("SwInstructionPrefetch", SW_INSTRUCTION_PREFETCH_AUTO),
          self.states.archCaps["HasScalarInstPrefetch"],
          bool(isPersistent(kernel)),
          kernel["ProblemType"]["DataType"].isDouble())

      # Token-based DCP requires wait-count insertion at every optimization level.
      # ULM needs it too: it keeps the scaffold/tail waits and inserts the tagged tensor/ds
      # waits from the post-schedule frame graph.
      enableWaitCntInsertion = (stinky_opt_level != 0
                                or dcpThickGateFromTokenPasses(kernel)
                                or bool(kernel.get("UseLoopModel", False))
                                or not globalParameters.get("DisableSTWaitCnt", True))
      # Set StinkyTofu module options
      stinky_module_options = {"OptLevel": stinky_opt_level,
                               # Keep the activation policy when lowering owns SGPR dedup.
                               "RemoveDupAssign": bool(ripo.removeDupAssign),
                               # rocisa native tree -> logical IR -> ToStinkyAsmPass.
                               # import rocisa stays the native module; only this
                               # conversion target changes.
                               "LowerViaLogicalIR": lower_via_logical_ir,
                               # gfx1250 v0/v1 share ISA (12,5,0); this build-wide name (empty unless a
                               # colliding stepping is targeted) tells StinkyTofu which cost table to use.
                               "ArchName": str(globalParameters.get("StinkyTofuArchName") or ""),
                               # gfx1250 logical-IR migration (W1): forward the MFMA/WMMA-family
                               # asmCaps the rocisa->logical converter used, so ToStinkyAsmPass can
                               # re-derive the MFMA mnemonic / scale-operand / matrix-fmt decisions
                               # in lowering instead of parsing them back out of rocisa's printed
                               # text. (forceScaledWMMA is NOT forwarded here: StinkyTofu derives it
                               # from ArchName == "gfx1250-strict", matching ti.setForceScaledWMMA.)
                               "HasMFMA": int(bool(self.states.asmCaps.get("HasMFMA", False))),
                               "HasWMMA_V1": int(bool(self.states.asmCaps.get("HasWMMA_V1", False))),
                               "HasWMMA_V3": int(bool(self.states.asmCaps.get("HasWMMA_V3", False))),
                               "HasWMMA_f8f6f4": int(bool(self.states.asmCaps.get("HasWMMA_f8f6f4", False))),
                               "EnableRemarks": bool(globalParameters.get("StinkyTofuEnableRemarks") or False),
                               # Per-pass wall-time report on stderr once the pipeline has run.
                               # Forced on while profiling kernel-generation time; restore
                               "TimePasses": bool(globalParameters.get("StinkyTofuTimePasses") or False),
                               "DebugLevel": int(globalParameters.get("StinkyTofuDebugLevel") or 0),
                               "PrintBeforePass": str(globalParameters.get("StinkyTofuPrintBeforePass") or ""),
                               "PrintAfterPass": str(globalParameters.get("StinkyTofuPrintAfterPass") or ""),
                               "DebugPass": str(globalParameters.get("StinkyTofuDebugPass") or ""),
                               "PassOrderSnapshotJson": str(globalParameters.get("StinkyTofuPassOrderSnapshotJson") or ""),
                               # The legacy ST tensor arm stays disabled under ULM so exactly one
                               # implementation owns tagged tensorcnt.
                               "EnableWaitCntInsertion": enableWaitCntInsertion,
                               "DisableTensorcntInsertion": bool(kernel.get("UseLoopModel", False)),
                               # Fences, memory tokens and numeric waits are all StinkyTofu's under
                               # ULM, derived after scheduling from the frame contract GIR exports.
                               "EnableGirFramePipeline": bool(kernel.get("UseLoopModel", False)),
                               "EnableGirFrameWaitCntInsertion": bool(kernel.get("UseLoopModel", False)),
                               "RegisterAllocation": self.stinkyTofuRegisterAllocationMode(kernel),
                               # The rest of StinkyTofuRegisterAllocation, in its shortest
                               # spelling; the mode above is the one that holds.
                               "RegisterAllocationConfig": str(
                                   kernel.get("StinkyTofuRegisterAllocation", 0)),
                               "RegisterAllocationDump": bool(
                                   globalParameters.get("StinkyTofuRegisterAllocationDump") or False),
                               # True: expert scheduling mode2; False: mode 0. Independent of ScheduleIterAlg/OptLevel.
                               "EnableESM2": kernel["EnableStinkyTofuESM2"],
                               "EnableESM2TrackValuVsrc": kernel["EnableESM2TrackValuVsrc"],
                               "TileA0": kernel["ThreadTile0"],
                               "TileB0": kernel["ThreadTile1"],
                               "TileM0": kernel["MacroTile0"],
                               "wavefrontSize": kernel["WavefrontSize"],
                               "SubGroup0": kernel["SubGroup0"],
                               "SubGroup1": kernel["SubGroup1"],
                               "WaveGroup0": kernel["MIWaveGroup"][0],
                               "WaveGroup1": kernel["MIWaveGroup"][1],
                               "LocalSplitU": kernel["LocalSplitU"],
                               "VectorWidthA": kernel["VectorWidthA"],
                               "VectorWidthB": kernel["VectorWidthB"],
                               "GlobalReadVectorWidthA": kernel["GlobalReadVectorWidthA"],
                               "GlobalReadVectorWidthB": kernel["GlobalReadVectorWidthB"],
                               "DirectToLdsA": bool(kernel["DirectToLdsA"]),
                               "DirectToLdsB": bool(kernel["DirectToLdsB"]),
                               "UseSgprForGRO": kernel["_UseSgprForGRO"],
                               "EnableSwInstructionPrefetchRelStatic": swpRelEnable,
                               "SwInstructionPrefetchEntryWindowBytes": SW_INSTRUCTION_PREFETCH_ENTRY_WINDOW_BYTES,
                               # Cluster-barrier handshake insertion in Gfx1250Backend
                               # (kernel-scope at every OptLevel when set).
                               "ClusterBarrier": bool(kernel.get("ClusterBarrier", False)),
                               # InsertClusterBarrierPass duplicates the Rule 3 loop only for
                               # HalfPLR kernels that already post a cluster barrier.
                               "ClusterBarrierSplitWaveLoop": clusterBarrierSplitWaveLoop(kernel),
                               # TDMLoadWaveSyncPass (Gfx1250Backend): insert a barrier
                               # between an urgent and a deferrable tensor_load group.
                               # Off by default.
                               "TDMLoadWaveSync": bool(kernel.get("TDMLoadWaveSync", False)),
                               # PrefetchGlobalRead (PGR) for TensileLite scheduling, and the
                               # InsertClusterBarrierPass Rule 3 drain threshold. Defaults to 1.
                               "PrefetchGlobalRead": int(kernel.get("PrefetchGlobalRead", 1)),
                               # PrefetchLocalRead (PLR) for TensileLite scheduling. Defaults to 1.
                               "PrefetchLocalRead": int(kernel.get("PrefetchLocalRead", 1)),
                               # How many unrolled loop bodies were emitted
                               # (states.unrollLoopCopies). HalfPLR sets this to 3.
                               "UnrollLoopCopies": int(self.states.unrollLoopCopies),
                               # Abs SW prefetch: mutually exclusive with PC-rel.
                               # Abs takes priority when both are True (backend enforces via else-if).
                               "EnableSwInstructionPrefetchAbs": swpAbsEnable,
                               # Auto-allocated 3-SGPR triple (even-aligned pair + scratch),
                               # reserved in _initKernel and freed at label_MultiGemmEnd; -1 when
                               # abs prefetch is off (also -1 for Stream-K / non-gfx1250).
                               "SwInstructionPrefetchAbsBaseSgpr": int(
                                   self.states.swPrefetchAbsBaseSgpr),
                               # Arch capability read by Gfx1250XnackHazardPass: XNACK replay
                               # can reorder in-flight memory ops, so the pass inserts
                               # s_wait_xcnt drains to order them.
                               "RequiresXCntForVolatileVMEM": bool(
                                   self.states.archCaps["RequiresXCntForVolatileVMEM"]),
                               "EnableXnackReplay": bool(
                                   self.states.archCaps["EnableXnackReplay"]),
                               # Arch capability read by InsertTensorOpVNopPass: a v_nop
                               # must follow every tensor op.
                               "RequiresVNopAfterTensorOp": bool(
                                   self.states.archCaps["RequiresVNopAfterTensorOp"]),
                              }

      # Region-clone jobs for StinkyTofu RegionClonePass.
      cloneList = []
      if kernel.get("InitCIterWmma", 0) == 1:
        cloneList.append(rocisa.CloneSpec(name="InitCIterWmma",
                                          startLabel="label_LoopBeginL"))
        if kernel["ReuseAcrossPersistent"]:
          # The peeled copy has its own loop label and so needs its own clone job,
          # but the name must stay "InitCIterWmma": RegionClonePass keys the
          # rewrite that zeroes the WMMA C source on the name, not the label. A
          # differently named job still duplicates the region and still emits its
          # label, while quietly leaving C un-zeroed from the second tile onwards.
          cloneList.append(rocisa.CloneSpec(name="InitCIterWmma",
                                            startLabel="label_LoopBeginL" + self.RAP_ITERN_SUFFIX))
      stinky_module_options["CloneList"] = cloneList
      # Prefetch lead before its tensor_load, in WMMA windows. With HalfPLR the loop body holds
      # three TDM stages: measured best ~25 when A is sub-byte and ~30 otherwise on gfx1250
      # MAF (it was 40 while the hazard model delayed each prefetch by about 5 windows).
      # Without it the body holds one stage, and a lead below 8 tells stinkytofu to issue
      # the whole prefetch group in the tensor_load's window (temporary per-shape defaults).
      # stinkytofu drops the lead itself where a stage has under 64 WMMAs (counted in the asm).
      # The loop model rejects HalfPLR and spells the same shape as VgprGroup/VgprAlloc, so the
      # flag is always off there and the sentinel would take a body that does have the room.
      # 25 is the low end of a flat plateau. TODO: re-measure it per shape.
      stinky_module_options["PrefetchLeadWmmas"] = \
        (25 if kernel.get("UseLoopModel") else 4) if not kernel["_HalfPLR"] else \
        25 if kernel["ProblemType"]["DataTypeA"].numBytes() < 1 else 30
      # With HalfPLR the lead comes from the time the prefetch group's GL2 chunks need to drain
      # (GL2PrefetchLoad.leadCycles; stinkytofu turns the cycles into WMMAs of the loop). 0 keeps
      # the constant lead above; an override of PrefetchLeadWmmas alone also sets it to 0.
      stinky_module_options["PrefetchLeadCycles"] = \
        self.gl2PrefetchLeadCycles(kernel, tensorParametersA, tensorParametersB) \
        if kernel["_HalfPLR"] and kernel["PrefetchGL2"] else 0
      if self.states.localReadSideOrder[0] == "B":
        stinky_module_options["DsReadOrder"] = 0  # Preserve selected B-then-A emission.
      girContract = finalizeGirContract(moduleKernelBody.body, self.states.numLDSBlk,
                                        self.girEdges) \
        if self.girContractActive() else None
      if girContract is not None:
        stinky_module_options["EnableGirFramePipeline"] = True
        stinky_module_options["EnableGirFrameWaitCntInsertion"] = True
      # logical-IR migration (Phase 4): hand the MXScaleVgprInterleave plan to the
      # StinkyTofu lowering pass that ports remapMXScaleInterleave. One entry per
      # interleaved MXS scale block: "<base>=<pieceSize>" (base = the regName the
      # scale operand carries, no "vgpr" prefix), matching the names/piece map the
      # Python pass builds. The C++ pass rewrites eagerly-converted leaf scale
      # operands to their piece symbol; the non-leaf/lazy rocisa path is still
      # remapped in Python before conversion, so those operands already carry the
      # piece symbol and the C++ pass leaves them untouched. Empty / absent on a
      # non-interleave kernel => the pass is a no-op.
      mxsPlan = getattr(self.states, "mxsInterleave", None)
      if mxsPlan:
        entries = ["ValuMXS%s_X%u_I%u=%u" % (tc, bi, iui, mxsPlan["piece"][tc])
                   for tc in ("A", "B") for (bi, iui) in mxsPlan["blocks"][tc]]
        stinky_module_options["MxScaleInterleavePlan"] = ";".join(entries)
      # Tuning overrides from GlobalParameters, then the kernel's own, win over the values above.
      stinky_module_options.update(stinky_overrides)
      print2(f"StinkyTofu module options: {stinky_module_options}")
      # The CFG builder aborts the whole process on a label defined twice, taking
      # every other kernel of the run, or a test session, down with it. Fail only
      # this kernel: getSourceFileString reports a RuntimeError and moves on.
      duplicates = duplicateLabels(moduleKernelBody.body)
      if duplicates:
        raise RuntimeError("Kernel defines a label more than once: %s" % ", ".join(duplicates))
      # Convert rocisa module to stinkytofu with signature
      # Returns a KernelBody wrapper that includes signature and instruction module
      # - runOptimizationPipeline() optimizes the instruction body
      # - emitAssembly() outputs complete kernel: signature + optimized instructions
      t1a_start = time.perf_counter()
      stModule = rocisa.toStinkyTofuModule(moduleKernelBody.body, self.states.version, "kernel_name",
                                           signature=fs,
                                           options=stinky_module_options)
      if girContract is not None:
        stModule.setGirFrameContract(girContract)
      elif stinky_module_options["EnableGirFramePipeline"]:
        attachFrameContract(self, stModule, kernel)
      t1a_end = time.perf_counter()
      print2(f"StinkyTofu (1a) toStinkyTofuModule: {t1a_end - t1a_start:.4f}s")

      # The allocation dump goes to a directory per kernel, named like the
      # kernel's own files, under StinkyTofuCostOutputDir when that is set.
      if stinky_module_options["RegisterAllocationDump"]:
        stModule.setOutputName(getKernelFileBase(self.debugConfig.splitGSU, kernel))
        if globalParameters.get("StinkyTofuCostOutputDir"):
          stModule.setOutputDir(str(globalParameters["StinkyTofuCostOutputDir"]))

      # Run pipeline — builder handles O0 internally (skips optimization,
      # still runs required passes like InsertVgprMsb)
      t1b_start = time.perf_counter()
      stModule.runOptimizationPipeline()
      t1b_end = time.perf_counter()
      print2(f"StinkyTofu (1b) pipeline: {t1b_end - t1b_start:.4f}s")

    error = self.states.overflowedResources
    print2(f"  found error code {error} with overflowed resources set to {self.states.overflowedResources}")

    # Check if StinkyTofu assembly output should be used
    if stModule is not None:
      t2_start = time.perf_counter()
      st_asm = stModule.emitAssembly()
      st_asm = self._dcpRelaxThickTextGate(kernel, st_asm)
      # Refresh errors after assembly post-processing.
      error = self.states.overflowedResources
      t2_end = time.perf_counter()
      print2(f"StinkyTofu (2) emitAssembly: {t2_end - t2_start:.4f}s")

      # Tensile's own assembly, for the comparison ENABLE_DEBUG_STINKYTOFU_ASM
      # writes below. Taken before the budget is re-judged, because that sets
      # the kernel body's declared counts to the ones StinkyTofu emitted, which
      # would leave both files declaring the same registers.
      debugAsm = os.environ.get("ENABLE_DEBUG_STINKYTOFU_ASM") is not None
      if debugAsm:
        t_str_start = time.perf_counter()
        orig_asm_str = str(moduleKernelBody)
        t_str_end = time.perf_counter()
        print2(f"Rocisa::str(moduleKernelBody): {t_str_end - t_str_start:.4f}s")

      # Like debugAsm above, but dumps the StinkyTofu logical IR instead of the
      # emitted assembly. Captured here, before resolveDeferredRegisterOverflow
      # can re-stub moduleKernelBody, so the logical IR matches what was lowered.
      debugLogical = os.environ.get("ENABLE_DEBUG_STINKYTOFU_LOGICAL") is not None
      if debugLogical:
        t_logical_start = time.perf_counter()
        logical_ir_str = rocisa.dumpLogicalModuleText(moduleKernelBody.body,
                                                      self.states.version, "kernel_name",
                                                      str(globalParameters.get("StinkyTofuArchName") or ""))
        t_logical_end = time.perf_counter()
        print2(f"StinkyTofu dumpLogicalModuleText: {t_logical_end - t_logical_start:.4f}s")

      # Pay off the deferral, and realign the recorded counts and the occupancy
      # with them: both now come from what the emitted code declares, not from
      # the pool estimate. The guard is defensive -- error is always 0 here --
      # because a resolver that accepts would erase a rejection.
      if error == 0:
        error = self.resolveDeferredRegisterOverflow(kernel, moduleKernelBody,
                                                     stModule.getDeclaredVgprCount(),
                                                     stModule.getDeclaredSgprCount())
        if error != 0:
          # Rejected after all, so the skipped verdict is due: ForceGenerateKernel
          # builds this source, so replace it with the stubbed rocisa module.
          self.applyOverflowVerdict(kernel, moduleKernelBody, afterAllocation=True)
          st_asm = str(moduleKernelBody)
      else:
        self.states.overflowPendingRA = 0

      if debugAsm:
        t3_start = time.perf_counter()
        import hashlib, fcntl
        os.makedirs("cmpasm/orig", exist_ok=True)
        os.makedirs("cmpasm/st", exist_ok=True)

        kernel_name = self.states.kernelName
        name_hash = hashlib.sha256(kernel_name.encode()).hexdigest()[:8]
        base_name = f"{name_hash}"

        orig_path = f"cmpasm/orig/{base_name}.s"
        st_path = f"cmpasm/st/{base_name}.s"
        suffix = 0
        while os.path.exists(orig_path) or os.path.exists(st_path):
          orig_path = f"cmpasm/orig/{base_name}_{suffix}.s"
          st_path = f"cmpasm/st/{base_name}_{suffix}.s"
          suffix += 1

        with open(orig_path, "w") as f:
          f.write(orig_asm_str)
        with open(st_path, "w") as f:
          f.write(st_asm)

        manifest = f"cmpasm/manifest.txt"
        with open(manifest, "a") as f:
          fcntl.flock(f, fcntl.LOCK_EX)
          f.write(f"{os.path.basename(orig_path)} -> {kernel_name}\n")
          fcntl.flock(f, fcntl.LOCK_UN)

        t3_end = time.perf_counter()
        print2(f"StinkyTofu (3) debug file write: {t3_end - t3_start:.4f}s")

      if debugLogical:
        t_logical_write_start = time.perf_counter()
        import hashlib, fcntl
        os.makedirs("cmpasm/logical", exist_ok=True)

        kernel_name = self.states.kernelName
        name_hash = hashlib.sha256(kernel_name.encode()).hexdigest()[:8]
        base_name = f"{name_hash}"

        logical_path = f"cmpasm/logical/{base_name}.stir"
        suffix = 0
        while os.path.exists(logical_path):
          logical_path = f"cmpasm/logical/{base_name}_{suffix}.stir"
          suffix += 1

        with open(logical_path, "w") as f:
          f.write(logical_ir_str)

        manifest = f"cmpasm/manifest_logical.txt"
        with open(manifest, "a") as f:
          fcntl.flock(f, fcntl.LOCK_EX)
          f.write(f"{os.path.basename(logical_path)} -> {kernel_name}\n")
          fcntl.flock(f, fcntl.LOCK_UN)

        t_logical_write_end = time.perf_counter()
        print2(f"StinkyTofu (3L) logical dump write: {t_logical_write_end - t_logical_write_start:.4f}s")

      t0_end = time.perf_counter()
      print2(f"StinkyTofu (0) total: {t0_end - t0_start:.4f}s")

      print2(f"Using StinkyTofu Assembly")
      return (error, st_asm)
    else:
      # Unreachable: the mode gates a deferral on the same two questions the
      # conversion gate above asks. Kept, and loud, because a deferral nothing
      # resolves would silently accept an over-budget kernel.
      if self.states.overflowPendingRA:
        printWarning("%s: deferred register overflow but no StinkyTofu module; the mode "
                     "and the conversion gate disagree" % self.states.kernelName)
        error = self.states.overflowPendingRA
        self.states.overflowPendingRA = 0
        self.states.overflowedResources = error
      print2(f"Using Original Rocisa Assembly")
      return (error, str(moduleKernelBody))

  ##############################################################################
  # Init Kernel
  ##############################################################################
  def sizeLoopModelValu(self, kernel, operands) -> None:
    """Size each loop-model Valu ring from ``operandValuPuVaVg``.

    ``operands`` is ``(tensorChar, valu state or None, bytes per element, buffer attribute)``.
    ``vgprAllocationImplClassic`` and ``verifyLoopModel`` both call this.
    """
    self.states.loopModelValuAlloc = {}
    for tc, state, bpe, bufName in operands:
      alloc = operandValuPuVaVg(
          self, kernel, tc, bpe,
          bpr=self.states.bpr,
          pack_a=bool(self.states.packDTVA or self.states.convDTVA),
          pack_b=bool(self.states.packDTVB or self.states.convDTVB))
      if state is not None:
        state.numVgprValuPerBlock = alloc.perBuffer
        state.numVgprValu = alloc.total
      setattr(self.states, bufName, alloc.va)
      self.states.loopModelValuAlloc[tc] = alloc

  def _initKernel(self, kernel, tensorParametersA, tensorParametersB):
    assert kernel["KernelLanguage"] == "Assembly"
    if isPersistentDataParallel(kernel):
      support = kernel["InternalSupportParams"]
      if support.get("PersistentLoopArgsVersion", 0) != 1 or support["KernArgsVersion"] != 3:
        raise ValueError("DataParallel code generation requires PersistentLoopArgsVersion=1 and KernArgsVersion=3")
    if isStreamKSpatialCluster(kernel):
      support = kernel["InternalSupportParams"]
      if support.get("PersistentLoopArgsVersion", 0) != 2 or support["KernArgsVersion"] != 3:
        raise ValueError("Clustered StreamK requires PersistentLoopArgsVersion=2 and KernArgsVersion=3")
    self.language   = "ASM"
    # ISA version, such as 803
    version = tuple(kernel["ISA"])
    # Record the ISA for the instruction facade (see ir.py). Today the facade is
    # a pure passthrough, so this is a no-op; it is the hook the logical-IR
    # migration flips on to let gfx1250 build logical instructions.
    _set_active_ir_version(version)
    isgfx950 = kernel["ISA"][:2] == (9, 5)
    ti = rocIsa.getInstance()
    ti.setKernel(version, kernel["WavefrontSize"])
    # gfx1250 low-precision WMMA scaled-form workaround applies only to the V0
    # stepping (gfx1250-strict), not the base gfx1250 build. Both share ISA
    # (12,5,0), so gate on the concrete arch name instead. Persists across
    # later setKernel calls (e.g. activation codegen); see rocIsa::setForceScaledWMMA.
    _stArchName = globalParameters.get("StinkyTofuArchName") or ""
    ti.setForceScaledWMMA(_stArchName == "gfx1250-strict")
    # Record the concrete stepping for the instruction facade too, so logical
    # leaves built during emission (makeLogicalLeaf) resolve the same archId as
    # the lazy converter (toStinkyTofuModule uses moduleOptions.ArchName, which is
    # this same StinkyTofuArchName). Without this an arch-sensitive opcode (MFMA/
    # WMMA on a colliding stepping) lowers differently as a leaf than as rocisa.
    _set_active_ir_arch_name(_stArchName)

    self.consts = ConstValues()
    self.states = StateValues(version=version, kernel=kernel, kernelName=getKernelNameMin(kernel, self.debugConfig.splitGSU))
    # The scale scheme of the odd MIWaveTile dimensions: the kernel's one
    # decision, made here before anything is emitted.
    self.states.oddScaleScheme = oddScaleSchemes(kernel, self.states.kernelName)
    # Allocation capabilities stay fixed even when a GSU store branch temporarily
    # uses the ordinary policy. Execution hooks resolve that branch's policy.
    self.states.tileProcessing = TileProcessingSettings(supportsSubtileImpl=True)
    if isPersistent(kernel):
      _processingCls = type(Component.TileProcessingStrategy.find(self))
      self.states.tileProcessing = TileProcessingSettings(
        emitsParallelReductionSgprAliases=_processingCls.emitsParallelReductionSgprAliases,
        borrowsSrdWsInEpilogue=_processingCls.borrowsSrdWsInEpilogue,
        emitsWorkspaceReductionBpe=_processingCls.emitsWorkspaceReductionBpe,
        requiresWorkspaceReductionStorePath=_processingCls.requiresWorkspaceReductionStorePath,
        keepsConstantsInSgpr=_processingCls.keepsConstantsInSgpr,
        supportsSubtileImpl=_processingCls.supportsSubtileImpl,
      )
    # LDS swizzling for subtile bank-conflict avoidance (gfx950 only;
    # gfx1250 TDM uses a different LDS layout without swizzling).
    self.states.subtileLdsSwizzle = kernel.get("UseSubtileImpl", False) and isgfx950
    # Subtile iterate mode: DepthU * bpeGR > 1024B pad_interval limit.
    for tc in ("A", "B"):
      setattr(self.states, "subtileIterateMode%s" % tc, isSubtileIterateMode(kernel, tc))
    self.vgprs  = StateVgprs()
    self.sgprs  = collections.OrderedDict()
    self.kernelArgDefs = []
    self.codes  = CodeModules()
    self.labels = LabelManager()

    # external classes
    if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"] and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B"):
      self.exclasses.biasSumUnroll = Component.SumUnroll.find(self)
      assert self.exclasses.biasSumUnroll


    if kernel["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
      self.exclasses.activation.setUseCache(True)
    self.exclasses.activation.setGuard(not kernel["ProblemType"]["ActivationNoGuard"])
    self.exclasses.activation.setAlt(kernel["ActivationAlt"])

    self.states.asmCaps  = ti.getAsmCaps()
    self.states.archCaps = ti.getArchCaps()
    self.states.regCaps  = ti.getRegCaps()

    isa = kernel["ISA"]
    isaInfo = getattr(kernel, 'isaInfoMap', {}).get(isa) if hasattr(kernel, 'isaInfoMap') else None
    if isaInfo:
      # Rebuilt for the same reason as the deltas below: written in place, this
      # key would reach the cache the caps came from, so an xnack- kernel would
      # leave EnableXnackReplay=False behind for every later kernel in the
      # process -- including unqualified ones, which then lose their drains
      # without anything reporting it.
      self.states.archCaps = {**self.states.archCaps,
                              "EnableXnackReplay": isaInfo.archCaps["EnableXnackReplay"],
                              "MTypeNC": isaInfo.archCaps.get("MTypeNC", True)}

    # rocisa keys caps by ISA, so both gfx1250 ASIC revisions share one entry;
    # the build's arch name is the only signal here (empty for v1). Rebuild the
    # dict rather than mutate: some backends return the live cached cap dict.
    archName = globalParameters.get("StinkyTofuArchName") or ""
    archCapDeltas = archCapOverrides(archName).get("archCaps", {})
    if archCapDeltas:
      self.states.archCaps = {**self.states.archCaps, **archCapDeltas}

    self.asmAssert = Assert(self.states.laneSGPRCount, kernel["WavefrontSize"], self.db["EnableAsserts"])

    if kernel["UseSubtileImpl"]:
      applyLdsLayout(self, kernel)


    #print(self.states.a.tileInfo.getLocalSubtileId(1,0))

    #exit(1)

    self.states.tailloopInNll = kernel["TailloopInNll"]
    # PostLoopStoreInNll: fuse the fp4+UseSubtileImpl paired dwordx4 store into the
    # NLL. Solution-level gating already narrowed this to eligible configs; here we
    # just snapshot it and reset the per-kernel "already injected" flag.
    self.states.postLoopStoreInNll = kernel["PostLoopStoreInNll"]
    # Register allocation in force-apply mode may still settle an overflow verdict, so it stays deferred then.
    self.states.subtileOverflowIsFatal = (subtileOverflowIsFatal(kernel)
                                          and self.stinkyTofuRegisterAllocationMode(kernel) < 3)
    self.states.postLoopStoreInjected = False
    # Step 4b-2: set True once SrdD's value is computed before the main loop, so
    # the post-loop store-init emits only the C channel (D already done) instead
    # of the full C+D init. Reset per kernel; only the pre-main-loop D-hoist below
    # flips it on.
    self.states.postLoopSrdDHoisted = False
    hasMx = kernel["ProblemType"]["MXBlockA"] or kernel["ProblemType"]["MXBlockB"]
    usesTDM = kernel["enableTDMA"] or kernel["enableTDMB"]
    usesDTL = kernel["DirectToLdsA"] or kernel["DirectToLdsB"]
    # MX PAP on the canonical buffer-load path cannot afford the borrowed
    # stagger-state checkpoint. Current MX PAP configs use StaggerU=0 here.
    disableStaggerForMxPap = kernel["PrefetchAcrossPersistent"] and hasMx and not (usesTDM or usesDTL)
    # remove staggerU code for the following cases
    # - tailloopInNll (cannot support staggerU)
    # - StreamK + MX (not enough sgpr. gfx950 only for now)
    # - BufferLoad=0 (stagger uses SRD increment which only exists in buffer mode)
    # - MX PAP without TDM/DTL (not enough sgpr)
    # - workgroup cluster: staggerU offsets each WG's K start so WGs sharing the
    #   same B never request the same address at the same time, which defeats
    #   cross-WG multicast. Disable stagger so K phases stay aligned.
    # - PAP with TDM, ReuseAcrossPersistent, PrefetchGL2, A2AGemm
    self.states.staggerUCode = True
    if self.states.tailloopInNll or \
       not kernel["BufferLoad"] or \
       (isPersistent(kernel) and \
        hasMx and isgfx950) or \
       disableStaggerForMxPap or \
       kernel["UseSubtileImpl"] or \
       clusterEnabled(kernel["ClusterDim"]) or \
       (kernel["PrefetchAcrossPersistent"] and kernel["TDMInst"] == 3) or \
       kernel.get("ReuseAcrossPersistent", 0) or \
       kernel["PrefetchGL2"] > 0 or \
       kernel["ProblemType"]["FusedA2A"] == "A2AGemm":
      self.states.staggerUCode = False
    
    self.states.tailloopInNllmaxUnit = 1
    if self.states.tailloopInNll:
      tluA = kernel["ProblemType"]["TLUA"]
      tluB = kernel["ProblemType"]["TLUB"]
      bpeGRA = kernel["ProblemType"]["DataTypeA"].numBytes()
      bpeGRB = kernel["ProblemType"]["DataTypeB"].numBytes()
      grvwa = kernel["GlobalReadVectorWidthA"]
      grvwb = kernel["GlobalReadVectorWidthB"]
      asem = kernel["AssertSummationElementMultiple"]
      unitA = 1
      unitB = 1
      if ((not tluA) and (bpeGRA * asem < 4) and grvwa > 1):
        unitA = int(4 / (bpeGRA * asem))
      if ((not tluB) and (bpeGRB * asem < 4) and grvwb > 1):
        unitB = int(4 / (bpeGRB * asem))
      self.states.tailloopInNllmaxUnit = max(unitA, unitB)

    # Only assembly supports scheduling
    if kernel["KernelLanguage"] == "Assembly":
      self.states.scheduleGlobalRead = kernel["ScheduleGlobalRead"] \
          and kernel["PrefetchGlobalRead"]
      self.states.scheduleLocalWrite = kernel["ScheduleLocalWrite"] \
          and kernel["PrefetchGlobalRead"]
      self.states.scheduleIterAlg = kernel["_ScheduleIterAlg"]
    else:
      self.states.scheduleGlobalRead = 0
      self.states.scheduleLocalWrite = 0
      self.states.scheduleIterAlg = 0

    self.states.actualSummationLoops = kernel["ProblemType"]["NumIndicesSummation"]
    self.states.otherSummationLoops  = self.states.actualSummationLoops-1
    self.states.otherSummations      = kernel["ProblemType"]["NumIndicesSummation"]-1 # not loops but summations vars

    # enable scheduling GR (in LWcode for PGR2) over barrier sync
    self.states.scheduleGROverBarrier = kernel["ScheduleGROverBarrier"]

    # doShadowInit performs initialization in the 'shadow' of the global mem prefetch
    # TODO re-enable..
    if not kernel["ForceDisableShadowInit"] and not kernel["UseSubtileImpl"] \
       and kernel["ProblemType"]["FusedA2A"] != "A2AGemm":
      if kernel["PrefetchGlobalRead"]:
        if self.states.actualSummationLoops == 1:
          self.states.doShadowInit = 2 # 2 is both store setup and initC
        else:
          # can't do shadow initC with multiple summation since this resets the ValuC counters
          # on each unroll iteration.
          self.states.doShadowInit = 1 # 1 is just store setup

    self.states.indexChars = []
    for i in range(0, len(INDEX_CHARS)):
      self.states.indexChars.append(INDEX_CHARS[i])
    self.states.indexChars[kernel["ProblemType"]["Index0"]] \
        = "0" + self.states.indexChars[kernel["ProblemType"]["Index0"]]
    self.states.indexChars[kernel["ProblemType"]["Index1"]] \
        = "1" + self.states.indexChars[kernel["ProblemType"]["Index1"]]
    self.states.unrollIdx = kernel["ProblemType"]["NumIndicesSummation"]-1
    self.states.unrollChar = \
        self.states.indexChars[kernel["ProblemType"]["IndicesSummation"][\
        self.states.unrollIdx]]
    self.states.tileChar0 = self.states.indexChars[kernel["ProblemType"]["Index0"]]
    self.states.tileChar1 = self.states.indexChars[kernel["ProblemType"]["Index1"]]

    """
    if kernel["ProblemType"]["Tensor0"]==0:
      kernel["ThreadTileA"] = kernel["ThreadTile0"]
      kernel["ThreadTileB"] = kernel["ThreadTile1"]
      kernel["SubGroupA"] = kernel["SubGroup0"]
      kernel["SubGroupB"] = kernel["SubGroup1"]
      kernel["MacroTileA"] = kernel["MacroTile0"]
      kernel["MacroTileB"] = kernel["MacroTile1"]
    else:
      kernel["ThreadTileB"] = kernel["ThreadTile0"]
      kernel["ThreadTileA"] = kernel["ThreadTile1"]
      kernel["SubGroupB"] = kernel["SubGroup0"]
      kernel["SubGroupA"] = kernel["SubGroup1"]
      kernel["MacroTileB"] = kernel["MacroTile0"]
      kernel["MacroTileA"] = kernel["MacroTile1"]
    """

    """
    # original parameters
    NumLoadsCoalesced -> NumLoadsPerpendicular
    # new intermediate parameters
    numReadsTile # nrt
    numReadsUnroll # nru
    numWritesCoal # nwc
    numWritesPerp # nwp
    numWritesCoalVecComp # nwvc
    numWritesPerpVecComp # nwvp
    """

    if kernel["EnableMatrixInstruction"] and kernel["LocalReadVectorWidthA"] >= kernel["MIInputPerThread"]:
      WLR = int(max(kernel["LocalReadVectorWidthA"]//kernel["MIInputPerThread"], 1))
      self.states.numItersPLR = kernel["PrefetchLocalRead"]%(kernel["LoopIters"]//WLR)
    else:
      self.states.numItersPLR = kernel["PrefetchLocalRead"]%(kernel["LoopIters"])

    if kernel["ClusterLocalRead"]:
      self.states.numVgprBuffer = kernel["LoopIters"]
    else:
      self.states.numVgprBuffer = kernel["PrefetchLocalRead"] + 1

    # GIR's slots and the Valu allocation must come from the same cached θ/S.
    # Widths stay per operand.  vgprAllocationImplClassic applies them; a max
    # across operands would size every ring to the widest one.
    self.states.loopModelRegBufferWidths = loopModelRegBuffers(self, kernel)
    self.states.loopModelValuVgprs = loopModelValuRegs(self, kernel)
    self.states.loopModelRegisterLayout = loopModelRegisterLayout(self, kernel)

    if kernel["ClusterLocalRead"]:
      self.states.numVgprBufferPackA = kernel["LoopIters"]
      self.states.numVgprBufferPackB = kernel["LoopIters"]
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.numVgprBufferPackMXSA = kernel["LoopIters"]
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.numVgprBufferPackMXSB = kernel["LoopIters"]
    else:
      self.states.numVgprBufferPackA = self.states.numItersPLR + 1
      self.states.numVgprBufferPackB = self.states.numItersPLR + 1
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.numVgprBufferPackMXSA = self.states.numItersPLR + 1
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.numVgprBufferPackMXSB = self.states.numItersPLR + 1

    if kernel["enableLDSTrA"]:
      self.states.numVgprBufferPackA = 0

    if kernel["enableLDSTrB"]:
      self.states.numVgprBufferPackB = 0

    # TODO load sub-vector
    vwa = kernel["GlobalReadVectorWidthA"]
    vwb = kernel["GlobalReadVectorWidthB"]
    if kernel["ProblemType"]["MXBlockA"]:
      vwmxsa = kernel["GlobalReadVectorWidthMXSA"]
    if kernel["ProblemType"]["MXBlockB"]:
      vwmxsb = kernel["GlobalReadVectorWidthMXSB"]
    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
      vwm = kernel["GlobalReadVectorWidthMetadata"]

    # force lrvwTile = 1 for numBytes >= 4 + MIInputPerThread > 1
    # Exempt from forcing lrvwTile=1:
    #   - MFMA-based XF32 emulation (gfx950): pack code already handles lrvwTile > 1
    #   - CMS kernels: schedules are designed with lrvwTile > 1 and manage pack-code placement explicitly
    #   - WMMA_V3 XF32 emulation (gfx1250): local reads swap vgprs after read and the scheduler
    #     drains dependent local reads before the pack code, so lrvwTile > 1 is supported
    isCMS = kernel["UseCustomMainLoopSchedule"]
    isMfmaXf32 = kernel["UseMFMAF32XEmulation"]
    miInputPerThreadA = kernel["MIInputPerThread"] if kernel["EnableMatrixInstruction"] else 1
    miInputPerThreadB = kernel["MIInputPerThreadB"] if kernel["EnableMatrixInstruction"] else 1
    forceLrvwTile1A = force_lrvw_tile_one(
      kernel["ProblemType"]["MacDataTypeA"].numBytes(),
      kernel["EnableMatrixInstruction"], miInputPerThreadA,
      kernel["UseF32XEmulation"], isMfmaXf32, isCMS,
      self.states.asmCaps["HasWMMA_V3"])
    # LDSTr: ds_read_tr delivers one tile row per lane per instruction, so the
    # tile-direction width of a single local read is 1 regardless of VectorWidthA
    # (LocalRead issues VectorWidthA separate reads, one per row of a VW-group).
    # Tracking VectorWidthA here would switch on the software pack path -- ValuPack
    # VGPRs, v_perm transposes, the shrunken numVgprValu below -- which is exactly
    # what the hardware transpose replaces, and whose VGPRs are deliberately not
    # allocated when enableLDSTr is set (see vgprAllocationImplClassic).
    if kernel["enableLDSTrA"]:
      self.states.lrvwTileA = 1
    else:
      self.states.lrvwTileA = effective_lrvw_tile(
        kernel["VectorWidthA"], kernel["UnrollMajorLDSA"],
        kernel["ProblemType"]["MacDataTypeA"].numBytes(),
        kernel["EnableMatrixInstruction"], miInputPerThreadA,
        kernel["UseF32XEmulation"], isMfmaXf32, isCMS,
        self.states.asmCaps["HasWMMA_V3"])
    forceLrvwTile1B = force_lrvw_tile_one(
      kernel["ProblemType"]["MacDataTypeB"].numBytes(),
      kernel["EnableMatrixInstruction"], miInputPerThreadB,
      kernel["UseF32XEmulation"], isMfmaXf32, isCMS,
      self.states.asmCaps["HasWMMA_V3"])
    if kernel["enableLDSTrB"]:
      self.states.lrvwTileB = 1
    else:
      self.states.lrvwTileB = effective_lrvw_tile(
        kernel["VectorWidthB"], kernel["UnrollMajorLDSB"],
        kernel["ProblemType"]["MacDataTypeB"].numBytes(),
        kernel["EnableMatrixInstruction"], miInputPerThreadB,
        kernel["UseF32XEmulation"], isMfmaXf32, isCMS,
        self.states.asmCaps["HasWMMA_V3"])

    if kernel["ProblemType"]["MXBlockA"]:
      if ((self.states.asmCaps["HasWMMA_V3"] and kernel["MXScaleFormat"] == "InMemorySwizzle")
          or (not kernel["UnrollMajorLDSMXSA"] and not forceLrvwTile1A)):
        self.states.lrvwTileMXSA = kernel["VectorWidthA"]
      else:
        self.states.lrvwTileMXSA = 1

    if kernel["ProblemType"]["MXBlockB"]:
      if ((self.states.asmCaps["HasWMMA_V3"] and kernel["MXScaleFormat"] == "InMemorySwizzle")
          or (not kernel["UnrollMajorLDSMXSB"] and not forceLrvwTile1B)):
        self.states.lrvwTileMXSB = kernel["VectorWidthB"]
      else:
        self.states.lrvwTileMXSB = 1

    # DirectToVgpr + pack (v_perm)
    self.states.packDTVA = kernel["DirectToVgprA"] and self.states.lrvwTileA > 1 and kernel["MIInputPerThread"] > 1
    self.states.packDTVB = kernel["DirectToVgprB"] and self.states.lrvwTileB > 1 and kernel["MIInputPerThread"] > 1

    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
      if kernel["ClusterLocalRead"]:
        self.states.numVgprBufferPackMetadata = kernel["LoopIters"]
      else:
        self.states.numVgprBufferPackMetadata = self.states.numItersPLR + 1
      # Same reasoning as enableLDSTrA/B above: ds_load_tr8_b64 delivers one metadata
      # tile row per lane per instruction, so a single local read is 1 wide in the tile
      # direction whatever VectorWidthMetadata is. Tracking VectorWidthMetadata here
      # would switch on the software pack path that the hardware transpose replaces.
      if kernel.get("enableLDSTrMetadata", False):
        self.states.lrvwTileMetadata = 1
      elif not kernel["UnrollMajorLDSMetadata"]:
        self.states.lrvwTileMetadata = kernel["VectorWidthMetadata"]
      else:
        self.states.lrvwTileMetadata = 1
      if self.states.lrvwTileMetadata > 1:
        self.states.numVgprBufferPackB = 1

    if self.states.lrvwTileA > 1 and (kernel["ProblemType"]["MacDataTypeA"].isHalf() or kernel["ProblemType"]["MacDataTypeA"].isBFloat16() or \
      kernel["ProblemType"]["MacDataTypeA"].isInt8() or kernel["ProblemType"]["MacDataTypeA"].is8bitFloat()):
      self.states.numVgprBufferPackA = 1
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.numVgprBufferPackMXSA = 1

    if self.states.lrvwTileB > 1 and (kernel["ProblemType"]["MacDataTypeB"].isHalf() or kernel["ProblemType"]["MacDataTypeB"].isBFloat16() or \
      kernel["ProblemType"]["MacDataTypeB"].isInt8() or kernel["ProblemType"]["MacDataTypeB"].is8bitFloat()):
      self.states.numVgprBufferPackB = 1
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.numVgprBufferPackMXSB = 1

    self.states.lrvwUnrollA = effective_lrvw_unroll(
      kernel["LocalReadVectorWidthA"], kernel["UnrollMajorLDSA"])
    if kernel["ProblemType"]["MXBlockA"]:
      self.states.lrvwUnrollMXSA = 1

    self.states.lrvwUnrollB = effective_lrvw_unroll(
      kernel["LocalReadVectorWidthB"], kernel["UnrollMajorLDSB"])
    if kernel["ProblemType"]["MXBlockB"]:
      self.states.lrvwUnrollMXSB = 1

    if kernel["ProblemType"]["MXBlockA"]:
      self.states.lrvwUnrollMXSA = effective_lrvw_unroll(
        kernel["LocalReadVectorWidthMXS"], kernel["UnrollMajorLDSMXSA"])

    if kernel["ProblemType"]["MXBlockB"]:
      self.states.lrvwUnrollMXSB = effective_lrvw_unroll(
        kernel["LocalReadVectorWidthMXS"], kernel["UnrollMajorLDSMXSB"])

    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
      if kernel["UnrollMajorLDSMetadata"]:
        self.states.lrvwUnrollMetadata = kernel["MIInputPerThreadMetadata"]
      else:
        self.states.lrvwUnrollMetadata = 1

    # Wider LocalRead
    if kernel["EnableMatrixInstruction"]:
      self.states.numReadsIterCoalescedA = ceil(self.states.lrvwUnrollA / kernel["MIInputPerThreadA"])
      self.states.numReadsIterCoalescedB = ceil(self.states.lrvwUnrollB / kernel["MIInputPerThreadB"])
    else:
      self.states.numReadsIterCoalescedA = self.states.lrvwUnrollA // kernel["NumDotElements"] if kernel["UseDotInstruction"] else 1
      self.states.numReadsIterCoalescedB = self.states.lrvwUnrollB // kernel["NumDotElements"] if kernel["UseDotInstruction"] else 1
    self.states.numIterPerCoalescedReadA = max(1,self.states.numReadsIterCoalescedA//kernel["InnerUnroll"])
    self.states.numIterPerCoalescedReadB = max(1,self.states.numReadsIterCoalescedB//kernel["InnerUnroll"])
    self.states.numReadsIterCoalescedMXSA  = 1
    self.states.numIterPerCoalescedReadMXSA = max(1, self.states.numReadsIterCoalescedMXSA // kernel["InnerUnroll"])
    self.states.numReadsIterCoalescedMXSB  = 1
    self.states.numIterPerCoalescedReadMXSB = max(1, self.states.numReadsIterCoalescedMXSB // kernel["InnerUnroll"])

    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
      if kernel["EnableMatrixInstruction"]:
        self.states.numReadsIterCoalescedMetadata = ceil(self.states.lrvwUnrollMetadata / kernel["MIInputPerThreadMetadata"])
      else:
        self.states.numReadsIterCoalescedMetadata = 1
    else:
      self.states.numReadsIterCoalescedMetadata  = 1
    self.states.numIterPerCoalescedReadMetadata = max(1,self.states.numReadsIterCoalescedMetadata // kernel["InnerUnroll"])

    if kernel["_ScheduleIterAlg"] == 3 or kernel["_ScheduleIterAlg"] == 2:
      self.states.numMfmaPerIter = kernel["MIWaveTile"][0] * kernel["MIWaveTile"][1] * kernel["InnerUnroll"]
      if kernel["ProblemType"]["DataType"].isComplex(): self.states.numMfmaPerIter *= 4
      elif kernel["UseF32XEmulation"]: self.states.numMfmaPerIter *= 3

    if kernel["ForceUnrollSubIter"]:
      kernel["LoopIters"] = kernel["numSubTiles"] * kernel["numSubTiles"]
      self.states.numMfmaPerIter = self.states.numMfmaPerIter//kernel["LoopIters"]
      self.states.numItersPLR = 1
      # All sub-iterations share a single ds_read load into one buffer.
      # Use numVgprBuffer=1 so m = u % 1 = 0 for all sub-iters,
      # ensuring MFMAs always reference the loaded buffer (X0).
      self.states.numVgprBuffer = 1
      self.states.numVgprBufferPackA = 1
      self.states.numVgprBufferPackB = 1
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.numVgprBufferPackMXSA = 2
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.numVgprBufferPackMXSB = 2
      if kernel["enableLDSTrA"]:
        self.states.numVgprBufferPackA = 0
      if kernel["enableLDSTrB"]:
        self.states.numVgprBufferPackB = 0

    # set number of LDS Block
    self.states.numLDSBlk = kernel["NumLdsBlk"]
    # use inc to switch Lds Buffers (instead of using xor); the subtile path steps through its
    # buffers itself (SubtileLdsBuffers)
    self.states.IncLdsBufSwitch = kernel["NumLdsBlk"] >= 3 and not kernel["UseSubtileImpl"]
    # oneBufferScheduling
    self.states.oneBufferScheduling = (kernel["1LDSBuffer"]) or \
                                      ((kernel["DirectToLdsA"] or kernel["DirectToLdsB"]) and \
                                       self.states.numLDSBlk == kernel["PrefetchGlobalRead"])
    # common sgprSwap
    # enable it for the following case.
    #  DTLA+B + numLDSBlk==2 + (not EPS) + (not sparse) + (MX or (StoreSwapAddr and (not CMS))
    self.states.useCommonSgprSwap = False
    if kernel["DirectToLds"] == 1 and self.states.numLDSBlk == 2 and \
       (not kernel["ExpandPointerSwap"]) and (not kernel["ProblemType"]["Sparse"]) and \
       ((kernel["ProblemType"]["MXBlockA"] or kernel["ProblemType"]["MXBlockB"]) or \
         kernel["StoreSwapAddr"] and not kernel["UseCustomMainLoopSchedule"]):
      self.states.useCommonSgprSwap = True
    # set memory token by LDS buffer setting
    self.states.memTokenLdsBufferMeta = 4
    self.states.localReadSideOrder = self._dcpThickThinIssueOrder(kernel)
    # Collapse legacy stages for 1LDSBuffer or a per-tensor single-buffered side;
    # per-tensor DCP tokens are installed below.
    if kernel["1LDSBuffer"] or decoupledSingleBuffered(kernel):
      self.states.memTokenLdsBuffer0 = 0
      self.states.memTokenLdsBuffer1 = 0
      self.states.memTokenLdsSplit = [[1, 2], [1, 2]]
    else:
      self.states.memTokenLdsBuffer0 = 0
      self.states.memTokenLdsBuffer1 = 1
      # [bufferParity][half]; half-0 reuses buffer token so MXSA/MXSB share it
      self.states.memTokenLdsSplit = [[self.states.memTokenLdsBuffer0, 2], [self.states.memTokenLdsBuffer1, 6]]
    if kernel["TDMPlusLdsBuf"] == 1:
      # Rotating tokens (see _nextLdsToken) reach numLDSBlk-1, so memTokenLdsSplit needs one row per
      # physical buffer (indexing row 2 of the 2-row table above is out of range),
      # and buffer token 2 would otherwise collide with that table's half-1 token
      # for buffer 0 -- the barrier pass would then treat writes to buffer 2 and
      # reads of buffer 0's second half as the same resource. Renumber the half-1
      # tokens into a block disjoint from the buffer tokens (0..numLDSBlk-1) and
      # from memTokenLdsBufferMeta, so every token names exactly one LDS region.
      # The 2-buffer numbering above is left untouched so existing TDMSplit
      # kernels keep their token stream byte-for-byte.
      splitBase = self.states.memTokenLdsSplitBase
      half1Tokens = [splitBase + blk for blk in range(self.states.numLDSBlk)]
      reserved = set(range(self.states.numLDSBlk)) | {self.states.memTokenLdsBufferMeta}
      assert not (set(half1Tokens) & reserved), \
        "TDMSplit half-1 tokens %s alias the buffer/metadata tokens %s; raise memTokenLdsSplitBase(%u)" \
        % (half1Tokens, sorted(reserved), splitBase)
      self.states.memTokenLdsSplit = \
        [[blk, half1Tokens[blk]] for blk in range(self.states.numLDSBlk)]
    # Separate A/B tokens let wait-count insertion relax the thick gate independently.
    _dcpGate = decoupledThickGateRelaxation(kernel)
    if _dcpGate is not None and _dcpGate.mechanism == DCP_THICK_GATE_TOKENS:
      _, numLdsBlkA, numLdsBlkB = decouplePGRBlocks(kernel)
      self.states.memTokenLdsDcp = {
        "A": [0, 1 if numLdsBlkA > 1 else 0],
        "B": [2, 3 if numLdsBlkB > 1 else 2],
      }
      self.states.dcpTokenGate = True
      self.states.ldsReadTokenIdxA = self.states.memTokenLdsDcp["A"][0]
      self.states.ldsReadTokenIdxB = self.states.memTokenLdsDcp["B"][0]
      self.states.ldsTensorTokenIdxA = self.states.memTokenLdsDcp["A"][0]
      self.states.ldsTensorTokenIdxB = self.states.memTokenLdsDcp["B"][0]
    # Epilogue scratch must not alias a TDM/PAP token: otherwise scheduling
    # its LDS stores drains unrelated prefetched tensor loads.
    self.states.memTokenEpilogue = self.states.memTokenLdsBuffer0
    if kernel.get("_SeparateEpilogueLds", False):
      usedTokens = set(range(self.states.numLDSBlk)) | {self.states.memTokenLdsBufferMeta}
      usedTokens.update(token for row in self.states.memTokenLdsSplit for token in row)
      if self.states.dcpTokenGate:
        usedTokens.update(token for row in self.states.memTokenLdsDcp.values() for token in row)
      self.states.memTokenEpilogue = max(usedTokens) + 1
    self.states.ldsReadTokenIdx = self.states.memTokenLdsBuffer0
    self.states.ldsTensorTokenIdx = self.states.memTokenLdsBuffer0
    self.states.ldsDirectToLDSTokenIdx = self.states.memTokenLdsBuffer0
    self.states.ldsWriteTokenIdx = self.states.memTokenLdsBuffer0
    self.states.lockLdsReadTokenSwap = False
    self.states.useGirFrame = girFrameApplies(kernel, self.states.numLDSBlk,
                                              self.states.dcpTokenGate)
    # Kept off self.states, which is restored between body copies and would drop earlier copies' edges.
    self.girEdges = []

    # NamedTuple is immutable
    class intermediateTPValues(NamedTuple):
      numReadsTile: int = -1
      numReadsUnroll: int = -1
      readTileDimVector: bool = False
      writeTileDimComponents: bool = False
      numWritesCoalVecComp: int = -1
      numWritesPerpVecComp: int = -1
      # convert tile/unroll to para/perp
      numReadsCoalVecComp: int = -1
      numReadsPerpVecComp: int = -1

    def readWriteVectors(mat, vw, kernel):
      ########################################
      # read vectors or vector components
      ########################################
      # Two dim: tile and unroll
      if kernel["ProblemType"]["TLU%s"%mat]: # NT no transpose
        numReadsTile = kernel["NumLoadsCoalesced%s"%mat]
        numReadsUnroll = kernel["NumLoadsPerpendicular%s"%mat]
        readTileDimVector = True # Vector
      else: # TN yes transpose
        numReadsTile = kernel["NumLoadsPerpendicular%s"%mat]
        numReadsUnroll = kernel["NumLoadsCoalesced%s"%mat]
        readTileDimVector = False # Scalar

      numReadsCoalVecComp   = vw
      numReadsPerpVecComp   = 1

      ########################################
      # write vectors or vector components
      ########################################
      if kernel["ProblemType"]["TLU%s"%mat] != kernel["UnrollMajorLDS%s"%mat]: # NT no transpose
        writeTileDimComponents = False # Vector
        # writeCoal indicates writes should be done in the coal dim or else perp
        numWritesCoalVecComp = vw
        numWritesPerpVecComp = 1
      else: # TN yes transpose
        writeTileDimComponents = True
        numWritesCoalVecComp = 1
        numWritesPerpVecComp = vw

      return intermediateTPValues(numReadsTile, numReadsUnroll, readTileDimVector, \
        writeTileDimComponents, numWritesCoalVecComp, numWritesPerpVecComp, \
        numReadsCoalVecComp, numReadsPerpVecComp)

    itP = dict()
    itP["A"] = readWriteVectors("A", vwa, kernel)
    itP["B"] = readWriteVectors("B", vwb, kernel)

    self.getTensorParameters(tensorParametersA, kernel, itP, "A")
    self.getTensorParameters(tensorParametersB, kernel, itP, "B")

    tensorParametersA["PackedIndices"] = kernel["PackedC%uIndicesX"%tensorParametersA["tile01Idx"]]
    tensorParametersB["PackedIndices"] = kernel["PackedC%uIndicesX"%tensorParametersB["tile01Idx"]]

    tensorParametersMXSA = None
    if kernel["ProblemType"]["MXBlockA"]:
      itP["MXSA"] = readWriteVectors("MXSA", vwmxsa, kernel)
      tensorParametersMXSA = {}
      self.getTensorParameters(tensorParametersMXSA, kernel, itP, "MXSA")
      tensorParametersMXSA["PackedIndices"] = kernel["PackedC%uIndicesX"%tensorParametersMXSA["tile01Idx"]]
      tensorParametersA["MX"] = tensorParametersMXSA

    tensorParametersMXSB = None
    if kernel["ProblemType"]["MXBlockB"]:
      itP["MXSB"] = readWriteVectors("MXSB", vwmxsb, kernel)
      tensorParametersMXSB = {}
      self.getTensorParameters(tensorParametersMXSB, kernel, itP, "MXSB")
      tensorParametersMXSB["PackedIndices"] = kernel["PackedC%uIndicesX"%tensorParametersMXSB["tile01Idx"]]
      tensorParametersB["MX"] = tensorParametersMXSB

    tensorParametersM = None
    tensorParametersA["tpsMetadata"] = None
    tensorParametersB["tpsMetadata"] = None

    if kernel["ProblemType"]["Sparse"]:
      kernel["NumTotalPackedLoadsMetadata"] = kernel.get("NumTotalPackedLoadsMetadata", -1)
      if not kernel["DirectToVgprSparseMetadata"]:
        itP["Metadata"] = readWriteVectors("Metadata", vwm, kernel)
        tensorParametersM = {}
        self.getTensorParameters(tensorParametersM, kernel, itP, "Metadata")
        tensorParametersM["localReadOffset"] = 0
        tensorParametersM["PackedIndices"] = kernel["PackedC%uIndicesX"%tensorParametersM["tile01Idx"]]
        if  kernel["ProblemType"]["Sparse"] == 2:
          tensorParametersB["tpsMetadata"] = tensorParametersM
        else:
          tensorParametersA["tpsMetadata"] = tensorParametersM

    # init these here in case some kernel pieces are disabled for performance exploration:
    tensorParametersA["localReadOffset"] = 0
    tensorParametersB["localReadOffset"] = 0

    # DirectToVgpr + input conversion
    self.states.convDTVA = kernel["DirectToVgprA"] and kernel["ConvertAfterDS"] and tensorParametersA["bpe"] > tensorParametersA["bpeGR"]
    self.states.convDTVB = kernel["DirectToVgprB"] and kernel["ConvertAfterDS"] and tensorParametersB["bpe"] > tensorParametersB["bpeGR"]

    #---
    # Internal optimization and debug controls.
    # These have a default which is almost always faster so don't make a full-blown YAML parm
    # But have a control here so we can disable for debugging and also easily tell
    # which parts of the code were changed to support the new mode.
    self.states.globalReadIncsUseVgpr = False if kernel["BufferLoad"] else True

    # If True, GRO are expressed as offsets from the beginning of the macro-tile, and the SRD
    # is set to the beginning of the macro-tile.
    # If False, GRO are expressed as offsets from the beginning of the lowest 2 dimensions
    # in the tensor.
    # True can allow Buffer-Based logic to have significantly higher range and handle larger tensors
    # groOffsetInMacroTile doesn't work with pointer-shift because it sets the SRD to point to the
    # start of the macro-tile - if we overhang by small number of elements (<GRVW) then can't shift
    # back to get all the data.
    # groOffsetInMacroTile doesn't work with packed dims since these need to set SRD to the tensor base
    # then extract the packed dimensions from the flattened index (including the workgroup) and scale by strides
    # - the index is per-work-item so can't put work-group into the SRD
    if len(kernel["PackedC0IndicesX"])==1 and len(kernel["PackedC1IndicesX"])==1 and kernel["BufferLoad"]:
      self.states.groOffsetInMacroTile = 1
    else:
      self.states.groOffsetInMacroTile = 0

    # use 64-bit buffer limit shadow register
    # but not implemented or tested
    self.states.use64bShadowLimit = kernel["Use64bShadowLimit"] and kernel["BufferLoad"]
    # Keep gfx950's dedicated MX shadow-limit switch, but match legacy gfx1250
    # behavior where MX tensors share the same shadow-limit mode as A/B.
    if isgfx950:
      self.states.use64bShadowLimitMX = kernel["Use64bShadowLimitMX"] and kernel["BufferLoad"]
    else:
      self.states.use64bShadowLimitMX = self.states.use64bShadowLimit

    # Check if the address setup code for LWA and GRO causes register growth.
    # This is not an error condition but bears further investigation.
    # Realistically we just have the GlobalToLocal VGPRs, all else is growth.
    self.states.preventVgprOverflowDuringNewTile = 0 and not self.debugConfig.forceGenerateKernel

    # For Beta:
    # Rather than waiting for all loads to finish with s_waitcnt vmcnt(0), interleave
    # appropriate vmcnts into the stores so they issue as loads become available
    self.states.interleaveStoreVmcnt = (not kernel["GroupLoadStore"]) and kernel["BufferStore"]

    # if >0, shift the start of the SRD left by specified #elements (not bytes)
    # Gives pointer shift some room to move left, even into the previous macro-tile
    # This slightly reduces the range of the GRO since they have to include the offset
    # Pointer shift still cannot be used with very small matrices < GRVW
    self.states.srdShiftLeft["A"] = kernel["GlobalReadVectorWidthA"] if not kernel["UseSubtileImpl"] else 0
    self.states.srdShiftLeft["B"] = kernel["GlobalReadVectorWidthB"] if not kernel["UseSubtileImpl"] else 0
    if kernel["ProblemType"]["MXBlockA"]:
      # use MXS version for gfx950 only
      self.states.srdShiftLeft["MXSA"] = kernel["GlobalReadVectorWidthMXSA"] if isgfx950 and not kernel["UseSubtileImpl"] else kernel["GlobalReadVectorWidthA"]
    if kernel["ProblemType"]["MXBlockB"]:
      # use MXS version for gfx950 only
      self.states.srdShiftLeft["MXSB"] = kernel["GlobalReadVectorWidthMXSB"] if isgfx950 and not kernel["UseSubtileImpl"] else kernel["GlobalReadVectorWidthB"]
    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
      self.states.srdShiftLeft["Metadata"] = kernel["GlobalReadVectorWidthMetadata"]

    # checkGRO requires useSgprForGRO=0 so that code allocates and uses
    # the VGPRs that are used for the GRO offset checking
    assert not (kernel["_UseSgprForGRO"] and self.states.checkGRO)

    self.states.doubleVgpr = False
    if self.states.archCaps["ArchAccUnifiedRegs"] or (kernel["WavefrontSize"] == 32):
      self.states.doubleVgpr = True

    if kernel["EnableMatrixInstruction"]:
      if (kernel["ProblemType"]["DataType"].MIOutputTypeNameAbbrev() == 'f64') and not (self.states.asmCaps["HasMFMA_f64"] or self.states.asmCaps["HasWMMA_V3_f64"]):
        raise RuntimeError("FP64 MatrixInstruction not supported for {0}".format(self.states.version))
      elif not ( self.states.asmCaps["HasMFMA"] or self.states.asmCaps["HasWMMA"]):
        raise RuntimeError("MatrixInstruction not supported for {0}".format(self.states.version))

      if kernel.get("MFMA_BF16_1K") and not self.states.asmCaps["HasMFMA_bf16_1k"]:
        raise RuntimeError("BF16_1k MatrixInstruction not supported for {0}".format(self.states.version))

      # Modification: Add "HasSWMMAC" to asmCaps for wave-32. Separatlly check for SMFMA and SWMMAC.
      if kernel["ProblemType"]["Sparse"]:
        if kernel["WavefrontSize"] == 32 and not self.states.asmCaps["HasSWMMAC"]:
          raise RuntimeError("Sparse MatrixInstruction SWMMAC not supported for {0}".format(self.states.version))
        if kernel["WavefrontSize"] == 64 and not self.states.asmCaps["HasSMFMA"]:
          raise RuntimeError("Sparse MatrixInstruction SMFMA not supported for {0}".format(self.states.version))

      if (kernel["EnableF32XdlMathOp"] and kernel["ProblemType"]["F32XdlMathOp"].isXFloat32() and (not self.states.asmCaps["HasMFMA_xf32"])):
        if not kernel["UseF32XEmulation"]:
          raise RuntimeError("XF32 MatrixInstruction not supported for {0}".format(self.states.version))

    if not self.states.asmCaps["HasDirectToLds"]:
      kernel["DirectToLdsA"] = False
      kernel["DirectToLdsB"] = False
      kernel["LocalWriteUseSgprA"] = False # Requires DirectToLdsA
      kernel["LocalWriteUseSgprB"] = False # Requires DirectToLdsB

    if kernel["ProblemType"]["Sparse"] and not (kernel["DirectToVgprSparseMetadata"] or kernel["DirectToLdsMetadata"]):
      kernel["LocalWriteUseSgprMetadata"] = False

    # GSU whose atomic target is the BF16 D tensor itself rather than an fp32
    # staging workspace (GlobalSplitUAlgorithm AtomicDest). Accumulation is done
    # by buffer_atomic_pk_add_bf16 on packed element pairs.
    self.states.useAtomicPkAddBF16 = kernel["GlobalSplitUAlgorithm"] == "AtomicDest"

    # The inst HasAtomicAdd is using is not compatible with int32.
    self.states.useAtomicAdd = (self.states.asmCaps["HasAtomicAdd"] and kernel["ProblemType"]["ComputeDataType"].isSingle()) and \
                        (kernel["_GlobalAccumulation"] == 'SingleBuffer')

    # Capability-neutral mixed-precision MAC. The v_fma_mix_f32 vs v_mad_mix_f32
    # choice now lives in rocisa's VMixMacF32 ctor (asmCaps-driven); the writer no
    # longer hard-selects the opcode by capability.
    self.states.mixinst = VMixMacF32


    self.states.bpeA = self.states.bpr * kernel["ProblemType"]["MacDataTypeA"].numRegisters()
    self.states.bpeB = self.states.bpr * kernel["ProblemType"]["MacDataTypeB"].numRegisters()
    self.states.bpeE = int(self.states.bpr * kernel["ProblemType"]["DataTypeE"].numRegisters())
    # bpeGate: prolog gate-load default bpe. Multi-dtype dispatcher unconditionally
    # overrides per-branch (see GlobalWriteBatch FMA dispatcher), so the default only
    # matters for single-dtype and the fallback path. Pick list[0] when set, else dest.
    _useGate = kernel["ProblemType"].get("UseGateResidual", False)
    _gateList = kernel["ProblemType"].get("GateResidualDataTypeList", []) if _useGate else []
    _bpeGateDtype = _gateList[0] if _gateList else kernel["ProblemType"]["DestDataType"]
    self.states.bpeGate = max(1, int(self.states.bpr * _bpeGateDtype.numRegisters()))
    self.states.bpeCinternal = int(self.states.bpr * kernel["ProblemType"]["ComputeDataType"].numRegisters())

    self.states.bpeCexternalGSU1 = int(self.states.bpr * kernel["ProblemType"]["DestDataType"].numRegisters())
    self.states.bpeCexternal = self.states.bpeCexternalGSU1
    if kernel["GlobalSplitU"] > 0 and kernel["_GlobalAccumulation"] and kernel["_GlobalAccumulation"] != 'PartialsBuffer':
      self.states.bpeCexternal = self.states.bpeCinternal


    # special case for wmma h and b
    if (kernel["EnableMatrixInstruction"]
            and self.states.asmCaps["HasWMMA_V1"]
            and (kernel["ProblemType"]["ComputeDataType"].numRegisters() == 0.5)):
        self.states.bpeCinternal = 4
        if kernel["_GlobalAccumulation"]:
            self.states.bpeCexternal = 2

    self.states.HHH_WMMA = kernel["EnableMatrixInstruction"] \
                                and self.states.asmCaps["HasWMMA"] \
                                and kernel["ProblemType"]["DestDataType"].isHalf() \
                                and (not kernel["ProblemType"]["HighPrecisionAccumulate"])

    # HPA not allowed in dgemm, cgemm, zgemm, sgemm
    if kernel["ProblemType"]["HighPrecisionAccumulate"] and \
       not (kernel["ProblemType"]["DataType"].isHalf() or kernel["ProblemType"]["DataType"].isBFloat16() or \
          kernel["ProblemType"]["DataType"].isInt8x4() or kernel["ProblemType"]["DataType"].isInt8() or \
          kernel["ProblemType"]["DataType"].is8bitFloat() or kernel["ProblemType"]["DataType"].is6bitFloat() or \
          kernel["ProblemType"]["DataType"].isFloat4() or \
          kernel["ProblemType"]["DataType"].isLowPrecisionComplex()):
        print("HighPrecisionAccumulate only valid for low-precision input types. Forcing HPA to False")
        kernel["ProblemType"]["HighPrecisionAccumulate"] = False

    assert self.states.bpeA == tensorParametersA["bpe"]
    assert self.states.bpeB == tensorParametersB["bpe"]

    #######################################L
    # Available Memory Instructions
    ########################################

    # name, numAddresses, numOffsets, offsetMultiplier, blockWidth, formatting):
    ########################################
    # Local Read
    _ds_load_b192 = MemoryInstruction(DSLoadB192,  1, 1, 6, 6)
    _ds_load_b128 = MemoryInstruction(DSLoadB128,  1, 1, 4, 4)
    _ds_load2_b64 = MemoryInstruction(DSLoad2B64,  1, 2, 2, 2)
    _ds_load_b64 = MemoryInstruction(DSLoadB64,    1, 1, 2, 2)
    _ds_load2_b32 = MemoryInstruction(DSLoad2B32,  1, 2, 1, 1)
    _ds_load_b32 = MemoryInstruction(DSLoadB32,    1, 1, 1, 1)
    _ds_load_u16 = MemoryInstruction(DSLoadU16,    1, 1, 1, 0.5)
    _ds_load_u8 = MemoryInstruction(DSLoadU8,      1, 1, 1, 0.25)
    _ds_load_b64_tr_b16 = MemoryInstruction(DSLoadB64TrB16,    1, 1, 2, 2, bpe=2)
    _ds_load_b128_tr_b16 = MemoryInstruction(DSLoadB128TrB16,    1, 1, 4, 4, bpe=2)
    _ds_load_b64_tr_b8 = MemoryInstruction(DSLoadB64TrB8,    1, 1, 2, 2, bpe=1)
    _ds_load_b64_tr_b4 = MemoryInstruction(DSLoadB64TrB4,    1, 1, 2, 2, bpe=0.5)
    _ds_load_b96_tr_b6 = MemoryInstruction(DSLoadB96TrB6,    1, 1, 3, 3, bpe=0.75)

    ########################################
    # Local Write
    _ds_store_b256 = MemoryInstruction(DSStoreB256,  1, 1, 8, 8)
    _ds_store_b192 = MemoryInstruction(DSStoreB192,  1, 1, 6, 6)
    _ds_store_b128 = MemoryInstruction(DSStoreB128,  1, 1, 4, 4)
    _ds_store_b96 = MemoryInstruction(DSStoreB96,  1, 1, 3, 3)
    _ds_store2_b64 = MemoryInstruction(DSStore2B64,  1, 2, 2, 2)
    _ds_store_b64 = MemoryInstruction(DSStoreB64,    1, 1, 2, 2)
    _ds_store2_b32 = MemoryInstruction(DSStore2B32,  1, 2, 1, 1)
    _ds_store_b32 = MemoryInstruction(DSStoreB32,    1, 1, 1, 1)
    _ds_store_b16 = MemoryInstruction(DSStoreB16,    1, 1, 1, 0.5)
    _ds_store_b8 = MemoryInstruction(DSStoreB8,      1, 1, 1, 0.25)
    ########################################
    # Global Read
    _flat_load_b192 = MemoryInstruction(FlatLoadB192, 1, 0, 0, 6)
    _flat_load_b128 = MemoryInstruction(FlatLoadB128, 1, 0, 0, 4)
    _flat_load_b64 = MemoryInstruction(FlatLoadB64,   1, 0, 0, 2)
    _flat_load_b32 = MemoryInstruction(FlatLoadB32,   1, 0, 0, 1)
    _global_load_b192 = MemoryInstruction(GlobalLoadB192, 1, 0, 0, 6)
    _global_load_b128 = MemoryInstruction(GlobalLoadB128, 1, 0, 0, 4)
    _global_load_b96  = MemoryInstruction(GlobalLoadB96,  1, 0, 0, 3)
    _global_load_b64  = MemoryInstruction(GlobalLoadB64,  1, 0, 0, 2)
    _global_load_b32  = MemoryInstruction(GlobalLoadB32,  1, 0, 0, 1)
    _global_load_d16_b16 = MemoryInstruction(GlobalLoadD16B16, 1, 0, 0, 0.5)
    _global_load_d16_u8  = MemoryInstruction(GlobalLoadD16U8,  1, 0, 0, 0.25)

    _buffer_load_b192 = MemoryInstruction(BufferLoadB192, 1, 0, 0, 6)
    _buffer_load_b128 = MemoryInstruction(BufferLoadB128, 1, 0, 0, 4)
    _buffer_load_b96 = MemoryInstruction(BufferLoadB96, 1, 0, 0, 3)
    _buffer_load_b64 = MemoryInstruction(BufferLoadB64, 1, 0, 0, 2)
    _buffer_load_b32 = MemoryInstruction(BufferLoadB32, 1, 0, 0, 1)
    # generate half directly w/o using the format string to handle hi/lo correctly
    _buffer_load_d16_b16 = MemoryInstruction(BufferLoadD16B16, 1, 0, 0, 0.5)
    # generate byte directly w/o using the format string to handle hi/lo correctly
    _buffer_load_d16_u8 = MemoryInstruction(BufferLoadD16U8, 1, 0, 0, 0.25)

    self.buff_load_inst_offset_max = 4096

    ########################################
    # Global Write
    _global_store_b128 = MemoryInstruction(GlobalStoreB128, 1, 0, 0, 4)
    _global_store_b64  = MemoryInstruction(GlobalStoreB64,  1, 0, 0, 2)
    _global_store_b32  = MemoryInstruction(GlobalStoreB32,  1, 0, 0, 1)

    ########################################
    # Available Memory Instructions per Architecture
    # gfx701 "Hawaii"
    # gfx801 "Carrizo"
    # gfx802 "Tonga"
    # gfx803 "Fiji"
    # gfx900
    ########################################
    if (kernel["BufferLoad"]):
      chosen_load_b192 = _buffer_load_b192
      chosen_load_b128 = _buffer_load_b128
      chosen_load_b96 = _buffer_load_b96
      chosen_load_b64  = _buffer_load_b64
      chosen_load_b32  = _buffer_load_b32
      chosen_load_b16  = _buffer_load_d16_b16
      chosen_load_b8   = _buffer_load_d16_u8
    else:
      chosen_load_b192 = _global_load_b192
      chosen_load_b128 = _global_load_b128
      chosen_load_b96  = _global_load_b96
      chosen_load_b64  = _global_load_b64
      chosen_load_b32  = _global_load_b32
      chosen_load_b16  = _global_load_d16_b16
      chosen_load_b8   = _global_load_d16_u8

    chosen_store_b128 = _global_store_b128
    chosen_store_b64  = _global_store_b64
    chosen_store_b32  = _global_store_b32

    self.memoryInstructions = {
          "GlobalRead" : [ chosen_load_b192, chosen_load_b128, chosen_load_b96, chosen_load_b64,
                           chosen_load_b32, chosen_load_b16, chosen_load_b8 ],
          "GlobalWrite": [ chosen_store_b128, chosen_store_b64, chosen_store_b32 ],
          "LocalRead"  : [ _ds_load_b192, _ds_load_b128, _ds_load2_b64, _ds_load_b64,
                           _ds_load2_b32, _ds_load_b32, _ds_load_u16, _ds_load_u8],
          "TrLocalRead": [_ds_load_b64_tr_b16, _ds_load_b128_tr_b16, _ds_load_b64_tr_b8,
                          _ds_load_b64_tr_b4, _ds_load_b96_tr_b6],
          "LocalWrite" : [ _ds_store_b256, _ds_store_b192, _ds_store_b128, _ds_store_b96,
                           _ds_store2_b64, _ds_store_b64, _ds_store2_b32,
                           _ds_store_b32, _ds_store_b16, _ds_store_b8 ]
        }

    # Solution folds MXScaleVgprInterleaveExtraVgpr using this table (mxs_interleave_extra).
    assert tuple((i.blockWidth, i.numOffsets, i.numAddresses) for i in self.memoryInstructions["LocalRead"]) \
        == LOCAL_READ_SELECTION_TABLE, "LocalRead memory instructions changed: update mxs_interleave_extra.LOCAL_READ_SELECTION_TABLE"

    ####################################
    # choose memory instructions
    ####################################

    ########################################

    instructions = self.memoryInstructions
    self.initGlobalReadMemoryInstruction(instructions, tensorParametersA, self.states.bpr)
    self.initGlobalReadMemoryInstruction(instructions, tensorParametersB, self.states.bpr)
    self.initLocalWriteMemoryInstruction(instructions, kernel, tensorParametersA, self.states.bpr)
    self.initLocalWriteMemoryInstruction(instructions, kernel, tensorParametersB, self.states.bpr)
    self.initLocalReadMemoryInstruction(instructions, kernel, tensorParametersA, self.states.bpr)
    self.initLocalReadMemoryInstruction(instructions, kernel, tensorParametersB, self.states.bpr)

    if tensorParametersMXSA is not None:
      self.initGlobalReadMemoryInstruction(instructions, tensorParametersMXSA, self.states.bpr)
      self.initLocalWriteMemoryInstruction(instructions, kernel, tensorParametersMXSA, self.states.bpr)
      self.initLocalReadMemoryInstruction(instructions, kernel, tensorParametersMXSA, self.states.bpr)

    if tensorParametersMXSB is not None:
      self.initGlobalReadMemoryInstruction(instructions, tensorParametersMXSB, self.states.bpr)
      self.initLocalWriteMemoryInstruction(instructions, kernel, tensorParametersMXSB, self.states.bpr)
      self.initLocalReadMemoryInstruction(instructions, kernel, tensorParametersMXSB, self.states.bpr)

    if tensorParametersM is not None:
      self.initGlobalReadMemoryInstruction(instructions, tensorParametersM, self.states.bpr)
      self.initLocalWriteMemoryInstruction(instructions, kernel, tensorParametersM, self.states.bpr)
      self.initLocalReadMemoryInstruction(instructions, kernel, tensorParametersM, self.states.bpr)

    # global reads per instruction
    tensorParametersA["nrcvpi"] = int((tensorParametersA["globalReadInstruction"].totalWidth*self.states.bpr)/tensorParametersA["bpeGR"])
    tensorParametersB["nrcvpi"] = int((tensorParametersB["globalReadInstruction"].totalWidth*self.states.bpr)/tensorParametersB["bpeGR"])
    tensorParametersA["nwcvpi"] = int((tensorParametersA["localWriteInstruction"].totalWidth*self.states.bpr)/tensorParametersA["bpeDS"])
    tensorParametersB["nwcvpi"] = int((tensorParametersB["localWriteInstruction"].totalWidth*self.states.bpr)/tensorParametersB["bpeDS"])

    if tensorParametersMXSA is not None:
      tensorParametersMXSA["nrcvpi"] = int((tensorParametersMXSA["globalReadInstruction"].totalWidth*self.states.bpr)/tensorParametersMXSA["bpeGR"])
      tensorParametersMXSA["nwcvpi"] = int((tensorParametersMXSA["localWriteInstruction"].totalWidth*self.states.bpr)/tensorParametersMXSA["bpeDS"])

    if tensorParametersMXSB is not None:
      tensorParametersMXSB["nrcvpi"] = int((tensorParametersMXSB["globalReadInstruction"].totalWidth*self.states.bpr)/tensorParametersMXSB["bpeGR"])
      tensorParametersMXSB["nwcvpi"] = int((tensorParametersMXSB["localWriteInstruction"].totalWidth*self.states.bpr)/tensorParametersMXSB["bpeDS"])

    if tensorParametersM is not None:
      tensorParametersM["nrcvpi"] = int((tensorParametersM["globalReadInstruction"].totalWidth*self.states.bpr)/tensorParametersM["bpeDS"])
      tensorParametersM["nwcvpi"] = int((tensorParametersM["localWriteInstruction"].totalWidth*self.states.bpr)/tensorParametersM["bpeDS"])

    ####################################
    # VGPR Allocation
    ####################################

    def vgprAllocationImplClassic():
      ####################################
      # num vgprs: valu
      # Start from the scaffold depth (PrefetchLocalRead+1, or LoopIters when
      # clustered).  the loop model replaces this with VA when it assigns the
      # final size PU * VA / VG below.
      self.states.numVgprBufferA = self.states.numVgprBuffer
      self.states.numVgprBufferB = self.states.numVgprBuffer
      self.states.numVgprBufferMXSA = self.states.numVgprBuffer
      self.states.numVgprBufferMXSB = self.states.numVgprBuffer
      self.states.numVgprBufferMetadata = self.states.numVgprBuffer

      if kernel["EnableMatrixInstruction"]:
        #jgolds bpeCinternal because we are allocating accumulation registers here
        self.states.c.numVgprValu = (kernel["ThreadTile0"]*kernel["ThreadTile1"]*self.states.bpeCinternal)//self.states.bpr

        # pack or input conversion DTV case, need double buffer (LoopIters * 2).
        # the loop model's buffer count is VA, assigned with the Valu size below,
        # so DTV does not replace it here.
        if kernel.get("UseLoopModel", False):
          numVgprBufferA = self.states.numVgprBufferA
          numVgprBufferB = self.states.numVgprBufferB
        else:
          numVgprBufferA = self.states.numVgprBufferA if not (self.states.packDTVA or self.states.convDTVA) else kernel["LoopIters"] * 2
          numVgprBufferB = self.states.numVgprBufferB if not (self.states.packDTVB or self.states.convDTVB) else kernel["LoopIters"] * 2
        # RAP gives the resident operand and its MX scales a buffer set per
        # iteration of every resident k-tile rather than one per prefetch slot, so
        # the whole K extent is addressable at once: rapResidentBufferIdx numbers
        # them k-tile * LoopIters + u, which outruns the prefetch slots whenever
        # PrefetchLocalRead + 1 < LoopIters without ClusterLocalRead. The other
        # operand is untouched: it is still reloaded every tile.
        numVgprBufferA = self.rapResidentBufferSets(kernel, "A", numVgprBufferA)
        numVgprBufferB = self.rapResidentBufferSets(kernel, "B", numVgprBufferB)
        valuBlocks  = self.states.numVgprBuffer * kernel["InnerUnroll"] # for Sparse
        valuBlocksA = (1.5 if kernel["HalfPLRA"] else numVgprBufferA) * kernel["InnerUnroll"]
        valuBlocksB = (1.5 if kernel["HalfPLRB"] else numVgprBufferB) * kernel["InnerUnroll"]
        if kernel["ProblemType"]["MXBlockA"]:
          # Off the loop model, MX shares A's buffer, including its RAP growth.
          # Under the loop model, MXSA keeps its own ring depth.
          if kernel.get("UseLoopModel", False):
            valuBlocksMXSA = self.states.numVgprBufferMXSA * self.rapResidentKTiles(kernel) * kernel["InnerUnroll"]
          else:
            valuBlocksMXSA = numVgprBufferA * kernel["InnerUnroll"]
        if kernel["ProblemType"]["MXBlockB"]:
          if kernel.get("UseLoopModel", False):
            valuBlocksMXSB = self.states.numVgprBufferMXSB * kernel["InnerUnroll"]
          else:
            valuBlocksMXSB = numVgprBufferB * kernel["InnerUnroll"]

        self.states.a.numVgprValuPerBlock = int(kernel["MIWaveTileA"] * kernel["MIInputPerThreadA"] * tensorParametersA["bpe"] // self.states.bpr)
        self.states.b.numVgprValuPerBlock = int(kernel["MIWaveTileB"] * kernel["MIInputPerThreadB"] * tensorParametersB["bpe"] // self.states.bpr)

        #TODO: remove this if upcoming compiler changes applied
        if kernel["ProblemType"]["MacDataTypeA"].numBytes() == 0.75 or kernel["ProblemType"]["MacDataTypeB"].numBytes() == 0.75:
          if kernel["enableLDSTrA"]:
            numVgprPerSubIter = int(kernel["MIInputPerThreadA"] * tensorParametersA["bpe"] // self.states.bpr)
            numVgprPerLocalRead, vgprAlignment = 3, 4
            numLoads = numVgprPerSubIter // numVgprPerLocalRead
            self.states.a.numVgprValuPerBlock = kernel["MIWaveTileA"] * numLoads * vgprAlignment

          if kernel["enableLDSTrB"]:
            numVgprPerSubIter = int(kernel["MIInputPerThreadB"] * tensorParametersB["bpe"] // self.states.bpr)
            numVgprPerLocalRead, vgprAlignment = 3, 4
            numLoads = numVgprPerSubIter // numVgprPerLocalRead
            self.states.b.numVgprValuPerBlock = kernel["MIWaveTileB"] * numLoads * vgprAlignment

        # change numVgprValuAPerBlock to 0 if DirectToVgpr is enabled (except for DTV + (pack or input conversion))
        if kernel["DirectToVgprA"] and not (self.states.packDTVA or self.states.convDTVA):
          self.states.a.numVgprValuPerBlock = 0
        if kernel["DirectToVgprB"] and not (self.states.packDTVB or self.states.convDTVB):
          self.states.b.numVgprValuPerBlock = 0

        self.states.a.numVgprValu = int(self.states.a.numVgprValuPerBlock * valuBlocksA)
        if self.states.lrvwTileA > 1 and tensorParametersA["bpe"] < 4 and not (kernel["UsePLRPack"] and self.states.numItersPLR):
          self.states.a.numVgprValu = self.states.a.numVgprValuPerBlock * kernel["InnerUnroll"]

        self.states.b.numVgprValu = int(self.states.b.numVgprValuPerBlock * valuBlocksB)
        if self.states.lrvwTileB > 1 and tensorParametersB["bpe"] < 4 and not (kernel["UsePLRPack"] and self.states.numItersPLR):
          self.states.b.numVgprValu = self.states.b.numVgprValuPerBlock * kernel["InnerUnroll"]

        # TileSpan scale-select (gfx1250 WMMA_V3 + InMemorySwizzle) collapses N MX scale
        # ds_loads to N/2 by loading only the lower half-wave of each 2-block group; the
        # partner block is read from that same register via matrix_{a,b}_scale. LocalRead
        # packs the loaded groups contiguously, so the MXS scale valu footprint halves.
        def _mxsTileSpanActive(tc):
          # getMxsTileSpanInfo is the single gate (MXS + HasWMMA_V3 + InMemorySwizzle + geometry).
          tile01 = 1 if kernel["ProblemType"]["Index01%s" % tc] else 0
          info = Component.LocalRead.find(self).getMxsTileSpanInfo(kernel, tc, tile01, self.states.asmCaps)
          return info is not None

        if kernel["ProblemType"]["MXBlockA"]:
          # One dword per WaveTile; ceil so MXBlock==MI_K (1 e8/thread) still gets a VGPR.
          self.states.mxsa.numVgprValuPerBlock = kernel["MIWaveTileMXSA"] * ceil(kernel["MIInputPerThreadMXSA"] / self.states.bpr)
          # workaround for gfx950
          # need to allocate same amount of MIWaveTile
          if isgfx950:
            self.states.mxsa.numVgprValuPerBlock = kernel["MIWaveTileMXSA"]
          elif mxFreeTile(kernel, "MXSA") > 1:
            # 2D: VW WaveTiles in one MXBlockFree-row group share one SSSS.
            vw = max(1, int(kernel["VectorWidthMXSA"]))
            nVec = kernel["MIWaveTileMXSA"] // vw
            self.states.mxsa.numVgprValuPerBlock = max(1, nVec) * ceil(kernel["MIInputPerThreadMXSA"] / self.states.bpr)
          if kernel["DirectToVgprMXSA"] and not (self.states.packDTVA or self.states.convDTVA):
            self.states.mxsa.numVgprValuPerBlock = 0
          # MX scale registers are consumed by local-read and wmma paths; avoid
          # emitting unresolved vgprValuMXSA symbols when integer division rounds to 0.
          elif self.states.mxsa.numVgprValuPerBlock == 0:
            self.states.mxsa.numVgprValuPerBlock = kernel["MIWaveTileMXSA"]
          # TileSpan drops the never-loaded partner-half scale vgprs.
          if _mxsTileSpanActive("MXSA") and self.states.mxsa.numVgprValuPerBlock > 0:
            self.states.mxsa.numVgprValuPerBlock //= 2
          self.states.mxsa.numVgprValu = self.states.mxsa.numVgprValuPerBlock * valuBlocksMXSA
          if not self.states.asmCaps["HasWMMA_V3"] and self.states.lrvwTileMXSA > 1:
            self.states.mxsa.numVgprValu = self.states.mxsa.numVgprValuPerBlock * kernel["InnerUnroll"]

        if kernel["ProblemType"]["MXBlockB"]:
          self.states.mxsb.numVgprValuPerBlock = kernel["MIWaveTileMXSB"] * ceil(kernel["MIInputPerThreadMXSB"] / self.states.bpr)
          # workaround for gfx950
          # need to allocate same amount of MIWaveTile
          if isgfx950:
            self.states.mxsb.numVgprValuPerBlock = kernel["MIWaveTileMXSB"]
          elif mxFreeTile(kernel, "MXSB") > 1:
            vw = max(1, int(kernel["VectorWidthMXSB"]))
            nVec = kernel["MIWaveTileMXSB"] // vw
            self.states.mxsb.numVgprValuPerBlock = max(1, nVec) * ceil(kernel["MIInputPerThreadMXSB"] / self.states.bpr)
          if kernel["DirectToVgprMXSB"] and not (self.states.packDTVB or self.states.convDTVB):
            self.states.mxsb.numVgprValuPerBlock = 0
          # MX scale registers are consumed by local-read and wmma paths; avoid
          # emitting unresolved vgprValuMXSB symbols when integer division rounds to 0.
          elif self.states.mxsb.numVgprValuPerBlock == 0:
            self.states.mxsb.numVgprValuPerBlock = kernel["MIWaveTileMXSB"]
          # TileSpan drops the never-loaded partner-half scale vgprs.
          if _mxsTileSpanActive("MXSB") and self.states.mxsb.numVgprValuPerBlock > 0:
            self.states.mxsb.numVgprValuPerBlock //= 2
          self.states.mxsb.numVgprValu = self.states.mxsb.numVgprValuPerBlock * valuBlocksMXSB
          if not self.states.asmCaps["HasWMMA_V3"] and self.states.lrvwTileMXSB > 1:
            self.states.mxsb.numVgprValu = self.states.mxsb.numVgprValuPerBlock * kernel["InnerUnroll"]

        # Final Valu size on the loop model is PU * VA / VG.  One buffer is the
        # registers of one prefetch unit after VG.  VA is the buffer count.
        # The scaffold product above (wave tile, RAP, InnerUnroll, HalfPLR)
        # does not modify that number.
        if kernel.get("UseLoopModel", False):
          operands = [("A", self.states.a, tensorParametersA["bpe"], "numVgprBufferA"),
                      ("B", self.states.b, tensorParametersB["bpe"], "numVgprBufferB")]
          if kernel["ProblemType"]["MXBlockA"]:
            operands.append(("MXSA", self.states.mxsa, None, "numVgprBufferMXSA"))
          if kernel["ProblemType"]["MXBlockB"]:
            operands.append(("MXSB", self.states.mxsb, None, "numVgprBufferMXSB"))
          if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
            operands.append(("Metadata", self.states.m, None, "numVgprBufferMetadata"))
          # The terms, not just the product: the IR dump states the formula.
          # Replaced, never accumulated -- one writer sizes many kernels.
          self.sizeLoopModelValu(kernel, operands)

      else: # mac instruction
        valuBlocksA = (1 + kernel["PrefetchLocalRead"]) * kernel["InnerUnroll"]
        valuBlocksB = (1 + kernel["PrefetchLocalRead"]) * kernel["InnerUnroll"]

        if kernel["UseDotInstruction"]:
          # dot2: at least read NumDotElements elements
          self.states.a.numVgprValuPerBlock = int(kernel["ThreadTileA"] * tensorParametersA["bpe"] * kernel["NumDotElements"] // self.states.bpr)
          self.states.b.numVgprValuPerBlock = int(kernel["ThreadTileB"] * tensorParametersB["bpe"] * kernel["NumDotElements"] // self.states.bpr)
        else:
          self.states.a.numVgprValuPerBlock = int(kernel["ThreadTileA"] * tensorParametersA["bpe"] // self.states.bpr)
          self.states.b.numVgprValuPerBlock = int(kernel["ThreadTileB"] * tensorParametersB["bpe"] // self.states.bpr)

        self.states.c.numVgprValu = kernel["ThreadTile0"] * kernel["ThreadTile1"] * kernel["ProblemType"]["ComputeDataType"].numRegisters()
        self.states.a.numVgprValu = self.states.a.numVgprValuPerBlock * valuBlocksA
        self.states.b.numVgprValu = self.states.b.numVgprValuPerBlock * valuBlocksB

      # the loop model already sized the metadata ring above, from θ, exactly as it did A/B and the
      # scales; re-running the scaffold product here would overwrite PU * VA / VG with it.
      if kernel["ProblemType"]["Sparse"] and not (
          kernel.get("UseLoopModel", False) and not kernel["DirectToVgprSparseMetadata"]):
        if kernel["DirectToVgprSparseMetadata"]:
          miWaveTile = kernel["MIWaveTileB"] if kernel["ProblemType"]["Sparse"] == 2 else kernel["MIWaveTileA"]
          self.states.m.numVgprValuPerBlock = miWaveTile * kernel["LoopIters"] #every 8bit need 1 register
          valuBlocks = (kernel["PrefetchGlobalRead"] + 1)
          self.states.m.numVgprValu = self.states.m.numVgprValuPerBlock * valuBlocks
        else:
          self.states.m.numVgprValuPerBlock = kernel["MIWaveTileMetadata"] * roundUp(kernel["MIInputPerThreadMetadata"] / self.states.bpr)
          if kernel["enableLDSTrMetadata"]:
            multiplyBy = 1 if kernel["MIInputPerThreadMetadata"] // self.states.bpr == 2 else 2
            self.states.m.numVgprValuPerBlock *= multiplyBy
          self.states.m.numVgprValu = self.states.m.numVgprValuPerBlock * valuBlocks
          if self.states.lrvwTileMetadata > 1 and tensorParametersM["bpe"] < 4:
            self.states.m.numVgprValu = self.states.m.numVgprValuPerBlock * kernel["InnerUnroll"]


      ####################################
      # num vgprs: global -> local elements A
      self.states.a.numVgprG2L = 0
      numVgprG2LAllocatedLocal = 0

      bpeMax = tensorParametersA["bpeDS"] if kernel["ConvertAfterDS"] else max(tensorParametersA["bpeGR"], tensorParametersA["bpe"])
      statesANumVgprG2L = roundUp((kernel["NumLoadsCoalescedA"] * kernel["NumLoadsPerpendicularA"] * \
          kernel["GlobalReadVectorWidthA"] * bpeMax) / (float)(self.states.bpr))
      tpA      = self.states.bpr if bpeMax * vwa < self.states.bpr else bpeMax * vwa
      tpALocal = self.states.bpr if tensorParametersA["bpe"] * vwa < self.states.bpr else tensorParametersA["bpe"] * vwa
      numVgprG2LAllocatedLocal = roundUp((kernel["NumLoadsCoalescedA"] * kernel["NumLoadsPerpendicularA"] * \
          tpALocal) / (float)(self.states.bpr))
      if (self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]):
        if bpeMax * vwa < self.states.bpr:
          # This check is to reserve porential usage of VGPRs for gfx12 8-bit code gen
          # We should optimize the usage for better performance.
          statesANumVgprG2LAllocated = statesANumVgprG2L * (int)(self.states.bpr/(bpeMax * vwa))
        else:
          # This check is to reserve porential usage of VGPRs for gfx12 8-bit code gen
          # We should optimize the usage for better performance.
          statesANumVgprG2LAllocated = roundUp((kernel["NumLoadsCoalescedA"] * kernel["NumLoadsPerpendicularA"] * \
            tpA) / (float)(self.states.bpr))
          #TODO: remove this if upcoming compiler changes getting merged
          if tensorParametersA["globalReadInstruction"].blockWidth == 3:
            statesANumVgprG2LAllocated = roundUp(statesANumVgprG2LAllocated * 4 / 3)
      else:
        statesANumVgprG2LAllocated = statesANumVgprG2L

      if (not kernel["DirectToLdsA"] or self.do["KeepDirectToLdsAlloc"]) and not kernel["enableTDMA"]:
        self.states.a.numVgprG2L = statesANumVgprG2L
        self.states.a.numVgprG2LAllocated = statesANumVgprG2LAllocated
        self.states.a.numVgprG2LTailloopAllocated = statesANumVgprG2LAllocated if tensorParametersA["globalReadInstruction"].blockWidth != 6 else roundUp(statesANumVgprG2LAllocated * 4 / 3)
      elif kernel["enableTDMA"]:
        # TDM loads global->LDS via tensor_load_to_lds (main and tail loop), so
        # no per-thread G2L staging is needed. Zero the tail-loop allocation too
        # (it would otherwise be sized from GlobalReadVectorWidthA, inflating VGPRs).
        self.states.a.numVgprG2L = 0
        self.states.a.numVgprG2LAllocated = 0
        self.states.a.numVgprG2LTailloopAllocated = 0
      else:
        self.states.a.numVgprG2L = 0
        self.states.a.numVgprG2LAllocated = 0
        self.states.a.numVgprG2LTailloopAllocated = statesANumVgprG2LAllocated if tensorParametersA["globalReadInstruction"].blockWidth != 6 else roundUp(statesANumVgprG2LAllocated * 4 / 3)
      # using _ds_store_b8: need one more vgpr space to do lshr (not for TDM: no local write)
      if tensorParametersA["localWriteInstruction"].blockWidth == 0.25 and not kernel["enableTDMA"]:
        self.states.a.numVgprG2L = self.states.a.numVgprG2L * 2
        self.states.a.numVgprG2LAllocated += numVgprG2LAllocatedLocal
        self.states.a.numVgprG2LTailloopAllocated += numVgprG2LAllocatedLocal
      # double numVgprG2L if DirectToVgpr is enabled
      if kernel["DirectToVgprA"]:
        self.states.a.numVgprG2L *= 2
        self.states.a.numVgprG2LAllocated *= 2
        bpeA = tensorParametersA["bpe"]
        bpeGRA = tensorParametersA["bpeGR"]
        if kernel["ConvertAfterDS"] and bpeA > bpeGRA:
          # DTV + covertAfterDS case, we need to allocate vgpr based on after conversion
          self.states.a.numVgprG2L *= int(bpeA // bpeGRA)
          self.states.a.numVgprG2LAllocated *= int(bpeA // bpeGRA)

      # num vgprs: global -> local elements : MXSA
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprG2L = 0
        numVgprG2LMXSAllocatedLocal = 0

        statesMXSANumVgprG2L = roundUp((kernel["NumLoadsCoalescedMXSA"] * kernel["NumLoadsPerpendicularMXSA"] * \
            kernel["GlobalReadVectorWidthMXSA"]) / (float)(self.states.bpr))
        tpMXSALocal = self.states.bpr if vwmxsa < self.states.bpr else vwmxsa
        numVgprG2LMXSAllocatedLocal = roundUp((kernel["NumLoadsCoalescedMXSA"] * kernel["NumLoadsPerpendicularMXSA"] * \
            tpMXSALocal) / (float)(self.states.bpr))

        if (self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]) and (vwmxsa < self.states.bpr):
          # This check is to reserve porential usage of VGPRs for gfx12 8-bit code gen
          # We should optimize the usage for better performance.
          statesMXSANumVgprG2LAllocated = statesMXSANumVgprG2L * (int)(self.states.bpr/vwmxsa)
        else:
          statesMXSANumVgprG2LAllocated = statesMXSANumVgprG2L

        if (not kernel["DirectToLdsMXSA"] or self.do["KeepDirectToLdsAlloc"]) and not kernel["enableTDMA"]:
          self.states.mxsa.numVgprG2L = statesMXSANumVgprG2L
          self.states.mxsa.numVgprG2LAllocated = statesMXSANumVgprG2LAllocated
          self.states.mxsa.numVgprG2LTailloopAllocated = self.states.mxsa.numVgprG2LAllocated
        else:
          self.states.mxsa.numVgprG2L = 0
          self.states.mxsa.numVgprG2LAllocated = 0
          self.states.mxsa.numVgprG2LTailloopAllocated = statesMXSANumVgprG2LAllocated
        # using _ds_store_b8: need one more vgpr space to do lshr
        if tensorParametersMXSA["localWriteInstruction"].blockWidth == 0.25 and not kernel["enableTDMA"]:
          self.states.mxsa.numVgprG2L = self.states.mxsa.numVgprG2L * 2
          self.states.mxsa.numVgprG2LAllocated += numVgprG2LMXSAllocatedLocal
          self.states.mxsa.numVgprG2LTailloopAllocated += numVgprG2LMXSAllocatedLocal
        # double numVgprG2L if DirectToVgpr is enabled
        if kernel["DirectToVgprMXSA"]:
          self.states.mxsa.numVgprG2L *= 2
          self.states.mxsa.numVgprG2LAllocated *= 2

      # num vgprs: global -> local elements : B
      self.states.b.numVgprG2L = 0
      numVgprG2LAllocatedLocal = 0

      bpeMax = tensorParametersB["bpeDS"] if kernel["ConvertAfterDS"] else max(tensorParametersB["bpeGR"], tensorParametersB["bpe"])
      statesBNumVgprG2L = roundUp((kernel["NumLoadsCoalescedB"] * kernel["NumLoadsPerpendicularB"] * \
          kernel["GlobalReadVectorWidthB"] * bpeMax) / (float)(self.states.bpr))
      tpB      = self.states.bpr if bpeMax * vwb < self.states.bpr else bpeMax * vwb
      tpBLocal = self.states.bpr if tensorParametersB["bpe"] * vwb < self.states.bpr else tensorParametersB["bpe"] * vwb
      numVgprG2LAllocatedLocal = roundUp((kernel["NumLoadsCoalescedB"] * kernel["NumLoadsPerpendicularB"] * \
          tpBLocal) / (float)(self.states.bpr))

      if (self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]):
        if bpeMax * vwb < self.states.bpr:
          # This check is to reserve porential usage of VGPRs for gfx12 8-bit code gen
          # We should optimize the usage for better performance.
          statesBNumVgprG2LAllocated = statesBNumVgprG2L * (int)(self.states.bpr/(bpeMax * vwb))
        else:
          # This check is to reserve porential usage of VGPRs for gfx12 8-bit code gen
          # We should optimize the usage for better performance.
          statesBNumVgprG2LAllocated = roundUp((kernel["NumLoadsCoalescedB"] * kernel["NumLoadsPerpendicularB"] * \
            tpB) / (float)(self.states.bpr))
          if tensorParametersB["globalReadInstruction"].blockWidth == 3:
            statesBNumVgprG2LAllocated = roundUp(statesBNumVgprG2LAllocated * 4 / 3)
      else:
        statesBNumVgprG2LAllocated = statesBNumVgprG2L
      if (not kernel["DirectToLdsB"] or self.do["KeepDirectToLdsAlloc"]) and not kernel["enableTDMB"]:
        self.states.b.numVgprG2L = statesBNumVgprG2L
        self.states.b.numVgprG2LAllocated = statesBNumVgprG2LAllocated
        self.states.b.numVgprG2LTailloopAllocated = statesBNumVgprG2LAllocated if tensorParametersB["globalReadInstruction"].blockWidth != 6 else roundUp(statesBNumVgprG2LAllocated * 4 / 3)
      elif kernel["enableTDMB"]:
        # TDM loads global->LDS via tensor_load_to_lds (main and tail loop), so
        # no per-thread G2L staging is needed. Zero the tail-loop allocation too
        # (it would otherwise be sized from GlobalReadVectorWidthB, inflating VGPRs).
        self.states.b.numVgprG2L = 0
        self.states.b.numVgprG2LAllocated = 0
        self.states.b.numVgprG2LTailloopAllocated = 0
      else:
        self.states.b.numVgprG2L = 0
        self.states.b.numVgprG2LAllocated = 0
        self.states.b.numVgprG2LTailloopAllocated = statesBNumVgprG2LAllocated if tensorParametersB["globalReadInstruction"].blockWidth != 6 else roundUp(statesBNumVgprG2LAllocated * 4 / 3)
      # using _ds_store_b8: need one more vgpr space to do lshr (not for TDM: no local write)
      if tensorParametersB["localWriteInstruction"].blockWidth == 0.25 and not kernel["enableTDMB"]:
        self.states.b.numVgprG2L = self.states.b.numVgprG2L * 2
        self.states.b.numVgprG2LAllocated += numVgprG2LAllocatedLocal
        self.states.b.numVgprG2LTailloopAllocated += numVgprG2LAllocatedLocal
      # double numVgprG2L if DirectToVgpr is enabled
      if kernel["DirectToVgprB"]:
        self.states.b.numVgprG2L *= 2
        self.states.b.numVgprG2LAllocated *= 2
        bpeB = tensorParametersB["bpe"]
        bpeGRB = tensorParametersB["bpeGR"]
        if kernel["ConvertAfterDS"] and bpeB > bpeGRB:
          # DTV + covertAfterDS case, we need to allocate vgpr based on after conversion
          self.states.b.numVgprG2L *= int(bpeB // bpeGRB)
          self.states.b.numVgprG2LAllocated *= int(bpeB // bpeGRB)

      # num vgprs: global -> local elements : MXSB
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprG2L = 0
        numVgprG2LMXSBllocatedLocal = 0

        statesMXSBNumVgprG2L = roundUp((kernel["NumLoadsCoalescedMXSB"] * kernel["NumLoadsPerpendicularMXSB"] * \
            kernel["GlobalReadVectorWidthMXSB"]) / (float)(self.states.bpr))
        tpMXSBLocal = self.states.bpr if vwmxsb < self.states.bpr else vwmxsb
        numVgprG2LMXSBllocatedLocal = roundUp((kernel["NumLoadsCoalescedMXSB"] * kernel["NumLoadsPerpendicularMXSB"] * \
            tpMXSBLocal) / (float)(self.states.bpr))

        if (self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]) and (vwmxsb < self.states.bpr):
          # This check is to reserve porential usage of VGPRs for gfx12 8-bit code gen
          # We should optimize the usage for better performance.
          statesMXSBNumVgprG2LAllocated = statesMXSBNumVgprG2L * (int)(self.states.bpr/vwmxsb)
        else:
          statesMXSBNumVgprG2LAllocated = statesMXSBNumVgprG2L

        if (not kernel["DirectToLdsMXSB"] or self.do["KeepDirectToLdsAlloc"]) and not kernel["enableTDMB"]:
          self.states.mxsb.numVgprG2L = statesMXSBNumVgprG2L
          self.states.mxsb.numVgprG2LAllocated = statesMXSBNumVgprG2LAllocated
          self.states.mxsb.numVgprG2LTailloopAllocated = self.states.mxsb.numVgprG2LAllocated
        else:
          self.states.mxsb.numVgprG2L = 0
          self.states.mxsb.numVgprG2LAllocated = 0
          self.states.mxsb.numVgprG2LTailloopAllocated = statesMXSBNumVgprG2LAllocated
        # using _ds_store_b8: need one more vgpr space to do lshr
        if tensorParametersMXSB["localWriteInstruction"].blockWidth == 0.25 and not kernel["enableTDMB"]:
          self.states.mxsb.numVgprG2L = self.states.mxsb.numVgprG2L * 2
          self.states.mxsb.numVgprG2LAllocated += numVgprG2LMXSBllocatedLocal
          self.states.mxsb.numVgprG2LTailloopAllocated += numVgprG2LMXSBllocatedLocal
        # double numVgprG2L if DirectToVgpr is enabled
        if kernel["DirectToVgprMXSB"]:
          self.states.mxsb.numVgprG2L *= 2
          self.states.mxsb.numVgprG2LAllocated *= 2

      # num vgprs: global -> local elements : Metadata
      self.states.m.numVgprG2L = 0
      if kernel["ProblemType"]["Sparse"]:
        if kernel["enableTDMMetadata"]:
          # TDM loads metadata global->LDS via tensor_load_to_lds (main and tail loop),
          # so no per-thread G2L staging is needed.
          self.states.m.numVgprG2LAllocated = 0
        elif not kernel["DirectToVgprSparseMetadata"]:
          self.states.m.numVgprG2L = roundUp((kernel["NumLoadsCoalescedMetadata"] * kernel["NumLoadsPerpendicularMetadata"] * \
            kernel["GlobalReadVectorWidthMetadata"] * tensorParametersM["bpeDS"]) / (float)(self.states.bpr))
          if self.states.archCaps["HasEccHalf"] or not self.states.asmCaps["HasWMMA_V1"]:
            tpM = self.states.bpr if tensorParametersM["bpeDS"] * vwm < self.states.bpr else tensorParametersM["bpeDS"] * vwm
            self.states.m.numVgprG2LAllocated = roundUp((kernel["NumLoadsCoalescedMetadata"] * kernel["NumLoadsPerpendicularMetadata"] * \
              tpM) / (float)(self.states.bpr))
            self.states.m.numVgprG2L = self.states.m.numVgprG2LAllocated
          # using _ds_store_b8: need one more vgpr space to do lshr
          if tensorParametersM["localWriteInstruction"].blockWidth == 0.25:
            self.states.m.numVgprG2L = self.states.m.numVgprG2L * 2
            self.states.m.numVgprG2LAllocated = self.states.m.numVgprG2LAllocated * 2
        else:
          self.states.m.numVgprG2LAllocated = 0
      ####################################
      # num vgprs: local read addresses
      self.states.a.numVgprLocalReadAddr = 1 * self.states.rpla
      self.states.b.numVgprLocalReadAddr = 1 * self.states.rpla
      self.states.m.numVgprLocalReadAddr = 1 * self.states.rpla
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprLocalReadAddr = 1 * self.states.rpla
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprLocalReadAddr = 1 * self.states.rpla

      self.states.a.numVgprLocalWriteAddr = 0 if kernel["LocalWriteUseSgprA"] or kernel["enableTDMA"] else 1 * self.states.rpla
      self.states.b.numVgprLocalWriteAddr = 0 if kernel["LocalWriteUseSgprB"] or kernel["enableTDMB"] else 1 * self.states.rpla
      self.states.m.numVgprLocalWriteAddr = 0 if kernel["ProblemType"]["Sparse"] and kernel["LocalWriteUseSgprMetadata"] else 1 * self.states.rpla
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprLocalWriteAddr = 0 if kernel["LocalWriteUseSgprMXSA"] or kernel["enableTDMA"] else 1 * self.states.rpla
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprLocalWriteAddr = 0 if kernel["LocalWriteUseSgprMXSB"] or kernel["enableTDMB"] else 1 * self.states.rpla

      self.states.a.numVgprLocalReadSwapAddr = 0
      self.states.b.numVgprLocalReadSwapAddr = 0
      self.states.m.numVgprLocalReadSwapAddr = 0
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprLocalReadSwapAddr = 0
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprLocalReadSwapAddr = 0

      self.states.a.numVgprLocalWriteSwapAddr = 0
      self.states.b.numVgprLocalWriteSwapAddr = 0
      self.states.m.numVgprLocalWriteSwapAddr = 0
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprLocalWriteSwapAddr = 0
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprLocalWriteSwapAddr = 0

      self.states.a.numVgprLocalWriteAddrTailLoop = 0 if not (kernel["DirectToLdsA"] and kernel["NonDTLTailLoopA"]) else 1 * self.states.rpla
      self.states.b.numVgprLocalWriteAddrTailLoop = 0 if not (kernel["DirectToLdsB"] and kernel["NonDTLTailLoopB"]) else 1 * self.states.rpla
      self.states.m.numVgprLocalWriteAddrTailLoop = 0 if not kernel["ProblemType"]["Sparse"] or not (kernel["DirectToLdsMetadata"] and kernel["NonDTLTailLoopMetadata"]) else 1 * self.states.rpla
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprLocalWriteAddrTailLoop = 0 if not (kernel["DirectToLdsMXSA"] and kernel["NonDTLTailLoopMXSA"]) else 1 * self.states.rpla
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprLocalWriteAddrTailLoop = 0 if not (kernel["DirectToLdsMXSB"] and kernel["NonDTLTailLoopMXSB"]) else 1 * self.states.rpla

      numVgprMultiplierA = 1
      numVgprMultiplierB = 1
      numVgprMultiplierMXSA = 1
      numVgprMultiplierMXSB = 1
      numVgprMultiplierMetadata = 1
      if kernel["ProblemType"]["MXBlockA"]:
        numVgprMultiplierMXSA = 1
      if kernel["ProblemType"]["MXBlockB"]:
        numVgprMultiplierMXSB = 1

      maxLDSConstOffset = self.states.regCaps["maxLDSConstOffset"]
      if self.states.archCaps["DeviceLDS"] > maxLDSConstOffset:
        hasMultipleBuffer = kernel["ExpandPointerSwap"] and not kernel["1LDSBuffer"] and not kernel["StoreSwapAddr"]
        maxOffsetA = kernel["LdsNumElementsAlignedA"]
        maxOffsetB = kernel["LdsNumElementsAlignedB"]
        maxOffsetMXSA = kernel["LdsNumElementsAlignedMXSA"]
        maxOffsetMXSB = kernel["LdsNumElementsAlignedMXSB"]
        maxOffsetMetadata = kernel["LdsNumElementsAlignedMetadata"]
        maxOffsetMetadata = kernel["LdsNumElementsAlignedMetadata"]
        if hasMultipleBuffer:
          maxOffsetA += kernel["LdsOffsetA_Blk"]
          maxOffsetB += kernel["LdsOffsetA_Blk"]
          maxOffsetMXSA += kernel["LdsOffsetA_Blk"]
          maxOffsetMXSB += kernel["LdsOffsetA_Blk"]
          maxOffsetMetadata += kernel["LdsOffsetA_Blk"]

        # Split interleave relocates component 1 into a separate segment (offset >= 64K). An operand
        # whose vIdx groups reach it through the read immediate ([2,2] VWB=WaveTileB/2, [1,1] A and B)
        # needs extra LocalReadAddr registers. Where the jump lives in the base-register value (one
        # wave per component, or bcontig) the baseline reach reservation already covers it.
        if kernel.get("LDSSegmentInterleave") in (1, 2):
          numComp = segNumComponents(kernel)
          segOffsets = kernel["LDSSegInterleaveOffsets"]
          for tc in ("A", "B"):
            lastComp = segReadImmediateReach(kernel, tc)
            if lastComp == 0:
              continue
            readStride = segOffsets.get("readStrideBytes" + tc, segOffsets["writeStrideBytes"])
            if tc == "A":
              maxOffsetA = max(maxOffsetA, lastComp * readStride + maxOffsetA // numComp)
            else:
              maxOffsetB = max(maxOffsetB, lastComp * readStride + maxOffsetB // numComp)

        if kernel.get("LDSSegmentARotate"):
          numVgprMultiplierA = (maxOffsetA + maxLDSConstOffset - 1) // maxLDSConstOffset
          if segARotateMidGroup(kernel):
            assert numVgprMultiplierA == 1, "LDSSegmentARotate: odd A vIdx count needs every A read offset within one 64K window"
            numVgprMultiplierA = 3
        else:
          numVgprMultiplierA = maxOffsetA // maxLDSConstOffset + 1
        # maxOffsetB is an extent (last byte is maxOffsetB-1), so an exact multiple of the reach needs no extra register.
        # B-rotate asserts exactly two B local-read addresses, which this exposes at 128 KiB extents.
        if kernel.get("LDSSegmentBRotate"):
          numVgprMultiplierB = (maxOffsetB + maxLDSConstOffset - 1) // maxLDSConstOffset
          if segBRotateMidGroup(kernel):
            assert numVgprMultiplierB == 2, "LDSSegmentBRotate: odd B vIdx count needs two component registers"
            numVgprMultiplierB = 3
        else:
          numVgprMultiplierB = maxOffsetB // maxLDSConstOffset + 1
        readWindowsB = (kernel.get("LDSSegInterleaveOffsets") or {}).get("readAddressWindowsB")
        if readWindowsB is not None:
          assert maxLDSConstOffset == 65536 and readWindowsB[0] == 0
          assert not kernel["ExpandPointerSwap"] and not kernel["LDSSegmentBRotate"]
          numVgprMultiplierB = len(readWindowsB)
        numVgprMultiplierMXSA = maxOffsetMXSA // maxLDSConstOffset + 1
        numVgprMultiplierMXSB = maxOffsetMXSB // maxLDSConstOffset + 1
        numVgprMultiplierMetadata = maxOffsetMetadata // maxLDSConstOffset + 1

      self.states.a.numVgprLocalReadAddr *= numVgprMultiplierA
      self.states.a.numVgprLocalWriteAddr *= numVgprMultiplierA
      self.states.a.numVgprLocalWriteAddrTailLoop *= numVgprMultiplierA

      self.states.b.numVgprLocalReadAddr *= numVgprMultiplierB
      self.states.b.numVgprLocalWriteAddr *= numVgprMultiplierB
      self.states.b.numVgprLocalWriteAddrTailLoop *= numVgprMultiplierB

      self.states.m.numVgprLocalReadAddr *= numVgprMultiplierMetadata
      self.states.m.numVgprLocalWriteAddr *= numVgprMultiplierMetadata
      self.states.m.numVgprLocalWriteAddrTailLoop *= numVgprMultiplierMetadata
      if not (kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]):
        self.states.m.numVgprLocalReadAddr = 0

      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numVgprLocalReadAddr *= numVgprMultiplierMXSA
        self.states.mxsa.numVgprLocalWriteAddr *= numVgprMultiplierMXSA
        self.states.mxsa.numVgprLocalWriteAddrTailLoop *= numVgprMultiplierMXSA

      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numVgprLocalReadAddr *= numVgprMultiplierMXSB
        self.states.mxsb.numVgprLocalWriteAddr *= numVgprMultiplierMXSB
        self.states.mxsb.numVgprLocalWriteAddrTailLoop *= numVgprMultiplierMXSB

      # 2D MXS phase: one LocalReadAddr per WaveTile vector, each holding its
      # own scale row (mxPhaseLraFixup). They replace the +64K fan-out, so the
      # local read offsets must stay below 64K (asserted in localReadMX).
      for mxTc, mxStates in (("MXSA", self.states.mxsa), ("MXSB", self.states.mxsb)):
        if kernel["ProblemType"]["MXBlock%s" % mxTc[-1]] and mxFreePhase(kernel, mxTc):
          tile01 = 1 if kernel["ProblemType"]["Index01%s" % mxTc] else 0
          mxStates.numVgprLocalReadAddr = Component.LocalRead.find(self).getMxNumVectorsPerTile(
              kernel, mxTc, tile01, self.states.asmCaps)

      # Split MXSB B-rotate: +0/+1 address the two vIdx halves (rebuilt by _lraFanOut), not +64K copies.
      if mxsbRotateSplit(kernel):
        assert self.states.mxsb.numVgprLocalReadAddr == 1, \
          "LDSSegmentBRotate: split MXSB needs local-read offsets below 64K"
        self.states.mxsb.numVgprLocalReadAddr = 3 if mxsbRotateMidGroup(kernel) else 2
      if mxsaRotateSplit(kernel):
        assert self.states.mxsa.numVgprLocalReadAddr == 1, \
          "LDSSegmentARotate: split MXSA needs local-read offsets below 64K"
        self.states.mxsa.numVgprLocalReadAddr = 3 if mxsaRotateMidGroup(kernel) else 2

      # do not allocate local read address register if DirectToVgpr is enabled
      if kernel["DirectToVgprA"]:
        self.states.a.numVgprLocalReadAddr = 0
      if kernel["ProblemType"]["MXBlockA"] and kernel["DirectToVgprMXSA"]:
        self.states.mxsa.numVgprLocalReadAddr = 0
        self.states.mxsa.numVgprLocalWriteAddr = 0
      if kernel["DirectToVgprB"]:
        self.states.b.numVgprLocalReadAddr = 0
      if kernel["ProblemType"]["MXBlockB"] and kernel["DirectToVgprMXSB"]:
        self.states.mxsb.numVgprLocalReadAddr = 0
        self.states.mxsb.numVgprLocalWriteAddr = 0
      if not (kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]):
        self.states.m.numVgprLocalWriteAddr = 0

      if kernel["ProblemType"]["MXBlockA"] and kernel["DirectToVgprMXSA"]:
        self.states.mxsa.numVgprLocalReadAddr = 0
      if kernel["ProblemType"]["MXBlockB"] and kernel["DirectToVgprMXSB"]:
        self.states.mxsb.numVgprLocalReadAddr = 0


      # do not allocate local write address register if DirectToVgpr is enabled
      if kernel["DirectToVgprA"] or kernel["DirectToLdsA"]:
        self.states.a.numVgprLocalWriteAddr = 0
      if kernel["DirectToVgprB"] or kernel["DirectToLdsB"]:
        self.states.b.numVgprLocalWriteAddr = 0

      if kernel["ProblemType"]["MXBlockA"] and (kernel["DirectToVgprMXSA"] or kernel["DirectToLdsMXSA"]):
        self.states.mxsa.numVgprLocalWriteAddr = 0
      if kernel["ProblemType"]["MXBlockB"] and (kernel["DirectToVgprMXSB"] or kernel["DirectToLdsMXSB"]):
        self.states.mxsb.numVgprLocalWriteAddr = 0

      if kernel["StoreSwapAddr"]:
        if self.states.a.numVgprLocalReadAddr > 0:
          self.states.a.numVgprLocalReadSwapAddr = 1
        if self.states.b.numVgprLocalReadAddr > 0:
          self.states.b.numVgprLocalReadSwapAddr = 1
        if self.states.m.numVgprLocalReadAddr > 0:
          self.states.m.numVgprLocalReadSwapAddr = 1
        # 2D MXS phase: per-vector LocalReadAddr, so one swap address per vector.
        if kernel["ProblemType"]["MXBlockA"] and (self.states.mxsa.numVgprLocalReadAddr > 0):
          self.states.mxsa.numVgprLocalReadSwapAddr = \
            self.states.mxsa.numVgprLocalReadAddr if mxFreePhase(kernel, "MXSA") else 1
        if kernel["ProblemType"]["MXBlockB"] and (self.states.mxsb.numVgprLocalReadAddr > 0):
          self.states.mxsb.numVgprLocalReadSwapAddr = \
            self.states.mxsb.numVgprLocalReadAddr if mxFreePhase(kernel, "MXSB") else 1

        if not kernel["LocalWriteUseSgprA"] and (self.states.a.numVgprLocalWriteAddr > 0):
          self.states.a.numVgprLocalWriteSwapAddr = 1
        if not kernel["LocalWriteUseSgprB"] and (self.states.b.numVgprLocalWriteAddr > 0):
          self.states.b.numVgprLocalWriteSwapAddr = 1
        if kernel["ProblemType"]["Sparse"] and (not kernel["LocalWriteUseSgprMetadata"]) and (self.states.m.numVgprLocalWriteAddr > 0):
          self.states.m.numVgprLocalWriteSwapAddr = 1
        if kernel["ProblemType"]["MXBlockA"] and (not kernel["LocalWriteUseSgprMXSA"]) and (self.states.mxsa.numVgprLocalWriteAddr > 0):
          self.states.mxsa.numVgprLocalWriteSwapAddr = 1
        if kernel["ProblemType"]["MXBlockB"] and (not kernel["LocalWriteUseSgprMXSB"]) and (self.states.mxsb.numVgprLocalWriteAddr > 0):
          self.states.mxsb.numVgprLocalWriteSwapAddr = 1

      ####################################
      # num vgprs: global read addresses A
      numGlobalReadsA = kernel["NumLoadsCoalescedA"] \
          * kernel["NumLoadsPerpendicularA"] * kernel["GlobalReadVectorWidthA"]
      numGlobalReadInstructionsA = int(numGlobalReadsA * tensorParametersA["bpeGR"])//\
          int(tensorParametersA["globalReadInstruction"].blockWidth * 4)

      if kernel["enableTDMA"]:
        self.states.a.numVgprGlobalReadOffsets = 0
      elif kernel["BufferLoad"]:
        self.states.a.numVgprGlobalReadOffsets = roundUp(numGlobalReadInstructionsA * self.states.rpgo)
      else:
        numVgprGlobalReadAddressesA = numGlobalReadInstructionsA * self.states.rpga

      if self.states.globalReadIncsUseVgpr:
        numVgprGlobalReadIncsA = kernel["ProblemType"]["NumIndicesSummation"] \
            * self.states.rpga
      else:
        numVgprGlobalReadIncsA = 0

      # num vgprs: global read addresses MXSA
      if kernel["ProblemType"]["MXBlockA"]:
        numGlobalReadsMXSA = kernel["NumLoadsCoalescedMXSA"] \
            * kernel["NumLoadsPerpendicularMXSA"] * kernel["GlobalReadVectorWidthMXSA"]
        numGlobalReadInstructionsMXSA = int(numGlobalReadsMXSA / \
            (tensorParametersMXSA["globalReadInstruction"].blockWidth * 4))

        if kernel["enableTDMA"]:
          self.states.mxsa.numVgprGlobalReadOffsets = 0
        elif kernel["BufferLoad"]:
          self.states.mxsa.numVgprGlobalReadOffsets = roundUp(numGlobalReadInstructionsMXSA * self.states.rpgo)
        else:
          numVgprGlobalReadAddressesMXSA = numGlobalReadInstructionsMXSA * self.states.rpga

        if self.states.globalReadIncsUseVgpr:
          numVgprGlobalReadIncsMXSA = kernel["ProblemType"]["NumIndicesSummation"] \
              * self.states.rpga
        else:
          numVgprGlobalReadIncsMXSA = 0

      # num vgprs: global read addresses B
      numGlobalReadsB = kernel["NumLoadsCoalescedB"] \
          * kernel["NumLoadsPerpendicularB"] * kernel["GlobalReadVectorWidthB"]
      numGlobalReadInstructionsB = int(numGlobalReadsB * tensorParametersB["bpeGR"])// \
          int(tensorParametersB["globalReadInstruction"].blockWidth * 4)

      if kernel["enableTDMB"]:
        self.states.b.numVgprGlobalReadOffsets = 0
      elif kernel["BufferLoad"]:
        self.states.b.numVgprGlobalReadOffsets = roundUp(numGlobalReadInstructionsB * self.states.rpgo)
      else:
        numVgprGlobalReadAddressesB = numGlobalReadInstructionsB * self.states.rpga

      if self.states.globalReadIncsUseVgpr:
        numVgprGlobalReadIncsB = kernel["ProblemType"]["NumIndicesSummation"] \
            * self.states.rpga
      else:
        numVgprGlobalReadIncsB = 0

      if kernel["ProblemType"]["MXBlockB"]:
        numGlobalReadsMXSB = kernel["NumLoadsCoalescedMXSB"] \
            * kernel["NumLoadsPerpendicularMXSB"] * kernel["GlobalReadVectorWidthMXSB"]
        numGlobalReadInstructionsMXSB = int(numGlobalReadsMXSB / \
            (tensorParametersMXSB["globalReadInstruction"].blockWidth * 4))

        if kernel["enableTDMB"]:
          self.states.mxsb.numVgprGlobalReadOffsets = 0
        elif kernel["BufferLoad"]:
          self.states.mxsb.numVgprGlobalReadOffsets = roundUp(numGlobalReadInstructionsMXSB * self.states.rpgo)
        else:
          numVgprGlobalReadAddressesMXSB = numGlobalReadInstructionsMXSB * self.states.rpga

        if self.states.globalReadIncsUseVgpr:
          numVgprGlobalReadIncsMXSB = kernel["ProblemType"]["NumIndicesSummation"] \
              * self.states.rpga
        else:
          numVgprGlobalReadIncsMXSB = 0

      # num vgprs: global read addresses M
      if tensorParametersM is not None:
        numGlobalReadsMetadata = kernel["NumLoadsCoalescedMetadata"] \
            * kernel["NumLoadsPerpendicularMetadata"] * kernel["GlobalReadVectorWidthMetadata"]
        numGlobalReadInstructionsMetadata = int(numGlobalReadsMetadata * tensorParametersM["bpe"])//\
            int(tensorParametersM["globalReadInstruction"].blockWidth * 4)
        if kernel["BufferLoad"]:
          self.states.m.numVgprGlobalReadOffsets = roundUp(numGlobalReadInstructionsMetadata * self.states.rpgo)
        if self.states.globalReadIncsUseVgpr:
          numVgprGlobalReadIncsMetadata = kernel["ProblemType"]["NumIndicesSummation"] \
              * self.states.rpga
        else:
          numVgprGlobalReadIncsMetadata = 0


      def GNLCOInit(tc):
        abmatrixinfo = self.states.a
        if tc == 'A':
          abmatrixinfo = self.states.a
        elif tc == 'B':
          abmatrixinfo = self.states.b
        elif tc == 'MXSA':
          abmatrixinfo = self.states.mxsa
        elif tc == 'MXSB':
          abmatrixinfo = self.states.mxsb
        elif tc == 'Metadata':
          abmatrixinfo = self.states.m

        if (tc in ("A", "B")) and kernel["DirectToLds%s"%tc] and kernel["UseGeneralizedNLCOne%s"%tc]:
          isMixedPrec = (kernel["ProblemType"]["DataTypeA"].numBytes() != kernel["ProblemType"]["DataTypeB"].numBytes())
          lrvw = kernel["LocalReadVectorWidth"]
          grvw = kernel["GlobalReadVectorWidth%c"%tc]
          bpe = kernel["ProblemType"]["DataType%s"%tc].numBytes()
          LdsStride = kernel["VectorWidth%s"%tc] * bpe * kernel["DepthU"]
          MinLdsBlockSizePerPad = (kernel[f"GlobalReadVectorWidth%s"%tc] * bpe) * kernel["WavefrontSize"]
          isM0PadEnough = LdsStride >= MinLdsBlockSizePerPad

          # Currently only supported for 16b, DTL, TLU=0 and grvw == lrvw
          if kernel["ProblemType"]["DataType"].numBytes() == 2 and not isMixedPrec \
             and kernel["ProblemType"]["TLU%s"%tc] == 0 and lrvw == grvw and \
             not isM0PadEnough:
            abmatrixinfo.gRDtlSwizzlePerpBlockSize = kernel["VectorWidth%s"%tc]
            abmatrixinfo.gRDtlSwizzleParaBlockSize = kernel["MatrixInstK"] // (kernel["LocalReadVectorWidth"])
          else:
            abmatrixinfo.gRDtlSwizzlePerpBlockSize = 0
            abmatrixinfo.gRDtlSwizzleParaBlockSize = 0

          ntpl = kernel["NumTotalPackedLoads%s"%tc]
          if kernel["ProblemType"]["TLU%s"%tc] == 1 and not kernel["enableLDSTr%s"%tc]:
            usePerpPerm = False
          elif kernel["ProblemType"]["TLU%s"%tc] == 1 and kernel["enableLDSTr%s"%tc]:
            usePerpPerm = (ntpl & (ntpl-1)) == 0
          else:
            # Currently only VW=1,2 is supported due to how the local read offset
            # is currently computed. Supporting VW=1,2 only required small modifications
            # to the offset calc.
            # TODO: Add support for VW=4,8, this will require more changes in LR offset
            # calculations
            usePerpPerm = False if kernel["VectorWidth%s"%tc] > 2 or kernel["ProblemType"]["DataType"].numBytes() == 2 else True

          permBlock = kernel["MatrixInstK"] if kernel["ProblemType"]["TLU%s"%tc] == 1 \
            else kernel["VectorWidth%s"%tc] * kernel["MatrixInstM"]
          abmatrixinfo.gNLCPermBlock  = permBlock
          abmatrixinfo.gNLCPerpStride = min([8, 2**int(math.log(ntpl, 2)), permBlock]) if usePerpPerm else 1
        else:
          abmatrixinfo.gNLCPerpStride = 1
          abmatrixinfo.gNLCPermBlock = 1
          abmatrixinfo.gRDtlSwizzlePerpBlockSize = 0
          abmatrixinfo.gRDtlSwizzleParaBlockSize = 0

      GNLCOInit('A')
      GNLCOInit('B')
      GNLCOInit('MXSA')
      GNLCOInit('MXSB')
      GNLCOInit('Metadata')

      numVgprAddressDbg = self.states.rpga if self.debugConfig.debugKernel else 0

      ####################################
      # num vgprs: c write address
      # 1 address where to write first value
      # 1 tmp address where to write current value

      ####################################
      # VGPR Assignment
      ####################################
      vgprIdx = 0
      papEnabled = self.isPrefetchAcrossPersistentEnabled(kernel)

      if bool(kernel["ProblemType"]["MXBlockA"]) ^ bool(kernel["ProblemType"]["MXBlockB"]):
        self.states.startMXDummyValuVgpr = vgprIdx
        vgprIdx += 2

      # MXScaleVgprInterleave (see _mxsInterleavePlan): the MXSA valu block becomes the region
      # shared by the MXSA and MXSB scales and the MXSB valu block is empty; packs and G2L
      # follow as usual. The region keeps the default length when the layout fits in it, and a
      # longer one is taken only when the accumulators keep their place. The scale-bank rule it
      # avoids is gfx1250's.
      self.states.mxsInterleave = None
      mxsPlan, mxsRegionLen = None, 0
      if self.do["MXScaleVgprInterleave"] and kernel["ISA"][:2] == (12, 5) \
         and kernel["ProblemType"]["MXBlockA"] and kernel["ProblemType"]["MXBlockB"]:
        mxsPlan, mxsRegionLen, reason = self._mxsInterleaveRegion(
            kernel, tensorParametersMXSA, tensorParametersMXSB, vgprIdx, papEnabled,
            lambda regionLen, start=vgprIdx: self._layoutMXScaleVgprs(kernel, start, papEnabled, regionLen))
        if mxsPlan is None:
          # The block sizes are only known here (TileSpan, 2D scales): kernels the interleave
          # does not fit keep the default layout.
          print2("MXScaleVgprInterleave not applied (%s): %s" % (reason, self.states.kernelName))
      numValuMXSA = mxsRegionLen if mxsPlan else self.states.mxsa.numVgprValu
      numValuMXSB = 0 if mxsPlan else self.states.mxsb.numVgprValu

      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.startVgprValu = vgprIdx
        vgprIdx += numValuMXSA
        numVgprValuPackMXSA = 0
        if not kernel["UnrollMajorLDSMXSA"]:
          self.states.mxsa.startVgprValuPack = vgprIdx
          if self.states.lrvwTileMXSA > 1:
            numVgprValuPackMXSA = ceil(kernel["VectorWidthMXSA"] / self.states.bpr) * kernel["MIWaveTileMXSA"] // kernel["VectorWidthMXSA"] * kernel["InnerUnroll"] * numVgprBufferFor(self.states, "MXSA") * kernel["MIInputPerThreadMXSA"]
            if self.states.packDTVA:
              # pack DTV case, double the number
              numVgprValuPackMXSA *= 2
          else:
            numVgprValuPackMXSA = self.states.mxsa.numVgprValuPerBlock * kernel["InnerUnroll"] * self.states.numVgprBufferPackMXSA * int(4 - 1)
        vgprIdx += numVgprValuPackMXSA
        self.states.mxsa.startVgprG2L = None
        if not kernel["DirectToLdsMXSA"] or self.do["KeepDirectToLdsAlloc"]:
          # DirectToVgpr + pack or input conversion case, overlap G2L and ValuPack
          if self.states.packDTVA and not papEnabled:
            self.states.mxsa.startVgprG2L = self.states.mxsa.startVgprValuPack
          elif self.states.convDTVA and not papEnabled:
            self.states.mxsa.startVgprG2L = self.states.mxsa.startVgprValu
          # if PGR = True, PAP could be possibly enabled, we move G2LA later to prevent it from being reclaimed
          # otherwise, put G2L here since it can overlap valu
          if (not kernel["PrefetchGlobalRead"]) and not papEnabled: # g2l can overlap valu
            self.states.mxsa.startVgprG2L = self.states.mxsa.startVgprValu
            vgprIdx = self.states.mxsa.startVgprValu  \
                + max(numValuMXSA + numVgprValuPackMXSA, self.states.mxsa.numVgprG2LAllocated)

      if kernel["ProblemType"]["MXBlockB"]:
        if not mxsPlan:
          vgprIdx = self._alignMXSB(kernel, vgprIdx)

        self.states.mxsb.startVgprValu = vgprIdx
        vgprIdx += numValuMXSB
        numVgprValuPackMXSB = 0
        if not kernel["UnrollMajorLDSMXSB"]:
          self.states.mxsb.startVgprValuPack = vgprIdx
          if self.states.lrvwTileMXSB > 1:
            numVgprValuPackMXSB = ceil(kernel["VectorWidthMXSB"] / self.states.bpr) * kernel["MIWaveTileMXSB"] // kernel["VectorWidthMXSB"] * kernel["InnerUnroll"] * numVgprBufferFor(self.states, "MXSB") * kernel["MIInputPerThreadMXSB"]
            if self.states.packDTVB:
              # pack DTV case, double the number
              numVgprValuPackMXSB *= 2
          else:
            numVgprValuPackMXSB = self.states.mxsb.numVgprValuPerBlock * kernel["InnerUnroll"] * self.states.numVgprBufferPackMXSB * int(4 - 1)
        vgprIdx += numVgprValuPackMXSB
        self.states.mxsb.startVgprG2L = None
        if not kernel["DirectToLdsMXSB"] or self.do["KeepDirectToLdsAlloc"]:
          # DirectToVgpr + pack or input conversion case, overlap G2L and ValuPack
          if self.states.packDTVB and not papEnabled:
            self.states.mxsb.startVgprG2L = self.states.mxsb.startVgprValuPack
          elif self.states.convDTVB and not papEnabled:
            self.states.mxsb.startVgprG2L = self.states.mxsb.startVgprValu
          # if PGR = True, PAP could be possibly enabled, we move G2LA later to prevent it from being reclaimed
          # otherwise, put G2L here since it can overlap valu
          if (not kernel["PrefetchGlobalRead"]) and not papEnabled: # g2l can overlap valu
            self.states.mxsb.startVgprG2L = self.states.mxsb.startVgprValu
            vgprIdx = self.states.mxsb.startVgprValu  \
                + max(numValuMXSB + numVgprValuPackMXSB, self.states.mxsb.numVgprG2LAllocated)
        if mxsPlan:
          # MXSB scales live in the shared region; its BASE symbol shares the MXSA start.
          self.states.mxsb.startVgprValu = self.states.mxsa.startVgprValu

      if kernel["ProblemType"]["MXBlockA"] and not papEnabled:
        if self.states.mxsa.startVgprG2L is None and self.states.mxsa.numVgprG2LAllocated > 0:
          # TODO: alignment hack, figure out a better solution
          vgprIdx = ((vgprIdx+1)//2)*2
          self.states.mxsa.startVgprG2L = vgprIdx;
          if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
            vgprIdx += self.states.mxsa.numVgprG2LAllocated * 2
          else:
            vgprIdx += self.states.mxsa.numVgprG2LAllocated

      if kernel["ProblemType"]["MXBlockB"] and not papEnabled:
        if self.states.mxsb.startVgprG2L is None and self.states.mxsb.numVgprG2LAllocated > 0:
          # TODO: alignment hack, figure out a better solution
          vgprIdx = ((vgprIdx+1)//2)*2
          self.states.mxsb.startVgprG2L = vgprIdx;
          if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
            vgprIdx += self.states.mxsb.numVgprG2LAllocated * 2
          else:
            vgprIdx += self.states.mxsb.numVgprG2LAllocated

      vgprIdx = (vgprIdx+1)//2*2
      self.states.lastValuMXSAB = vgprIdx
      # The WMMA scale operands have no s_set_vgpr_msb field, so a resident scale
      # block, which grows with the resident k-tiles, has to end below v256.
      if "MXSB" in self.rapResidentTcs(kernel):
        assert self.states.mxsb.startVgprValu + self.states.mxsb.numVgprValu <= 256, \
          "ReuseAcrossPersistent: the resident MXSB block runs past v255"

      if mxsPlan:
        # The accumulators start here (c.startVgprValu below).
        self.placeMXScaleInterleave(kernel, mxsPlan, self.states.mxsa.startVgprValu,
                                    self.states.mxsa.startVgprValu + mxsRegionLen, vgprIdx)
        self.states.mxsInterleave = mxsPlan

      self.states.totalAgprs      = 0
      self.states.totalMixedAgprs = 0
      self.states.maxLimitAgprs   = self.states.regCaps["PhysicalMaxVgpr"] - self.states.regCaps["MaxVgpr"]
      self.states.c.startVgprValu = vgprIdx; vgprIdx += self.states.c.numVgprValu

      if kernel["EnableMatrixInstruction"]:
        # MI kernels can overlap C-tile w/ AB-tile up until writeback. Illustrated below:
        # |<-------------- valuC -------------->|<-->|
        # |------------|-----------|------------|----|
        #   lastValuAB ^           ^            ^    ^  (ValuA, ValuB)
        #         lastVgprForReads ^            ^    ^  (localWriteAddr, globalReadOffser, G2L, localReadAddr)
        #                             lastValuC ^    ^  (ValuC)
        #                               vgprForStore ^  (other vgpr used in store section)
        self.states.serializedStore = True

        ########################################
        # AGPR Allocation
        ########################################
        if not kernel["MIArchVgpr"]:
          self.states.totalAgprs = self.states.c.numVgprValu
          if self.states.totalAgprs > self.states.maxLimitAgprs:
            self.states.totalMixedAgprs = self.states.totalAgprs - self.states.maxLimitAgprs
            self.states.totalAgprs      = self.states.maxLimitAgprs
          vgprIdx = self.states.c.startVgprValu + self.states.totalMixedAgprs
          self.states.c.numVgprValu = self.states.totalMixedAgprs

      #----------------------------------
      # Move to the front and bypass to tail loop
      self.states.startVgprMisc = vgprIdx

      # BufferLoad:
      # Uses a resource descriptor (SRD) which is stored in 4 SGPRs and thus shared by all work-items.
      # Each work-item also uses  a unique 32-bit offset into vgprGlobalReadOffset.  These offsets are set when
      # the tile is initialized and stay constant through the execution of the kernel.
      # The base address in the SRD is updated when the algorithm moves to a new tile
      # BufferLoad disables the gptGlobalReadAddr used in flat addressing.
      if kernel["BufferLoad"]:
        self.startVgprGlobalReadOffsetA = vgprIdx
        vgprIdx += 1 if kernel["_UseSgprForGRO"] else self.states.a.numVgprGlobalReadOffsets
        self.startVgprGlobalReadOffsetB = vgprIdx
        vgprIdx += 1 if kernel["_UseSgprForGRO"] else self.states.b.numVgprGlobalReadOffsets
        if kernel["ProblemType"]["FusedA2A"] == "A2AGemm" and not kernel["UseSubtileImpl"]:
          self.startVgprA2ARowB = vgprIdx
          vgprIdx += 1
        if kernel["ProblemType"]["MXBlockA"]:
          self.startVgprGlobalReadOffsetMXSA = vgprIdx
          vgprIdx += 1 if kernel["_UseSgprForGRO"] else self.states.mxsa.numVgprGlobalReadOffsets
        if kernel["ProblemType"]["MXBlockB"]:
          self.startVgprGlobalReadOffsetMXSB = vgprIdx
          vgprIdx += 1 if kernel["_UseSgprForGRO"] else self.states.mxsb.numVgprGlobalReadOffsets
        if kernel["ProblemType"]["Sparse"]:
          self.startVgprGlobalReadOffsetMetadata = vgprIdx
          if kernel["DirectToVgprSparseMetadata"]:
            miWaveTile = kernel["MIWaveTileB"] if kernel["ProblemType"]["Sparse"] == 2 else kernel["MIWaveTileA"]
            vgprIdx += miWaveTile
          else:
            vgprIdx += 1 if kernel["_UseSgprForGRO"] else self.states.m.numVgprGlobalReadOffsets
      else:
        # TODO: alignment hack, figure out a better solution
        vgprIdx = ((vgprIdx+1)//2)*2
        self.startVgprGlobalReadAddressesA = vgprIdx
        vgprIdx += numVgprGlobalReadAddressesA
        self.startVgprGlobalReadAddressesB = vgprIdx
        vgprIdx += numVgprGlobalReadAddressesB
        if kernel["ProblemType"]["MXBlockA"]:
          self.startVgprGlobalReadAddressesMXSA = vgprIdx
          vgprIdx += numVgprGlobalReadAddressesMXSA
        if kernel["ProblemType"]["MXBlockB"]:
          self.startVgprGlobalReadAddressesMXSB = vgprIdx
          vgprIdx += numVgprGlobalReadAddressesMXSB

      if not kernel["LocalWriteUseSgprA"]:
        self.states.a.startVgprLocalWriteAddr = vgprIdx
        vgprIdx += self.states.a.numVgprLocalWriteAddr

      if not kernel["LocalWriteUseSgprB"]:
        self.states.b.startVgprLocalWriteAddr = vgprIdx
        vgprIdx += self.states.b.numVgprLocalWriteAddr

      # num vgprs: GL2 prefetch addresses
      if kernel["PrefetchGL2"]:
        self.gl2PrefetchInit(kernel, tensorParametersA, tensorParametersB)

      if kernel["ProblemType"]["MXBlockA"]:
        if not kernel["LocalWriteUseSgprMXSA"]:
          self.states.mxsa.startVgprLocalWriteAddr = vgprIdx
          vgprIdx += self.states.mxsa.numVgprLocalWriteAddr

      if kernel["ProblemType"]["MXBlockB"]:
        if not kernel["LocalWriteUseSgprMXSB"]:
          self.states.mxsb.startVgprLocalWriteAddr = vgprIdx
          vgprIdx += self.states.mxsb.numVgprLocalWriteAddr

      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        if self.states.combineLocalAddresses:
          self.states.m.startVgprLocalWriteAddr = self.states.m.startVgprLocalReadAddr
        else:
          self.states.m.startVgprLocalWriteAddr = vgprIdx
          vgprIdx += self.states.m.numVgprLocalWriteAddr

      self.startVgprGlobalReadIncsA = vgprIdx
      vgprIdx += numVgprGlobalReadIncsA
      self.startVgprGlobalReadIncsB = vgprIdx
      vgprIdx += numVgprGlobalReadIncsB
      if kernel["ProblemType"]["MXBlockA"]:
        self.startVgprGlobalReadIncsMXSA = vgprIdx
        vgprIdx += numVgprGlobalReadIncsMXSA
      if kernel["ProblemType"]["MXBlockB"]:
        self.startVgprGlobalReadIncsMXSB = vgprIdx
        vgprIdx += numVgprGlobalReadIncsMXSB
      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        self.startVgprGlobalReadIncsMetadata = vgprIdx
        vgprIdx += numVgprGlobalReadIncsMetadata

      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        self.states.m.startVgprLocalReadAddr = vgprIdx
        vgprIdx += self.states.m.numVgprLocalReadAddr
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.startVgprLocalReadAddr = vgprIdx
        vgprIdx += self.states.mxsa.numVgprLocalReadAddr
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.startVgprLocalReadAddr = vgprIdx
        vgprIdx += self.states.mxsb.numVgprLocalReadAddr
      self.states.a.startVgprLocalReadAddr = vgprIdx
      vgprIdx += self.states.a.numVgprLocalReadAddr
      self.states.b.startVgprLocalReadAddr = vgprIdx
      vgprIdx += self.states.b.numVgprLocalReadAddr

      # ----------------------------
      # TODO: alignment hack, figure out a better solution
      boolMoveLocalReadAddrA = False
      boolMoveLocalReadAddrB = False
      if (vgprIdx % 2) == 1:
        if (self.states.a.numVgprLocalReadAddr % 2) == 1:
          boolMoveLocalReadAddrA = True
          self.states.b.startVgprLocalReadAddr -= self.states.a.numVgprLocalReadAddr
          vgprIdx -= self.states.a.numVgprLocalReadAddr
        elif (self.states.b.numVgprLocalReadAddr % 2) == 1:
          boolMoveLocalReadAddrB = True
          vgprIdx -= self.states.b.numVgprLocalReadAddr

      if self.states.IncLdsBufSwitch:
        # Need backup for the first LocalReadAddr only (others will be calculated from the first one)
        self.states.a.startVgprLocalReadAddrOrig = vgprIdx
        vgprIdx += 1 if self.states.a.numVgprLocalReadAddr > 0 else 0
        if kernel["ProblemType"]["MXBlockA"]:
          self.states.mxsa.startVgprLocalReadAddrOrig = vgprIdx
          vgprIdx += 1 if self.states.mxsa.numVgprLocalReadAddr > 0 else 0
        self.states.b.startVgprLocalReadAddrOrig = vgprIdx
        vgprIdx += 1 if self.states.b.numVgprLocalReadAddr > 0 else 0
        if kernel["ProblemType"]["MXBlockB"]:
          self.states.mxsb.startVgprLocalReadAddrOrig = vgprIdx
          vgprIdx += 1 if self.states.mxsb.numVgprLocalReadAddr > 0 else 0

      # ----------------------------
      # TODO: alignment hack, figure out a better solution
      vgprIdx = ((vgprIdx+1)//2)*2
      # VGPR banks (bank = vgpr % 4).
      # Skip for WMMA_V3: VgprA and VgprC are loaded in different cycles.
      if(self.states.archCaps["VgprBank"] and not self.states.asmCaps["HasWMMA_V3"]):
        sameBank = (self.states.c.startVgprValu % 4) == (vgprIdx % 4)
        if self.states.asmCaps["HasWMMA_V1"] and kernel["EnableMatrixInstruction"]:
          # gfx11 WMMA reads A/B/C in lockstep; A sharing C's bank costs +2 cyc.
          if sameBank:
            vgprIdx += 2
        elif not sameBank:
          vgprIdx += 2
      # dot2: alignment hack for wider local read
      if kernel["UseDotInstruction"] and kernel["InnerUnroll"] > 1:
        vgprIdx = ((vgprIdx+3)//4)*4

      # RAP: the resident A block covers the whole K extent, so unlike the usual
      # two-buffer ValuA it can span a 256-register boundary. s_set_vgpr_msb
      # carries an operand's high bits from that operand's base index, so a
      # single WMMA A operand must not straddle the boundary. Aligning the block
      # start to one operand width guarantees that, because 256 is a multiple of
      # it. Aligning to a fixed larger constant instead would waste registers the
      # store stage needs.
      if "A" in self.rapResidentTcs(kernel):
        operandVgprs = max(1, int(kernel["MIInputPerThreadA"] * tensorParametersA["bpe"] // self.states.bpr))
        vgprIdx = ((vgprIdx + operandVgprs - 1)//operandVgprs)*operandVgprs

      self.states.startVgpr = vgprIdx

      self.states.a.startVgprValu = vgprIdx
      vgprIdx += self.states.a.numVgprValu

      numVgprValuPackA = 0
      if tensorParametersA["bpe"] < 4 and not kernel["UnrollMajorLDSA"] and not kernel["enableLDSTrA"]:
        self.states.a.startVgprValuPack = vgprIdx
        if self.states.lrvwTileA > 1:
          numVgprValuPackA = ceil(kernel["VectorWidthA"] * tensorParametersA["bpe"] / self.states.bpr) * kernel["MIWaveTileA"] // kernel["VectorWidthA"] * kernel["InnerUnroll"] * numVgprBufferFor(self.states, "A") * kernel["MIInputPerThreadA"]
          if self.states.packDTVA:
            # pack DTV case, double the number
            numVgprValuPackA *= 2
          elif (kernel["UsePLRPack"] and self.states.numItersPLR):
            numVgprValuPackA //= 2
        else:
          numVgprValuPackA = self.states.a.numVgprValuPerBlock * kernel["InnerUnroll"] * self.states.numVgprBufferPackA * (int(4/tensorParametersA["bpeDS"]) - 1)
      vgprIdx += numVgprValuPackA
      self.states.a.startVgprG2L = None
      if (not kernel["DirectToLdsA"] or self.do["KeepDirectToLdsAlloc"]) and not kernel["enableTDMA"]:
        # DirectToVgpr + pack or input conversion case, overlap G2L and ValuPack
        if self.states.packDTVA:
          self.states.a.startVgprG2L = self.states.a.startVgprValuPack
        elif self.states.convDTVA:
          self.states.a.startVgprG2L = self.states.a.startVgprValu
        # if PGR = True, PAP could be possibly enabled, we move G2LA later to prevent it from being reclaimed
        # otherwise, put G2L here since it can overlap valu
        if (not kernel["PrefetchGlobalRead"]): # g2l can overlap valu
          self.states.a.startVgprG2L = self.states.a.startVgprValu
          vgprIdx = self.states.a.startVgprValu  \
              + max(self.states.a.numVgprValu + numVgprValuPackA, self.states.a.numVgprG2LAllocated)

      # TODO: alignment hack, figure out a better solution
      if(self.states.archCaps["VgprBank"]):
        residual = (vgprIdx % 4)
        if (residual % 2) == 0:
          # if 2-aligned bank(bank0 and bank2), move to bank1 or bank3.
          vgprIdx += 1
        if kernel["ISA"][:2] == (12, 5):
          vgprIdx = ((vgprIdx+1)//2)*2
      else:
        vgprIdx = ((vgprIdx+1)//2)*2

      # RAP: a resident B block spans the whole K extent too, so it gets the same
      # operand-width alignment as a resident A block above, applied after the
      # bank adjustment so the start only moves up.
      if "B" in self.rapResidentTcs(kernel):
        operandVgprs = max(1, int(kernel["MIInputPerThreadB"] * tensorParametersB["bpe"] // self.states.bpr))
        vgprIdx = ((vgprIdx + operandVgprs - 1)//operandVgprs)*operandVgprs

      self.states.b.startVgprValu = vgprIdx
      vgprIdx += self.states.b.numVgprValu
      numVgprValuPackB = 0
      if tensorParametersB["bpe"] < 4 and not kernel["UnrollMajorLDSB"] and not kernel["enableLDSTrB"]:
        self.states.b.startVgprValuPack = vgprIdx
        if self.states.lrvwTileB > 1:
          numVgprValuPackB = ceil(kernel["VectorWidthB"] * tensorParametersB["bpe"] / self.states.bpr) * kernel["MIWaveTileB"] // kernel["VectorWidthB"] * kernel["InnerUnroll"] * numVgprBufferFor(self.states, "B") * kernel["MIInputPerThreadB"]
          if self.states.packDTVB:
            # pack DTV case, double the number
            numVgprValuPackB *= 2
          elif (kernel["UsePLRPack"] and self.states.numItersPLR):
            numVgprValuPackB //= 2
        else:
          numVgprValuPackB = self.states.b.numVgprValuPerBlock * kernel["InnerUnroll"] * self.states.numVgprBufferPackB * (int(4/tensorParametersB["bpeDS"]) - 1)
      vgprIdx += numVgprValuPackB
      self.states.b.startVgprG2L = None
      if (not kernel["DirectToLdsB"] or self.do["KeepDirectToLdsAlloc"]) and not kernel["enableTDMB"]:
        # DirectToVgpr + pack  or input conversion case, overlap G2L and ValuPack
        if self.states.packDTVB:
          self.states.b.startVgprG2L = self.states.b.startVgprValuPack
        elif self.states.convDTVB:
          self.states.b.startVgprG2L = self.states.b.startVgprValu
        # if PGR = True, PAP could be possibly enabled, we move G2LB later to prevent it from being reclaimed
        # otherwise, put G2L here since it can overlap valu
        if (not kernel["PrefetchGlobalRead"]): # g2l can overlap valu
          self.states.b.startVgprG2L = self.states.b.startVgprValu
          vgprIdx = self.states.b.startVgprValu \
              + max(self.states.b.numVgprValu + numVgprValuPackB, self.states.b.numVgprG2LAllocated)

      if ((tensorParametersA["bpe"] < 4 and not kernel["UnrollMajorLDSA"]) or                                 \
          (tensorParametersB["bpe"] < 4 and not kernel["UnrollMajorLDSB"]) or                                 \
          (kernel["ProblemType"]["Sparse"] and not kernel["UnrollMajorLDSMetadata"] and (kernel["MIInputPerThreadMetadata"] == 4))) \
          and (kernel["ProblemType"]["DataType"].isInt8() or kernel["ProblemType"]["DataType"].is8bitFloat()) or \
          (self.states.asmCaps["HasSWMMAC_gfx1250"] and kernel["ProblemType"]["Sparse"] and not kernel["UnrollMajorLDSMetadata"]):
        self.states.a.startVgprValuPackTemp = vgprIdx
        self.states.b.startVgprValuPackTemp = vgprIdx
        vgprIdx += 1

      self.states.a.startVgprValuCvtTemp = -1
      self.states.b.startVgprValuCvtTemp = -1
      if kernel["ConvertAfterDS"]:
        if ((tensorParametersA["bpe"] > tensorParametersA["bpeDS"]) and kernel["ProblemType"]["DataTypeA"].is8bitFloat()):
          self.states.a.startVgprValuCvtTemp = vgprIdx
        if ((tensorParametersB["bpe"] > tensorParametersB["bpeDS"]) and kernel["ProblemType"]["DataTypeB"].is8bitFloat()):
          self.states.b.startVgprValuCvtTemp = vgprIdx
        if self.states.a.startVgprValuCvtTemp != -1 or self.states.b.startVgprValuCvtTemp != -1:
          vgprIdx += 2

      if kernel["ProblemType"]["Sparse"]:
        if kernel["DirectToVgprSparseMetadata"]:
          self.states.m.startVgprValu = vgprIdx
          vgprIdx += self.states.m.numVgprValu
        else:
          # TODO: alignment hack, figure out a better solution
          vgprIdx = ((vgprIdx+1)//2)*2
          if(self.states.archCaps["VgprBank"]):
            vgprIdx += 1
          # gfx1250
          if self.states.m.numVgprValu >= 2:
            vgprIdx = ((vgprIdx+1)//2)*2
          self.states.m.startVgprValu = vgprIdx
          vgprIdx += self.states.m.numVgprValu
          numVgprValuPackMetadata = 0
          if not kernel["UnrollMajorLDSMetadata"] and not kernel["enableLDSTrMetadata"]:
            self.states.m.startVgprValuPack = vgprIdx
            if self.states.lrvwTileMetadata > 1:
              numVgprValuPackMetadata = roundUp(kernel["VectorWidthMetadata"] * tensorParametersM["bpe"] / self.states.bpr) * kernel["MIWaveTileMetadata"] // kernel["VectorWidthMetadata"] * kernel["InnerUnroll"] * self.states.numVgprBuffer * kernel["MIInputPerThreadMetadata"]
            else:
              numVgprValuPackMetadata = (kernel["MIInputPerThreadMetadata"]-1) * kernel["MIWaveTileMetadata"] * kernel["InnerUnroll"] * self.states.numVgprBufferPackMetadata
          vgprIdx += numVgprValuPackMetadata
          self.states.m.startVgprG2L = None
          if not kernel["PrefetchGlobalRead"]: # g2l can overlap valu
            self.states.m.startVgprG2L = self.states.m.startVgprValu
            vgprIdx = self.states.m.startVgprValu  \
                + max(self.states.m.numVgprValu + numVgprValuPackMetadata, self.states.m.numVgprG2LAllocated)

      # Registers allocated above this point can be used as temps during setup
      # Registers above here are reserved in initC, near the end of the setup
      # code
      if kernel.get("UseLoopModel", False) and not kernel["NoTailLoop"] \
          and not kernel["ReuseAcrossPersistent"]:
        # The tail frees this contiguous ValuA/B range, then checks out one
        # full tail slab for each operand.  If VG shrinks the main-loop rings
        # below that fixed tail footprint, reserve padding here before local
        # read swap/Serial registers fragment the range.  Shrinking VG must
        # never increase the kernel's high-water mark.
        tailEnd = self.states.a.startVgprValu
        for tc, tP, state in (
            ("A", tensorParametersA, self.states.a),
            ("B", tensorParametersB, self.states.b),
        ):
          if state.numVgprValu <= 0 or kernel["DirectToVgpr" + tc]:
            continue
          tailEnd = ((tailEnd + 1) // 2) * 2
          tailEnd += (self.loopModelTailValuRegs(kernel, tc)
                      or state.numVgprValu)
          tailEnd += self.tailLoopValuPackRegs(kernel, tP, tc)
        vgprIdx = max(vgprIdx, tailEnd)
      self.states.lastValuAB = vgprIdx

      #-----------
      self.states.firstVgprForReads = vgprIdx
      if self.states.a.startVgprG2L is None and self.states.a.numVgprG2LAllocated > 0:
        # TODO: alignment hack, figure out a better solution
        vgprIdx = ((vgprIdx+1)//2)*2
        self.states.a.startVgprG2L = vgprIdx
        if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
          vgprIdx += self.states.a.numVgprG2LAllocated*2
        else:
          vgprIdx += self.states.a.numVgprG2LAllocated

      if self.states.b.startVgprG2L is None and self.states.b.numVgprG2LAllocated > 0:
        # TODO: alignment hack, figure out a better solution
        vgprIdx = ((vgprIdx+1)//2)*2
        self.states.b.startVgprG2L = vgprIdx
        if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
          vgprIdx += self.states.b.numVgprG2LAllocated*2
        else:
          vgprIdx += self.states.b.numVgprG2LAllocated

      if papEnabled and kernel["ProblemType"]["MXBlockA"]:
        if self.states.mxsa.startVgprG2L is None and self.states.mxsa.numVgprG2LAllocated > 0:
          # Keep MX scale PAP data in the durable read range instead of the
          # low MXS/VALU area that post-loop code may reuse.
          vgprIdx = ((vgprIdx+1)//2)*2
          self.states.mxsa.startVgprG2L = vgprIdx
          if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
            vgprIdx += self.states.mxsa.numVgprG2LAllocated*2
          else:
            vgprIdx += self.states.mxsa.numVgprG2LAllocated

      if papEnabled and kernel["ProblemType"]["MXBlockB"]:
        if self.states.mxsb.startVgprG2L is None and self.states.mxsb.numVgprG2LAllocated > 0:
          # Keep MX scale PAP data in the durable read range instead of the
          # low MXS/VALU area that post-loop code may reuse.
          vgprIdx = ((vgprIdx+1)//2)*2
          self.states.mxsb.startVgprG2L = vgprIdx
          if ("ULSGRODoubleG2L" in kernel) and kernel["ULSGRODoubleG2L"] == 1:
            vgprIdx += self.states.mxsb.numVgprG2LAllocated*2
          else:
            vgprIdx += self.states.mxsb.numVgprG2LAllocated

      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        if self.states.m.startVgprG2L is None and self.states.m.numVgprG2LAllocated > 0:
          # TODO: alignment hack, figure out a better solution
          vgprIdx = ((vgprIdx+1)//2)*2
          self.states.m.startVgprG2L = vgprIdx; vgprIdx += self.states.m.numVgprG2LAllocated

      # GlobalRead, LocalWrite, LocalRead, G2L can be reclaimed, extend the "lastVgprForReads" value
      self.states.lastVgprForReads = vgprIdx

      if boolMoveLocalReadAddrA:
        self.states.a.startVgprLocalReadAddr = vgprIdx
        vgprIdx += self.states.a.numVgprLocalReadAddr
      elif boolMoveLocalReadAddrB:
        self.states.b.startVgprLocalReadAddr = vgprIdx
        vgprIdx += self.states.b.numVgprLocalReadAddr

      #-----------
      if kernel["ProblemType"]["Gradient"] and kernel["ProblemType"]["UseBias"]:
        if kernel["ProblemType"]["BiasSrc"] == "A":
          self.states.bias.numVgprValu = kernel["MIWaveTile"][0]
        elif kernel["ProblemType"]["BiasSrc"] == "B":
          self.states.bias.numVgprValu = kernel["MIWaveTile"][1]
        else:
          self.states.bias.numVgprValu = 0
        self.states.bias.numVgprValu *= max(kernel["ProblemType"]["ComputeDataType"].numRegisters(), 1)
      else:
        self.states.bias.numVgprValu = 0
      self.states.bias.startVgprValu = vgprIdx
      vgprIdx += self.states.bias.numVgprValu

      #-----------
      if kernel["ProblemType"]["OutputAmaxD"]:
        self.startVgprAmaxOut = vgprIdx
        self.startVgprAmaxOutB = vgprIdx + 1
        vgprIdx += 2

      self.states.startVgprAddressDbg = vgprIdx
      vgprIdx += numVgprAddressDbg

      # for cgemm or zgemm + MIAV case, allocate 2 or 4 vgpr for alpha calculation (cannot use tmp vgpr in write batch)
      if kernel["ProblemType"]["DataType"].isComplex() \
        and kernel["MIArchVgpr"]:

        # need proper alignment
        vgprIdx = ((vgprIdx+2 - 1)//2)*2
        self.states.startVgprAlphaTmp = vgprIdx
        vgprIdx += kernel["ProblemType"]["DataType"].numRegisters()

      # for swapping vgpr offsets of different lds buffers
      if self.states.a.numVgprLocalReadSwapAddr > 0:
        self.states.a.startVgprLocalReadSwapAddr = vgprIdx
        vgprIdx += 1
      if self.states.mxsa.numVgprLocalReadSwapAddr > 0:
        self.states.mxsa.startVgprLocalReadSwapAddr = vgprIdx
        vgprIdx += self.states.mxsa.numVgprLocalReadSwapAddr
      if self.states.m.numVgprLocalReadSwapAddr > 0:
        self.states.m.startVgprLocalReadSwapAddr = vgprIdx
        vgprIdx += 1
      if self.states.b.numVgprLocalReadSwapAddr > 0:
        self.states.b.startVgprLocalReadSwapAddr = vgprIdx
        vgprIdx += 1
      if self.states.mxsb.numVgprLocalReadSwapAddr > 0:
        self.states.mxsb.startVgprLocalReadSwapAddr = vgprIdx
        vgprIdx += self.states.mxsb.numVgprLocalReadSwapAddr
      if self.states.a.numVgprLocalWriteSwapAddr > 0:
        self.states.a.startVgprLocalWriteSwapAddr = vgprIdx
        vgprIdx += 1
      if self.states.m.numVgprLocalWriteSwapAddr > 0:
        self.states.m.startVgprLocalWriteSwapAddr = vgprIdx
        vgprIdx += 1
      if self.states.b.numVgprLocalWriteSwapAddr > 0:
        self.states.b.startVgprLocalWriteSwapAddr = vgprIdx
        vgprIdx += 1
      if kernel["ProblemType"]["MXBlockA"]:
        if self.states.mxsa.numVgprLocalWriteSwapAddr > 0:
          self.states.mxsa.startVgprLocalWriteSwapAddr = vgprIdx
          vgprIdx += 1
      if kernel["ProblemType"]["MXBlockB"]:
        if self.states.mxsb.numVgprLocalWriteSwapAddr > 0:
          self.states.mxsb.startVgprLocalWriteSwapAddr = vgprIdx
          vgprIdx += 1

      # X32F Emulation initializations
      # meaning of variables
      # useDirect32XEmulation (separate values for A and B):
      #   True: allocate extra buffer (either full (tranpose only) or interleave) to eliminate extra v_mov
      #   False: use temp Treg only for conversion (need some v_mov)
      # TF32EmuUseTransposeCode (separate values for A and B. For wider local read(lrvwTile>1) only):
      #   True: Generate extra transpose code (with v_swap)
      #   False: Use index tranpose and no tranpose code
      #          This is for cvt + sub only (means not dot2, not mfma)
      # TF32EmuInterleaveTreg:
      #   True: Allocate T reg with interleaving X regs for dest of local read
      #            T0-3
      #            X4-7
      #            T4-7
      #            X8-11
      #            ....
      #         This works with useDirect32XEmulation=Trie
      #         Wider local read case, we need TransposeCode=True
      #   False: Does not use interleave layout
      #         ider local read + index transpose case, this needs to be False
      # TF32/F32X Inf support: gated by the F32XEmulationInfSupport hardware
      # capability (on for gfx1250+, off for gfx950). Inf handling changes the
      # numerical result, so it is a platform capability rather than a kernel
      # parameter. Only meaningful under F32X emulation.
      self.states.useTF32EmuInfSupport = bool(kernel["UseF32XEmulation"]) and bool(self.states.archCaps.get("F32XEmulationInfSupport", False))

      def initTF32Emu():
        # for UseF32XEmulation only
        if not kernel["UseF32XEmulation"]:
          return 0, 0
        self.states.a.useDirect32XEmulationThis = self.states.a.useDirect32XEmulationNext = kernel["UseDirect32XEmulation"]
        self.states.b.useDirect32XEmulationThis = self.states.b.useDirect32XEmulationNext = kernel["UseDirect32XEmulation"]
        self.states.mxsa.useDirect32XEmulationThis = False
        self.states.mxsb.useDirect32XEmulationThis = False
        self.states.a.TF32EmuUseTransposeCode = False
        self.states.b.TF32EmuUseTransposeCode = False
        self.states.mxsa.TF32EmuUseTransposeCode = False
        self.states.mxsb.TF32EmuUseTransposeCode = False
        self.states.a.TF32EmuInterleaveTreg = False
        self.states.b.TF32EmuInterleaveTreg = False
        self.states.mxsa.TF32EmuInterleaveTreg = False
        self.states.mxsb.TF32EmuInterleaveTreg = False
        # do prefetch and scheduling for full pack code
        # this sceduling opt is for non CMS. No need to enable it for CMS
        self.states.doFullPackCodePrefetch = kernel["UsePLRPack"] and not kernel["UseCustomMainLoopSchedule"]
        # prefetch pack/prePack scheduling for non CMS only
        # We do not enable any ppack scheduling optimizations for PLR=0
        if (not kernel["UseCustomMainLoopSchedule"]) and self.states.numItersPLR:
          # enabhe prepack scheduling for this loop only for DTLA + B
          if kernel["DirectToLds"] == 1:
            # do packPre scheduling for This loop only not CLR or SubIter
            self.states.doPackPreSchedulingThisLoop = (not kernel["ClusterLocalRead"]) or kernel["ForceUnrollSubIter"]
          self.states.doPackPreSchedulingNextLoop = True
        if self.states.tailloopInNll:
          # disable all TF32 scheduling if tailloopInNll is enabled
          self.states.doFullPackCodePrefetch = False
          self.states.doPackPreSchedulingThisLoop = False
          self.states.doPackPreSchedulingNextLoop = False
        numVgprsEmuA = initTF32EmuAB(self.states.a, self.states.lrvwTileA)
        numVgprsEmuB = initTF32EmuAB(self.states.b, self.states.lrvwTileB)
        return numVgprsEmuA, numVgprsEmuB
      def initTF32EmuAB(sAorB: ABMatrixInfo, lrvwTile):
        # for UseF32XEmulation only
        if not kernel["UseF32XEmulation"]:
          return 0
        # number of Vreg for interleaveTreg. Half of ValuA or B. Need same block number as Valu
        numVForInterleave = sAorB.numVgprValu // 2
        numVForIndexTranspose = sAorB.numVgprValuPerBlock
        if kernel["ForceUnrollSubIter"]:
          # SubIter case, we devide local read into half at each prefetch
          numVForIndexTranspose //= 2
        # full prefetch pack case, we need to allocate full ValuA/B buffers
        if self.states.doFullPackCodePrefetch:
          if kernel["UseDirect32XEmulationInterleaveTreg"]:
            # use conventional Treg allocatin (interleaved Treg and Xreg)
            numV = numVForInterleave
            # enable TF32EmuInterleaveTreg
            sAorB.TF32EmuInterleaveTreg = True
          else:
            # allocate single full buffer as dest of local read
            numV = numVForIndexTranspose
          sAorB.useDirect32XEmulationThis = True
          sAorB.useDirect32XEmulationNext = True
          if kernel["UseMFMAF32XEmulation"]:
            # use transpose code for MFMA
            sAorB.useTransposeCodeThis = True
            sAorB.useTransposeCodeNext = True
          return numV
        # reg layout setting
        # At init stage, seting is same for this and next
        if sAorB.useDirect32XEmulationThis:
          # enable TF32EmuInterleaveTreg
          sAorB.TF32EmuInterleaveTreg = True
          numV = numVForInterleave
          if lrvwTile > 1:
            # useDirect32XEmulation case
            # Use wider local read + transpose code
            sAorB.useTransposeCodeThis = True
            sAorB.useTransposeCodeNext = True
        else:
           # no useDirect32XEmulation case, use temp reg version
           numV = adjustNumVForTF32Emu(sAorB, lrvwTile)
        return numV

      def adjustNumVForTF32Emu(sAorB: ABMatrixInfo, lrvwTile):
        # for UseF32XEmulation only
        if not kernel["UseF32XEmulation"]:
          return 0
        # no T reg for both This and Next Loop
        if lrvwTile > 1:
          # use tranpose code for wider local read
          sAorB.useTransposeCodeThis = True
          sAorB.useTransposeCodeNext = True
        numV = 0
        # disable TF32EmuInterleaveTreg
        sAorB.TF32EmuInterleaveTreg = False
        sAorB.useDirect32XEmulationThis = False
        sAorB.useDirect32XEmulationNext = False
        return numV

      def checkVregOverflowTF32Emu(vgprIdx, numV):
        # for UseF32XEmulation only
        if not kernel["UseF32XEmulation"]:
          return False
        # Do not allow adjustment for CMS or doFullPackCodePrefetch
        if kernel["UseCustomMainLoopSchedule"] or self.states.doFullPackCodePrefetch:
          return False
        # We need to consider 2 more vreg (Serial tmp)
        # Looks like we need more tmp vreg at tailloop
        # So far, max 32 tmp vregs might be used.
        # set 2 + 32 as buffer (tentative)
        # MFMA case, need 2 more
        bufferVregNum = 2 + 32
        if kernel["UseMFMAF32XEmulation"]:
          bufferVregNum += 2
        return vgprIdx + bufferVregNum + numV > self.states.regCaps["MaxVgpr"]

      # initial TF32Emu setting
      numVgprsEmuA, numVgprsEmuB = initTF32Emu()
      # numVreg adjustment
      # step 1 Adjustment for lrvwTileA/B==1
      #   start from B
      needAdjustment = checkVregOverflowTF32Emu(vgprIdx, numVgprsEmuA + numVgprsEmuB)
      if needAdjustment and self.states.lrvwTileB == 1:
        numVgprsEmuB = adjustNumVForTF32Emu(self.states.b, self.states.lrvwTileB)
      #   then, check A
      needAdjustment = checkVregOverflowTF32Emu(vgprIdx, numVgprsEmuA + numVgprsEmuB)
      if needAdjustment and self.states.lrvwTileA == 1 and not self.states.doFullPackCodePrefetch:
        numVgprsEmuA = adjustNumVForTF32Emu(self.states.a, self.states.lrvwTileA)
      # step 2 Adjustment for lrvwTileA/B>1
      #   start from B
      needAdjustment = checkVregOverflowTF32Emu(vgprIdx, numVgprsEmuA + numVgprsEmuB)
      if needAdjustment and self.states.lrvwTileB > 1 and not self.states.doFullPackCodePrefetch:
        numVgprsEmuB = adjustNumVForTF32Emu(self.states.b, self.states.lrvwTileB)
      #   then, checkA
      needAdjustment = checkVregOverflowTF32Emu(vgprIdx, numVgprsEmuA + numVgprsEmuB)
      if needAdjustment and self.states.lrvwTileA > 1 and not self.states.doFullPackCodePrefetch:
        numVgprsEmuA = adjustNumVForTF32Emu(self.states.a, self.states.lrvwTileA)
      # final adjustment
      # disable UseMFMAF32XEmulation and save 2 vregs
      if kernel["UseMFMAF32XEmulation"]:
        if checkVregOverflowTF32Emu(vgprIdx, numVgprsEmuA + numVgprsEmuB):
          # disable UseMFMAF32XEmulation and use Dot2 instead
          kernel["UseMFMAF32XEmulation"] = False
          kernel["UseDot2F32XEmulation"] = True

      # TF32 Emu Inf support: 1 vreg holding the v_cmp_class_f32 mask constant (0x204)
      if self.states.useTF32EmuInfSupport:
        self.states.startVgprInfCheck = vgprIdx
        vgprIdx+=1
      # vreg allocation for UseMFMAF32XEmulation
      if kernel["UseMFMAF32XEmulation"]:
        vgprIdx = ((vgprIdx+1)//2)*2 #align 64 bit
        self.states.startVgprIdentityMatrix = vgprIdx
        vgprIdx+=2
      numVgprsEmu = numVgprsEmuA + numVgprsEmuB
      self.states.a.numVgprEmu = numVgprsEmuA
      self.states.b.numVgprEmu = numVgprsEmuB
      if numVgprsEmu > 0:
        #align 64 bit
        vgprIdx = ((vgprIdx+1)//2)*2
        self.states.a.startVgprCvt = vgprIdx
        vgprIdx += numVgprsEmuA # for vgpr 32XEmulation A
        self.states.b.startVgprCvt = vgprIdx
        vgprIdx += numVgprsEmuB # for vgpr 32XEmulation B

      if isPersistent(kernel) and self.isPersistentConstantsToVgprEnabled(kernel):
        numSKConsts = len(self.persistentConstVgprNames(kernel))
        self.states.startVgprPersistentConsts = vgprIdx
        self.states.numVgprSKConsts = numSKConsts
        vgprIdx += numSKConsts

      # Per-tensor temp VGPRs for XF32 cvt+sub residual computation.
      # A and B each get a dedicated temp so that _interleavePackAB can
      # safely interleave their residual sequences without clobbering.
      if kernel["UseF32XEmulation"] and not kernel["UseMFMAF32XEmulation"] and not kernel["UseDot2F32XEmulation"]:
        self.states.a.tmpVgprCvtSub = vgprIdx
        vgprIdx += 1
        self.states.b.tmpVgprCvtSub = vgprIdx
        vgprIdx += 1
  
      # The prefetch addresses start on an even register. From an odd index, Serial takes
      # the slot that alignment would leave empty.
      serialFirst = bool(kernel["PrefetchGL2"]) and vgprIdx % 2 == 1
      if serialFirst:
        self.states.startVgprSerial = vgprIdx
        vgprIdx += 1
      if kernel["PrefetchGL2"]:
        vgprIdx = self.allocGL2PrefetchAddrVgprs(kernel, tensorParametersA, tensorParametersB, vgprIdx)

      # TODO: Serial is always the first/last register in the pool so the store
      # code doesn't have to deal with fragmentation
      if not serialFirst:
        self.states.startVgprSerial = vgprIdx
        vgprIdx += 1 # for vgpr serial id

      self.states.totalVgprs = max(vgprIdx, self.states.c.numVgprValu)
      if self.states.totalVgprs < 0 or self.states.totalVgprs > self.states.regCaps["MaxVgpr"]:
        print("warning: total VGPRS (%d) overflowed max VGPRS (%d)." % (self.states.totalVgprs, self.states.regCaps["MaxVgpr"]))

      agprLimit = self.states.regCaps["PhysicalMaxVgpr"] - self.states.regCaps["MaxVgpr"]
      if self.states.totalAgprs > agprLimit:
        raise RuntimeError("Generating asm kernel error: total agpr: %u not in [0, %u].\n" % (self.states.totalAgprs, agprLimit) )
  
      # VGPR alloc marker


    def vgprAllocationImplSubtile():
      self.states.maxLimitAgprs   = self.states.regCaps["PhysicalMaxVgpr"] - self.states.regCaps["MaxVgpr"]
      if kernel["EnableMatrixInstruction"]:
        #jgolds bpeCinternal because we are allocating accumulation registers here
        self.states.c.numVgprValu = (kernel["ThreadTile0"]*kernel["ThreadTile1"]*self.states.bpeCinternal)//self.states.bpr

      vgprIdx = 0
      self.states.startVgprSerial = vgprIdx;
      vgprIdx += 1
      #self.states.c.startVgprValu = vgprIdx;

      #vgprIdx += self.states.c.numVgprValu
      if isPersistent(kernel) and self.isPersistentConstantsToVgprEnabled(kernel):
        numSKConsts = len(self.persistentConstVgprNames(kernel))
        self.states.startVgprPersistentConsts = vgprIdx
        self.states.numVgprSKConsts = numSKConsts
        vgprIdx += numSKConsts

      # GL2 prefetch: init tp fields and allocate address VGPRs
      if kernel["PrefetchGL2"]:
        self.gl2PrefetchInit(kernel, tensorParametersA, tensorParametersB)
        vgprIdx = self.allocGL2PrefetchAddrVgprs(kernel, tensorParametersA, tensorParametersB, vgprIdx)

      self.states.totalVgprs = vgprIdx

      return


    # Dispatch to different VGPR allocation logic for subtile-based impl
    if kernel["UseSubtileImpl"]:
      vgprAllocationImplSubtile()
    else:
      vgprAllocationImplClassic()

    ########################################
    # SGPR Allocation
    ########################################

    ####################################
    # num sgprs: initial kernel state
    self.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=True, printRP=False)
    numSgprAddressD = self.states.rpga # til end
    numSgprAddressC = self.states.rpga # til end
    numSgprAddressA = self.states.rpga # til read offsets
    if kernel["ProblemType"]["MXBlockA"]:
      numSgprAddressMXSA = self.states.rpga
    numSgprAddressB = self.states.rpga # til read offsets
    if kernel["ProblemType"]["MXBlockB"]:
      numSgprAddressMXSB = self.states.rpga
    numSgprAddressWS = self.states.rpga
    numSgprAddressFlags = self.states.rpga

    numSgprAddressMetadata = self.states.rpga if kernel["ProblemType"]["Sparse"] else 0

    # would not less than 1 reg,
    # since even if ComputeType = H, we still pass the arg as a 32-bit (concate two 16-bit)
    numSgprAlpha = max(1,int(self.states.bpeCinternal/4))
    # Reserved even when UseBeta is False, so the layout does not depend on UseBeta.
    numSgprBeta  = max(1,int(self.states.bpeCinternal/4)) if kernel["ProblemType"]["UseBeta"] else max(1,int(self.states.bpeCinternal/4))
    self.states.e.numSgprStrides = kernel["ProblemType"]["NumIndicesC"]
    self.states.d.numSgprStrides = kernel["ProblemType"]["NumIndicesC"]
    self.states.c.numSgprStrides = kernel["ProblemType"]["NumIndicesC"]
    self.states.gate.numSgprStrides = kernel["ProblemType"]["NumIndicesC"]
    self.states.a.numSgprStrides = len(kernel["ProblemType"]["IndexAssignmentsA"])
    if kernel["ProblemType"]["MXBlockA"]:
      self.states.mxsa.numSgprStrides = len(kernel["ProblemType"]["IndexAssignmentsMXSA"])
    self.states.b.numSgprStrides = len(kernel["ProblemType"]["IndexAssignmentsB"])
    if kernel["ProblemType"]["MXBlockB"]:
      self.states.mxsb.numSgprStrides = len(kernel["ProblemType"]["IndexAssignmentsMXSB"])
    if not kernel["ProblemType"]["UseInitialStridesCD"]:
      self.states.e.numSgprStrides -= 1
      self.states.d.numSgprStrides -= 1
      self.states.c.numSgprStrides -= 1
      self.states.gate.numSgprStrides -= 1
    if not kernel["ProblemType"]["UseInitialStridesAB"]:
      self.states.a.numSgprStrides -= 1
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numSgprStrides -= 1
      self.states.b.numSgprStrides -= 1
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numSgprStrides -= 1
    if kernel["ProblemType"]["Sparse"]:
      self.states.m.numSgprStrides = len(kernel["ProblemType"]["IndexAssignmentsMetadata"])
      if not kernel["ProblemType"]["UseInitialStridesAB"]:
        self.states.m.numSgprStrides -= 1
    else:
      self.states.m.numSgprStrides = 0
    self.states.numSgprSizesSum = kernel["ProblemType"]["NumIndicesSummation"]
    self.states.numSgprSizesFree = kernel["ProblemType"]["NumIndicesC"]
    self.states.numActivationTypeArgSize = 0 # Will change to 1 if activationType == All
    self.states.numActivationArgSize = max(1, int(kernel["ProblemType"]["DestDataType"].numRegisters()))
    self.states.numactivationArgTotalSize = self.states.numActivationArgSize * kernel["ProblemType"]["ActivationType"].getAdditionalArgNum()
    self.states.numSgprAddressDbg = self.states.rpga if self.debugConfig.debugKernel else 0

    ####################################
    # num sgprs: global read increments
    if self.states.globalReadIncsUseVgpr:
      self.states.a.numSgprGlobalReadIncs = 0
      self.states.b.numSgprGlobalReadIncs = 0
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numSgprGlobalReadIncs = 0
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numSgprGlobalReadIncs = 0
      self.states.m.numSgprGlobalReadIncs = 0
    else:
      self.states.a.numSgprGlobalReadIncs = kernel["ProblemType"]["NumIndicesSummation"] * self.states.rpgo
      self.states.b.numSgprGlobalReadIncs = kernel["ProblemType"]["NumIndicesSummation"] * self.states.rpgo
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.mxsa.numSgprGlobalReadIncs = kernel["ProblemType"]["NumIndicesSummation"] * self.states.rpgo
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.mxsb.numSgprGlobalReadIncs = kernel["ProblemType"]["NumIndicesSummation"] * self.states.rpgo
      self.states.m.numSgprGlobalReadIncs = kernel["ProblemType"]["NumIndicesSummation"] * self.states.rpgo
      # check for constSgprGlobalReadInc
      # use const version of GlobalReadInc for the following case
      # - StreamK (not GSU)
      # - no staggerUCode
      # - TLUA false for A, TLUB false for B
      # - numSgprGlobalReadIncs is 1
      # - the tensor's unroll dimension is not mirrored
      # - the MX scale layout is not swizzled: a swizzled (HostPreSwizzle /
      #   InMemorySwizzle) scale block advances by Size{tile}/MXBlockFree *
      #   DepthU/MXBlock*bpe per unroll step (MXBlockFree=1 is 1D; see
      #   GSU.graIncrements), which is only known at runtime,
      #   so those increments must stay in SGPRs. Subtile is exempt: it builds its
      #   own descriptors and never reads GlobalReadIncs, so holding the SGPR there
      #   only costs registers that MX kernels, which Solution forces onto subtile
      #   on gfx950, cannot spare.
      # - A and B do not ride separate wave-separated TDM descriptor sets: those
      #   read GlobalReadIncsA/B as SGPR operands (every-wave and shared-set
      #   increments, the paired selects, the StreamK K-offset, the HalfPLR mask)
      mxSwizzledScale = kernel.get("MXScaleFormat", "NoSwizzle") in ("InMemorySwizzle", "HostPreSwizzle") \
                        and not kernel["UseSubtileImpl"]
      unrollDim = kernel["ProblemType"]["IndicesSummation"][self.states.unrollIdx]
      unrollMirrored = lambda tc: unrollDim in kernel["ProblemType"]["MirrorDims%s" % tc]
      if isPersistent(kernel) and (not self.states.staggerUCode) and not self.tdmSeparateABDescriptors(kernel):
        if kernel["ProblemType"]["TLUA"] == False:
          if self.states.a.numSgprGlobalReadIncs == 1 and not unrollMirrored("A"):
            # use const GR Inc
            self.states.a.useConstSgprGlobalReadIncs = True
            # do not allocate GRInc sgpr
            self.states.a.numSgprGlobalReadIncs = 0
          if kernel["ProblemType"]["MXBlockA"] and not mxSwizzledScale:
            if self.states.mxsa.numSgprGlobalReadIncs == 1 and not unrollMirrored("MXSA"):
              # use const GR Inc
              self.states.mxsa.useConstSgprGlobalReadIncs = True
              # do not allocate GRInc sgpr
              self.states.mxsa.numSgprGlobalReadIncs = 0
        if kernel["ProblemType"]["TLUB"] == False:
          if self.states.b.numSgprGlobalReadIncs == 1 and not unrollMirrored("B"):
            # use const GR Inc
            self.states.b.useConstSgprGlobalReadIncs = True
            # do not allocate GRInc sgpr
            self.states.b.numSgprGlobalReadIncs = 0
          if kernel["ProblemType"]["MXBlockB"] and not mxSwizzledScale:
            if self.states.mxsb.numSgprGlobalReadIncs == 1 and not unrollMirrored("MXSB"):
              # use const GR Inc
              self.states.mxsb.useConstSgprGlobalReadIncs = True
              # do not allocate GRInc sgpr
              self.states.mxsb.numSgprGlobalReadIncs = 0

    ########################################
    # SGPR Assignment according to AMDGPU-ABI
    ########################################
    self.defineSgpr("KernArgAddress", self.states.rpga)
    assert(self.sgprs["KernArgAddress"] ==  0) # kernarg is passed to kernel as SGPR0

    self.defineSgpr("WorkGroup0", 1)
    self.defineSgpr("WorkGroup1", 1)

    wg=2

    for idx in kernel["ProblemType"]["IndicesBatch"]:
      if not isPackedIndex(kernel,idx):
        self.defineSgpr("WorkGroup%u"%wg, 1)
        wg+=1

    if kernel["enableTDMA"] or kernel["enableTDMB"]:
      self.defineSgpr("WaveIdx", 1)

    clusterComp = ClusterLoadTDM.find(self)
    if clusterComp:
      clusterComp.declareSgprs(self, kernel)

    # SGPR above are user SGPR which are set by GPU hardware when the kernel is launched
    self.states.firstInitSgpr = self.sgprPool.size()

    # Commenting the conditional assignment of SGPR for ArgType
    # since the General Batched GEMM will also use this value like
    # Grouped GEMM but has to piggy back on Strided Batched GEMM logic.
    #if kernel["ProblemType"]["SupportUserArgs"]:
    # 0: normal, 1: hbm, 2: user args, 3: general batched;
    # bit 8 = TDM wave-parity, bit 9 = device scalar alpha, bit 29 = host pure-gemm call.
    self.defineSgpr("ArgType", 1)

    # To avoid corrupting tmp sgprs that may be used around the assert,
    # reserve some sgprs to save/restore the execmask
    if self.db["EnableAsserts"]:
      self.defineSgpr("SaveExecMask", 2, 2)

    if kernel["GlobalSplitU"] != 0:
      self.defineSgpr("GSUSumIdx", 2, 2)
      self.defineSgpr("GSULog2BpeC", 1)
      self.defineSgpr("GSULog2BpeD", 1)
    self.defineSgpr("StaggerU", 1)
    self.defineSgpr("WGM", 1)

    if kernel["LocalSplitU"] > 1:
      self.defineSgpr("LSUTailLoopOffset", 1)

    # for packed batches without stride restrictions need to do something different here
    assert sorted(kernel["PackedC0IdxChars"]+kernel["PackedC1IdxChars"]) == \
           sorted(set(kernel["PackedC0IdxChars"]+kernel["PackedC1IdxChars"]))
    for idxChar in kernel["PackedC0IdxChars"][:-1]:
      if kernel["MagicDivAlg"]==2:
        self.defineSgpr("MagicAbitSize%s"%idxChar, 1)
    for idxChar in kernel["PackedC1IdxChars"][:-1]:
      if kernel["MagicDivAlg"]==2:
        self.defineSgpr("MagicAbitSize%s"%idxChar, 1)

    # product of all packed dims in the 0 or 1 dimensions:
    if len(kernel["PackedC0IndicesX"]) > 1:
      self.defineSgpr("PackedSize0", 1)
    if len(kernel["PackedC1IndicesX"]) > 1:
      self.defineSgpr("PackedSize1", 1)

    # contractions with multiple summations will use multiple LoopCounters, if PSD=0
    for i in range(kernel["ProblemType"]["NumIndicesSummation"]):
      self.defineSgpr(self.loopCounterName(kernel,i), 1)

    if kernel["ProblemType"]["FusedA2A"] == "A2AGemm":
      self.defineSgpr("A2AW", 1)
      self.defineSgpr("A2AShardCounter", 1)
      self.defineSgpr("A2AShardIdx", 1)
      self.defineSgpr("A2AFeatIdx", 1)
      self.defineSgpr("A2AKLocal", 1)
      self.defineSgpr("A2ABlockLo", 1)
      self.defineSgpr("A2ABlockCount", 1)
      self.defineSgpr("FusedCounterPtr", 2, 2)

    self.defineSgpr("OrigLoopCounter", 1)
    if kernel.get("LDSSegmentBRotate"):
      # B-rotate: per-wave LocalReadAddrB+1 - LocalReadAddrB+0.
      # Defined here (not in defineVariableSgprs) because lraDeclareAddresses is emitted first.
      self.defineSgpr("BRotateLRDelta", 1)
      if segBRotateMidGroup(kernel):
        self.defineSgpr("BRotateMidDelta", 1)
      if mxsbRotateSplit(kernel):
        self.defineSgpr("MXSBRotateLRDelta", 1)
      if mxsbRotateMidGroup(kernel):
        self.defineSgpr("MXSBRotateMidDelta", 1)
    if kernel.get("LDSSegmentARotate"):
      self.defineSgpr("ARotateLRDelta", 1)
      if segARotateMidGroup(kernel):
        self.defineSgpr("ARotateMidDelta", 1)
      if mxsaRotateSplit(kernel):
        self.defineSgpr("MXSARotateLRDelta", 1)
      if mxsaRotateMidGroup(kernel):
        self.defineSgpr("MXSARotateMidDelta", 1)
    if (kernel.get("LDSSegInterleaveOffsets") or {}).get("pairedBuffers"):
      # One mask per name tdmPairedSwapMask gives: a mask per live descriptor SET.
      _owners = list(tdmPairedSwapOwners(kernel) or ["A"])
      if kernel["ProblemType"]["MXBlockA"] or kernel["ProblemType"]["MXBlockB"]:
        _owners += tdmPairedSwapOwners(kernel, True) or ["MXSA"]
      # A scale riding a data tensor's set names that set's owner, so the lists overlap;
      # defining the name twice orphans the first SGPR and overflows the pool.
      for _mask in dict.fromkeys(tdmPairedSwapMask(kernel, _owner) for _owner in _owners):
        self.defineSgpr(_mask, 1)

    # PostLoopStoreInNll: persistent "this tile fuses the store" predicate, precomputed
    # per-tile before the main loop (see computePostLoopFusedStore). It ANDs every
    # fused-store structural sub-guard (no-tail, beta==0, full-tile M/N, StreamK
    # owner, Alpha==1.0, null ScaleAlphaVec) into one bit so all three guard sites
    # collapse to a single flag compare. The fused epilogue does not apply alpha.
    # Defined here (before the nonPostLoopSgpr snapshot below) so it survives
    # endSummation and is live at all guard sites. Only defined when the optimization is
    # eligible so non-PLSIN / non-fp32-compute kernels are unaffected.
    if kernel["PostLoopStoreInNll"] and kernel["ProblemType"]["ComputeDataType"].isSingle():
      self.defineSgpr("PostLoopFusedStore", 1)


    if self.debugConfig.debugKernel:
      self.defineSgpr("AddressDbg", self.states.numSgprAddressDbg)
      self.defineSgpr("DebugKernelItems", 1)

    # the sgprs overlap with wg ids
    # TODO: For subtileimpl, consider shadowInit param as well
    # PostLoopStoreInNll (fp4 subtile weave) reserves SrdD here too — even though
    # subtile kernels never set doShadowInit — so SrdD gets a stable index in the
    # common allocator *before* the deferred loop places SrdWS. This is what
    # prevents the SrdD/SrdWS register-pool collision on StreamK (the old bespoke
    # mid-loop SrdD define grabbed the parked SrdWS registers). The value of SrdD
    # is still computed early (before the main loop) in the kernel body. SrdC is
    # NOT reserved early for the PLSIN path: it is only needed by the post-loop
    # beta/C path and is defined in endSummation, so it stays free as a main-loop
    # temp (parking it through the whole loop would let a temp grab its registers).
    # PostLoopStoreInNll (fp4 subtile weave) SGPR-defer: SrdD is intentionally NOT
    # reserved early here. Reserving it early made it main-loop-resident (survives
    # via nonPostLoopSgpr), costing 4 SGPRs across the whole loop and overflowing
    # MT256x256 fp4. Baseline defines SrdD only *after* endSummation's reclaim, so
    # it never costs main-loop SGPRs. We mirror that: the PLAIN / SkipToEnd post-loop
    # store computes SrdD after the reclaim (globalWriteWorkGroupInit channels=None),
    # and the FUSED NLL store defines a *transient* SrdD from the drain-era pool
    # (buildSubtileFusedStore). Only doShadowInit (never set for subtile) reserves
    # SrdD/SrdC early.
    earlyStoreSrd = self.states.doShadowInit
    if earlyStoreSrd and kernel["BufferStore"]:
      self.defineSgpr("SrdD", 4, 4)
      self.defineSgpr("SrdC", 4, 4)

    self.defineSgpr("NumWorkGroups0", 1)
    self.defineSgpr("NumWorkGroups1", 1)

    # Persistent copy of the grid-wide WG count for the counter3 last-WG election;
    # latched in graWorkGroup because NumWorkGroups0/1 can be borrowed as temps later.
    if kernel["ProblemType"]["FusedA2A"] == "GemmA2A":
      self.defineSgpr("FusedTotalWGs", 1)
      # Counter-block base, loaded once in the prologue. Every region is reached
      # from it by immediate offset (client/src/DeviceContext.cpp).
      # Aligned to 2 because S_ATOMIC_INC takes SBASE as an SGPR pair with the low
      # address bit omitted from the encoding.
      self.defineSgpr("FusedCounterPtr", 2, 2)
      # n_shard = FusedAM / FusedW, divided once in the prologue (W is not a
      # power of two, so this is a real u32 divide, not a shift).
      self.defineSgpr("FusedNShard", 1)
      # ceil(N / (MT1 * tiles per band)), needed by both the counter3 address and the handshake's
      # counter index; latched so the two do not each recompute it.
      self.defineSgpr("FusedTokenTiles", 1)
      # Offset of this WG's peer group within the kernarg segment. Every pointer
      # the epilogue needs for that peer is an immediate off it, so the SDMA
      # emitters do no address arithmetic of their own.
      self.defineSgpr("FusedPeerGroupPtr", 1)

    # Calculate numSgpr preload
    self.states.preloadGuard = []
    self.states.numSgprPreload = 0
    if kernel["PreloadKernArgs"]:
      # kernel argument buffer address needs 2 sgprs, and the workgroup ids need
      # NumIndicesC sgprs past the preload window unless they come from ttmp
      # registers. Must match the restore in KernelWriterAssembly.defineAndResources.
      self.states.numSgprPreload = self.states.archCaps["MaxSgprPreload"] - self.states.rpga
      if not self.states.archCaps["WorkGroupIdFromTTM"]:
        self.states.numSgprPreload -= kernel["ProblemType"]["NumIndicesC"]

      # Safe guard for preload arguments
      while(1):
        tmpSgpr = self.sgprPool.checkOut(1, tag="preloadGuard_tmpSgpr", preventOverflow=False)
        if tmpSgpr >= self.states.archCaps["MaxSgprPreload"]:
          self.sgprPool.checkIn(tmpSgpr)
          break
        self.states.preloadGuard.append(tmpSgpr)

    ###################################
    # Get kernel argument start here
    ###################################
    # get aligned Sgpr index for wider s_load
    self.defineSgpr("SizesFree", self.states.numSgprSizesFree,4)
    # fill empty Sgpr slot caused by Sgpr alignment,
    # because we need following defineSgpr use continuous sgpr
    SgprSlot = []
    currentSize = self.sgprPool.size()
    while (1):
      tempSgpr = self.sgprPool.checkOut(1,"fill empty slot temporarily",preventOverflow=False)
      if tempSgpr >= currentSize:
        self.sgprPool.checkIn(tempSgpr)
        break
      SgprSlot.append(tempSgpr)
    self.defineSgpr("SizesSum", self.states.numSgprSizesSum)
    # A/B input buffers
    self.defineSgpr("AddressA", numSgprAddressA)
    if kernel["ProblemType"]["MXBlockA"]:
      self.defineSgpr("AddressMXSA", numSgprAddressMXSA)
    self.defineSgpr("AddressB", numSgprAddressB)
    if kernel["ProblemType"]["MXBlockB"]:
      self.defineSgpr("AddressMXSB", numSgprAddressMXSB)

    #asm input interface depen
    # A/B strides
    self.defineSgpr("StridesA", self.states.a.numSgprStrides)
    if kernel["ProblemType"]["MXBlockA"]:
      self.defineSgpr("StridesMXSA", self.states.mxsa.numSgprStrides)
    self.defineSgpr("StridesB", self.states.b.numSgprStrides)
    if kernel["ProblemType"]["MXBlockB"]:
      self.defineSgpr("StridesMXSB", self.states.mxsb.numSgprStrides)
    if kernel["ProblemType"]["Sparse"]:
      self.defineSgpr("StridesMetadata", self.states.m.numSgprStrides)

    # metadata buffer
    if kernel["ProblemType"]["Sparse"]:
      self.defineSgpr("AddressMetadata", numSgprAddressMetadata)

    # AddressWS/AddressFlags are the StreamK workspace + synchronizer-flag kernarg
    # pointers. Under StreamKForceDPOnly (SK3 DP-first, gfx1250) the reduction is
    # always the single-kernel tree path and the workspace partials/fixup path is
    # never reached, so both are dead (every runtime reader is constant-folded or
    # removed, see StreamK.py / KernelWriterAssembly.py). Drop them from the kernarg
    # SGPR define to shrink the persistent kernarg footprint (peak .amdhsa_next_free_sgpr
    # -4 SGPRs). The .kd metadata (Components/Signature.py) and the host kernarg builder
    # (ContractionSolution.cpp singleCallArgs) are gated identically so the positional
    # layout stays consistent host<->device.
    if isStreamK(kernel) and kernel["StreamKAtomic"] == 0 and not isPersistentDataParallel(kernel):
      if kernel["InternalSupportParams"]["KernArgsVersion"] < 3:
        self.defineSgpr("AddressWS", numSgprAddressWS)
        self.defineSgpr("AddressFlags", numSgprAddressFlags)
        self.states.numSgprPersistent += numSgprAddressWS + numSgprAddressFlags
      else:
        # ver3 keeps Flags here but moves WS to after alpha/beta, so the pre-Alpha
        # SGPR count stays 4-aligned.
        self.defineSgpr("AddressFlags", numSgprAddressFlags)
        self.states.numSgprPersistent += numSgprAddressFlags

    # Persistent scheduling ABI.
    if isPersistentDataParallel(kernel):
      self.defineSgpr("ItersPerTile", 1)
      self.defineSgpr("PersistentGrid", 1)
      self.states.numSgprPersistent += 2
    elif hasDynamicAssignment(kernel):
      self.defineSgpr("ItersPerTile", 1)
      self.defineSgpr("TotalItems", 1)
      self.defineSgpr("skTiles", 1)
      self.defineSgpr("SKSplit", 1)
      self.defineSgpr("SKItersPerWI", 1)
      self.defineSgpr("skGrid", 1)
      self.states.numSgprPersistent += 6
    elif hasHybridAssignment(kernel):
      # Hybrid SK3+SK4: define exactly the 6 SK3-named SGPRs that hold the
      # kernarg slots; the SK4 reader names (TotalItems, SKTiles, SKSplit,
      # SKItersPerWI, SKGrid) are emitted as RegSet aliases in
      # KernelWriterAssembly.py (SK5 block guarded by emitsParallelReductionSgprAliases).
      # This collapse matches the host's per-mode 6-arg pack
      # (ContractionSolution.cpp SK5 branch). The runtime mode bit
      # (bit 30 of MagicShiftItersPerTile) is extracted into WorkAssignmentMode
      # at preLoop, after which _emitModeExtraction also clears that bit so
      # the SK4 path's read via the SKTiles alias sees a clean value.
      self.defineSgpr("ItersPerTile", 1)
      self.defineSgpr("MagicNumberItersPerTile", 1)
      self.defineSgpr("MagicShiftItersPerTile", 1)
      self.defineSgpr("SKItersPerWG", 1)
      self.defineSgpr("skGrid", 1)
      self.defineSgpr("skTiles", 1)
      self.states.numSgprPersistent += 6
    elif hasStaticAssignment(kernel): # SK3 two-tile ABI
      # StreamK args
      self.defineSgpr("ItersPerTile", 1)
      self.defineSgpr("MagicNumberItersPerTile", 1)
      self.defineSgpr("MagicShiftItersPerTile", 1)
      self.defineSgpr("SKItersPerWG", 1)
      self.defineSgpr("skGrid", 1)
      self.defineSgpr("skTiles", 1)
      self.states.numSgprPersistent += 6

    self.defineSgpr("Alpha", numSgprAlpha, numSgprAlpha)
    self.states.numSgprAlpha = numSgprAlpha
    self.defineSgpr("Beta" if kernel["ProblemType"]["UseBeta"] else "Betapad", numSgprBeta, numSgprBeta)
    self.states.numSgprBeta = numSgprBeta

    # ver3 places AddressWS after alpha/beta, see the StreamK block above.
    if isStreamK(kernel) and kernel["StreamKAtomic"] == 0 and not isPersistentDataParallel(kernel) \
       and kernel["InternalSupportParams"]["KernArgsVersion"] >= 3:
      self.defineSgpr("AddressWS", numSgprAddressWS)
      self.states.numSgprPersistent += numSgprAddressWS

    # D/C output buffers
    self.defineSgpr("AddressD", numSgprAddressD)
    self.defineSgpr("AddressC", numSgprAddressC)

    # C/D strides
    self.defineSgpr("StridesD", self.states.d.numSgprStrides)
    self.defineSgpr("StridesC", self.states.c.numSgprStrides)

    # Batch offset support for general batched GEMM (pointer array mode)
    # Offsets are loaded on-demand from kernel arguments to avoid using persistent SGPRs
    # No SGPR allocation here - offsets loaded directly when applying to addresses

    # for packed batches without stride restrictions need to do something different here
    assert sorted(kernel["PackedC0IdxChars"]+kernel["PackedC1IdxChars"]) == \
           sorted(set(kernel["PackedC0IdxChars"]+kernel["PackedC1IdxChars"]))
    for idxChar in kernel["PackedC0IdxChars"][:-1]:
      self.defineSgpr("MagicNumberSize%s"%idxChar, 1)
      self.defineSgpr("MagicShiftSize%s"%idxChar, 1)
    for idxChar in kernel["PackedC1IdxChars"][:-1]:
      self.defineSgpr("MagicNumberSize%s"%idxChar, 1)
      self.defineSgpr("MagicShiftSize%s"%idxChar, 1)

    if not kernel["UseSubtileImpl"]:
      if kernel["LocalWriteUseSgprA"]:
        self.defineSgpr("LocalWriteAddrA", 1)
      if kernel["LocalWriteUseSgprB"]:
        self.defineSgpr("LocalWriteAddrB", 1)
      if kernel["ProblemType"]["Sparse"] and kernel["LocalWriteUseSgprMetadata"]:
        self.defineSgpr("LocalWriteAddrMetadata", 1)
      if kernel["ProblemType"]["MXBlockA"] and kernel["LocalWriteUseSgprMXSA"]:
          self.defineSgpr("LocalWriteAddrMXSA", 1)
      if kernel["ProblemType"]["MXBlockB"] and kernel["LocalWriteUseSgprMXSB"]:
          self.defineSgpr("LocalWriteAddrMXSB", 1)

    # Allocate registers to swap between lds buffers
    if self.states.useCommonSgprSwap and not kernel["UseSubtileImpl"]:
      self.defineSgpr("SwapCommon", 1)
    elif not kernel["UseSubtileImpl"] and (kernel["StoreSwapAddr"]):
      if kernel["LocalWriteUseSgprA"]:
        self.defineSgpr("SwapA", 1)
      if kernel["LocalWriteUseSgprB"]:
        self.defineSgpr("SwapB", 1)
      if kernel["ProblemType"]["MXBlockA"] and kernel["LocalWriteUseSgprMXSA"]:
          self.defineSgpr("SwapMXSA", 1)
      if kernel["ProblemType"]["MXBlockB"] and kernel["LocalWriteUseSgprMXSB"]:
          self.defineSgpr("SwapMXSB", 1)
      if kernel["ProblemType"]["Sparse"] and kernel["LocalWriteUseSgprMetadata"]:
        self.defineSgpr("SwapMetadata", 1)

    if ((kernel["GlobalSplitU"] == -1 or kernel["GlobalSplitU"] > 0) and (kernel["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel" or kernel["AdaptiveGemmGSUA"] == 1)):
      self.defineSgpr("AddressTD", numSgprAddressD, align=2)
      self.states.numSgprAddressGSUSync += numSgprAddressD
      self.defineSgpr("Synchronizer", 2, align=2)
      self.states.numSgprAddressGSUSync += 2
      self.defineSgpr("GSUSync", 1)
      self.states.numSgprAddressGSUSync += 1

    if kernel["GlobalSplitU"] != 0 or kernel["AdaptiveGemmNTAB"] != 0:
      self.defineSgpr("GSU", 1)  # Can't move to the front because of the preload arguments

    # Collect SGPRs to allocate via the deferred interleaved loop.
    # Using a list allows allocation order to be controlled, minimising
    # alignment holes (e.g. keeping the pool on a 4-aligned boundary
    # immediately before any 4-aligned SrdWS allocation).
    requiredUnalignedSgprVar = []
    requiredAligned4SgprVar = []

    if isPersistent(kernel):
      Component.WorkAssignment.find(self).registerRequirements(
          self, kernel, requiredUnalignedSgprVar, requiredAligned4SgprVar)

    if kernel["UseSubtileImpl"]:
      # DTL addressing SGPRs not needed when TDM handles global-to-LDS
      if not (kernel["enableTDMA"] and kernel["enableTDMB"]):
        requiredUnalignedSgprVar.append("LocalWriteBaseAddrA")
        requiredUnalignedSgprVar.append("LocalWriteBaseAddrB")
        if kernel["ProblemType"]["MXBlockA"]:
          requiredUnalignedSgprVar.append("LocalWriteBaseAddrMXSA")
        if kernel["ProblemType"]["MXBlockB"]:
          requiredUnalignedSgprVar.append("LocalWriteBaseAddrMXSB")
        if rotatesLdsBuffers(kernel):
          # Three buffers are stepped through by phase, not toggled by a swap mask.
          tcs = ["A", "B"] + (["MXSA"] if kernel["ProblemType"]["MXBlockA"] else []) \
                           + (["MXSB"] if kernel["ProblemType"]["MXBlockB"] else [])
          requiredUnalignedSgprVar.extend(rotationSgprNames(tcs))
        else:
          requiredUnalignedSgprVar.append("SwapA")
          requiredUnalignedSgprVar.append("SwapB")
          if kernel["ProblemType"]["MXBlockA"]:
            requiredUnalignedSgprVar.append("SwapMXSA")
          if kernel["ProblemType"]["MXBlockB"]:
            requiredUnalignedSgprVar.append("SwapMXSB")
        # A macrotile that is an odd number of 16-row MMA tiles (one wave, odd
        # MIWaveTile) starts in the second half of a 32-row scale swizzle group
        # for every other workgroup: remember that parity (set per tile in
        # computeLoadSrd, consumed by the scale local-read address setup).  With
        # several waves in the dim the macrotile is whole groups and the parity
        # is per wave instead, computed in the setup code.
        for _d, _tc in ((0, "MXSA"), (1, "MXSB")):
          if isOddScaleDim(kernel, _d) and kernel["MIWaveGroup"][_d] == 1:
            requiredUnalignedSgprVar.append("ScaleStartParity%s" % _tc)
      if kernel["ProblemType"]["Sparse"] and kernel["LocalWriteUseSgprMetadata"]:
        requiredUnalignedSgprVar.append("SwapMetadata")

    # Base snapshots for the subtile TDM persistent-loop re-base. Defined before
    # the nonPostLoopSgpr population so they survive the loop, like AddressA/B.
    if kernel["UseSubtileImpl"] and kernel["enableTDMA"] and kernel["enableTDMB"]:
      self.defineSgpr("AddressABase", numSgprAddressA, 2)
      self.defineSgpr("AddressBBase", numSgprAddressB, 2)

    # Actual allocation: prioritise 4-aligned SGPRs whenever the pool is
    # already on a 4-aligned boundary, otherwise consume unaligned ones.
    while len(requiredUnalignedSgprVar) or len(requiredAligned4SgprVar):
      if self.sgprPool.size() % 4 == 0 and len(requiredAligned4SgprVar):
        var = requiredAligned4SgprVar.pop()
        self.defineSgpr(var, 4, 4)
      elif len(requiredUnalignedSgprVar):
        var = requiredUnalignedSgprVar.pop()
        self.defineSgpr(var, 1)

    # These SGPRs aren't used right away, add them to sgpr pool temporarily
    if self.states.doShadowInit and kernel["BufferStore"]:
      self.addSgprVarToPool("SrdC")
    if isStreamK(kernel) and kernel["StreamKAtomic"] == 0:
      self.addSgprVarToPool("SrdWS")

    # gfx1250 frees the SK constant SGPRs later in movePersistentConstantsToVgpr
    # after their values have been copied to VGPRs. Freeing them here would let
    # temp allocs clobber kernel arguments before they are copied.
    #------------------------
    # Registers defined below this point are not available in the post-loop
    # Post-loop is after tail loop exits, ie the store code.
    # (we reclaim them to use as temps, typically for execmasks)
    # Mostly impacts flat kernels and GSU edge since these need SGPR
    # for conditionals
    for key, _ in self.sgprs.items():
      self.states.nonPostLoopSgpr.append(key)
    # Manually remove some additional unused sgpr.
    # With PrefetchAcrossPersistent, loop counters must survive the
    # post-loop store phase so setupNewTile can use them in the
    # prefetch tail.
    keepLoopCounters = isPersistent(kernel) and self.isPrefetchAcrossPersistentEnabled(kernel)
    if not keepLoopCounters:
      for i in range(kernel["ProblemType"]["NumIndicesSummation"]):
        self.states.nonPostLoopSgpr.remove(self.loopCounterName(kernel,i))
      self.states.nonPostLoopSgpr.remove("OrigLoopCounter")

    if not isPersistent(kernel):
      # Persistent loop requires arguments to remain for next tile
      self.states.nonPostLoopSgpr.remove("WGM")
      self.states.nonPostLoopSgpr.remove("AddressA")
      self.states.nonPostLoopSgpr.remove("AddressB")
      self.states.nonPostLoopSgpr.remove("StridesA")
      self.states.nonPostLoopSgpr.remove("StridesB")
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.nonPostLoopSgpr.remove("AddressMXSA")
        self.states.nonPostLoopSgpr.remove("StridesMXSA")
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.nonPostLoopSgpr.remove("AddressMXSB")
        self.states.nonPostLoopSgpr.remove("StridesMXSB")

    self.states.preloadScaleA = False
    self.states.preloadScaleB = False
    if kernel["ProblemType"]["UseScaleAB"] == "Scalar":
      if kernel["ProblemType"]["DataTypeA"].numRegisters() > kernel["ProblemType"]["MacDataTypeA"].numRegisters():
        self.states.preloadScaleA = True
      if kernel["ProblemType"]["DataTypeB"].numRegisters() > kernel["ProblemType"]["MacDataTypeB"].numRegisters():
        self.states.preloadScaleB = True

      for preloadScale, name in zip([self.states.preloadScaleA, self.states.preloadScaleB], ['A','B']):
        if preloadScale:
          self.defineSgpr("AddressScale%s"%name, 2, 2)
          self.defineSgpr("Scale%s"%name, numSgprAlpha, numSgprAlpha if numSgprAlpha > 1 else 2)


    self.states.numSgprToLoad = self.states.numSgprSizesFree + self.states.numSgprSizesSum + \
      numSgprAddressD + numSgprAddressC + numSgprAddressA + numSgprAddressB + numSgprAlpha + numSgprAddressMetadata + \
      (numSgprAddressMXSA if kernel["ProblemType"]["MXBlockA"] else 0) + \
      (numSgprAddressMXSB if kernel["ProblemType"]["MXBlockB"] else 0) + \
      numSgprBeta + \
      self.states.d.numSgprStrides + self.states.c.numSgprStrides + self.states.a.numSgprStrides + self.states.b.numSgprStrides + self.states.m.numSgprStrides + \
      (self.states.mxsa.numSgprStrides if kernel["ProblemType"]["MXBlockA"] else 0) + \
      (self.states.mxsb.numSgprStrides if kernel["ProblemType"]["MXBlockB"] else 0) + \
      self.states.numSgprPersistent + \
      len(kernel["PackedC0IdxChars"][:-1])*2 + len(kernel["PackedC1IdxChars"][:-1])*2
    # Get kernel argument end here
    ###################################

    # put unused Sgpr back to SgprPool
    while SgprSlot:
      tempSgpr = SgprSlot.pop(0)
      self.sgprPool.checkIn(tempSgpr)

    # Abs SW instruction prefetch base SGPRs.
    # Reserve 3 contiguous SGPRs with an even-aligned base for the StinkyTofu abs static pass,
    # which inserts the prefetch burst
    #   (s_getpc_b64 -> s_add_i32 -> s_add_u32 -> s_addc_u32 -> s_prefetch_inst)
    # at kernel entry-begin:
    #   s[base:base+1] = even-aligned 64-bit address pair (s_getpc_b64 / s_prefetch_inst base)
    #   s[base+2]      = scratch (PC-rel offset, then klength=31 for the slength operand)
    # The burst runs BEFORE the kernarg preload shuffle has moved preloaded arguments out of their
    # launch SGPRs, so with PreloadKernArgs the base pair MUST NOT alias the live-in preload region
    # s[0:MaxSgprPreload). checkOutAligned() returns the lowest free aligned block, which can fall
    # inside that region (e.g. s20 == SrdC, holding a preloaded stride at entry), so temporarily
    # reserve s[0:MaxSgprPreload) to force the base above it (mirrors the preloadGuard above). The
    # base triple's check-in is DEFERRED to label_MultiGemmEnd (KernelWriterAssembly), so it stays
    # reserved across the prolog for the dynamic CFG-target ladder and is reclaimed by
    # defineVariableSgprs right after MGE (net +0). Fallback: immediate check-in when do["PreLoop"]
    # is off. Stream-K / non-gfx1250 are excluded from allocation entirely (see below).
    self.states.swPrefetchAbsBaseSgpr = -1
    self.states.swPrefetchAbsBaseSgprPendingCheckIn = -1
    # Only gfx1250 non-Stream-K kernels reserve the abs base; leaving baseSgpr = -1 makes both
    # abs passes no-op. Stream-K is unsupported (may be GSU0, so sgprGSU can be unset, and its
    # SrdWS prolog SGPRs would collide with the base); non-gfx1250 never uses s_prefetch_inst.
    # The StreamK/ISA guards below mirror the resolver (defense-in-depth).
    swpAbsRequested = resolveSwInstructionPrefetch(
        kernel.get("SwInstructionPrefetch", SW_INSTRUCTION_PREFETCH_AUTO),
        self.states.archCaps["HasScalarInstPrefetch"],
        bool(isPersistent(kernel)),
        kernel["ProblemType"]["DataType"].isDouble())[1]
    if swpAbsRequested and not isPersistent(kernel) \
       and self.states.archCaps["HasScalarInstPrefetch"]:
      # Force the base past the live-in kernarg preload region when preloading is enabled.
      prefetchPreloadGuard = []
      if kernel["PreloadKernArgs"]:
        while True:
          guardSgpr = self.sgprPool.checkOut(1, "SwPrefetchAbsPreloadGuard", preventOverflow=False)
          if guardSgpr >= self.states.archCaps["MaxSgprPreload"]:
            self.sgprPool.checkIn(guardSgpr)
            break
          prefetchPreloadGuard.append(guardSgpr)
      absBaseIdx = self.sgprPool.checkOutAligned(3, 2, tag="SwPrefetchAbsBase", preventOverflow=False)
      assert absBaseIdx % 2 == 0, "abs prefetch base SGPR pair must be even-aligned"
      assert (not kernel["PreloadKernArgs"]) or absBaseIdx >= self.states.archCaps["MaxSgprPreload"], \
        "abs prefetch base SGPR must not alias the kernarg preload region"
      self.states.swPrefetchAbsBaseSgpr = absBaseIdx
      # Defer the check-in to label_MultiGemmEnd (KernelWriterAssembly) so the triple stays
      # reserved across the prolog for the dynamic CFG-target prefetch ladder inserted there; it is
      # reclaimed by defineVariableSgprs right after MGE (net +0 SGPR; fleet-verified). (Stream-K
      # is already excluded above, so no SrdWS collision here.) Fall back to an immediate check-in
      # if the PreLoop block that emits labelMultiGemmEnd is disabled (avoids leaking the pair).
      if self.do.get("PreLoop", True):
        self.states.swPrefetchAbsBaseSgprPendingCheckIn = absBaseIdx
      else:
        self.sgprPool.checkIn(absBaseIdx)
      for guardSgpr in prefetchPreloadGuard:
        self.sgprPool.checkIn(guardSgpr)

    if self.sgprPool.size() > self.states.regCaps["MaxSgpr"]:
      print ("warning: Number of first half of defined SGPRS (%d) overflowed max SGPRS (%d)." \
               % (self.sgprPool.size(), self.states.regCaps["MaxSgpr"]))

    ########################################
    # Register Pools
    ########################################
    #print "TotalVgprs", self.states.totalVgprs
    self.vgprPool = RegisterPool(self.states.totalVgprs, RegisterType.Vgpr, defaultPreventOverflow=False,
                                 printRP=self.db["PrintRP"])
    self.savedVgprPool = None
    self.savedSgprPool = None
    self.savedFreeSgprVarPool = None

    ## accumulator Buffer for storeCinUnroll feature
    self.agprPool = RegisterPool(self.states.totalAgprs, RegisterType.Accvgpr, defaultPreventOverflow=False, printRP=False)

    ########################################
    # reads Per Iteration
    ########################################
    if kernel["EnableMatrixInstruction"]:
      factorSubIterA = kernel["numSubTiles"]
      if kernel["UnrollMajorLDSA"] or kernel["enableLDSTrA"]:
        self.states.numReadsPerUnrollA = ceil(tensorParametersA["bpe"] * kernel["MIInputPerThreadA"] / int(tensorParametersA["localReadInstruction"].blockWidth * 4))
      else:
        self.states.numReadsPerUnrollA = kernel["MIInputPerThreadA"]
        if kernel["ForceUnrollSubIter"] and self.states.numReadsPerUnrollA > 1:
          self.states.numReadsPerUnrollA //= kernel["numSubTiles"]
          factorSubIterA = 1
      numA = kernel["InnerUnroll"]*(kernel["MIWaveTile"][0] * self.states.numReadsPerUnrollA) // tensorParametersA["localReadInstruction"].numOffsets
      if self.states.lrvwTileA > 1:
        numA = numA // kernel["VectorWidthA"]
      if kernel["ForceUnrollSubIter"]:
        numA = numA // factorSubIterA
      if kernel["ProblemType"]["MXBlockA"]:
        if kernel["UnrollMajorLDSMXSA"]:
          self.states.numReadsPerUnrollMXSA = ceil(kernel["MIInputPerThreadMXSA"] / int(tensorParametersA["MX"]["localReadInstruction"].blockWidth * 4))
        else:
          self.states.numReadsPerUnrollMXSA = kernel["MIInputPerThreadMXSA"]
        numMXSA = kernel["InnerUnroll"] * kernel["MIWaveTile"][0] // tensorParametersMXSA["localReadInstruction"].numOffsets
        if self.states.lrvwTileMXSA > 1:
          if self.states.asmCaps["HasWMMA_V3"]:
            mxUnit = kernel["MatrixInstK"] // kernel["ProblemType"]["MXBlockA"]
            # Reads narrower than one MX unit give a ratio below 1, which the
            # inner floor-divide truncates to 0 and then divides by. Keep the
            # ratio fractional: such a read covers a fraction of a tile and
            # needs proportionally more reads, not an error.
            tilePerReadMXSA = tensorParametersA["MX"]["localReadInstruction"].blockWidth * 4 / mxUnit
            numMXSA = int(numMXSA / tilePerReadMXSA)
          else:
            numMXSA = numMXSA // kernel["VectorWidthA"]

      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        if kernel["UnrollMajorLDSMetadata"] or kernel["enableLDSTrMetadata"]:
          self.states.numReadsPerUnrollMetadata = ceil(tensorParametersM["bpe"] * kernel["MIInputPerThreadMetadata"] / int(tensorParametersM["localReadInstruction"].blockWidth * 4))
        else:
          self.states.numReadsPerUnrollMetadata = kernel["MIInputPerThreadMetadata"]
        tileM = kernel["MIWaveTile"][1] if kernel["ProblemType"]["Sparse"] == 2 else kernel["MIWaveTile"][0]
        numM = kernel["InnerUnroll"]*(tileM * self.states.numReadsPerUnrollMetadata) // tensorParametersM["localReadInstruction"].numOffsets
      if kernel["ForceUnrollSubIter"]:
        self.states.numReadsPerUnrollMetadata //= kernel["numSubTiles"]

      factorSubIterB = kernel["numSubTiles"]

      if kernel["UnrollMajorLDSB"] or kernel["enableLDSTrB"]:
        self.states.numReadsPerUnrollB = ceil(tensorParametersB["bpe"] * kernel["MIInputPerThreadB"] / int(tensorParametersB["localReadInstruction"].blockWidth * 4))
      else:
        self.states.numReadsPerUnrollB = kernel["MIInputPerThreadB"]
        if kernel["ForceUnrollSubIter"] and self.states.numReadsPerUnrollB > 1:
          self.states.numReadsPerUnrollB //= kernel["numSubTiles"]
          factorSubIterB = 1
      numB = kernel["InnerUnroll"]*(kernel["MIWaveTile"][1] * self.states.numReadsPerUnrollB) // tensorParametersB["localReadInstruction"].numOffsets
      if self.states.lrvwTileB > 1:
        numB = numB // kernel["VectorWidthB"]
      if kernel["ForceUnrollSubIter"]:
        numB = numB // factorSubIterB
      if kernel["ProblemType"]["MXBlockB"]:
        if kernel["UnrollMajorLDSMXSB"]:
          self.states.numReadsPerUnrollMXSB = ceil(kernel["MIInputPerThreadMXSB"] / int(tensorParametersB["MX"]["localReadInstruction"].blockWidth * 4))
        else:
          self.states.numReadsPerUnrollMXSB = kernel["MIInputPerThreadMXSB"]

        numMXSB = kernel["InnerUnroll"] * kernel["MIWaveTile"][1] // tensorParametersMXSB["localReadInstruction"].numOffsets
        if self.states.lrvwTileMXSB > 1:
          if self.states.asmCaps["HasWMMA_V3"]:
            mxUnit = kernel["MatrixInstK"] // kernel["ProblemType"]["MXBlockB"]
            # Reads narrower than one MX unit give a ratio below 1, which the
            # inner floor-divide truncates to 0 and then divides by. Keep the
            # ratio fractional: such a read covers a fraction of a tile and
            # needs proportionally more reads, not an error.
            tilePerReadMXSB = tensorParametersB["MX"]["localReadInstruction"].blockWidth * 4 / mxUnit
            numMXSB = int(numMXSB / tilePerReadMXSB)
          else:
            numMXSB = numMXSB // kernel["VectorWidthB"]

      # wider localread has 2 mode
      # 1. using larger IU to coalesced localread, only half of local reads in 1 iteration
      # 2. using larger PLR to read more iterations, same number local reads in 1 iteration
      if kernel["InnerUnroll"] >= self.states.numReadsIterCoalescedA:
        numA //= self.states.numReadsIterCoalescedA
      if kernel["ProblemType"]["MXBlockA"]:
        if kernel["InnerUnroll"] >= self.states.numReadsIterCoalescedMXSA:
          numMXSA //= self.states.numReadsIterCoalescedMXSA
      if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
        if kernel["InnerUnroll"] >= self.states.numReadsIterCoalescedMetadata:
          numM //= self.states.numReadsIterCoalescedMetadata
      if kernel["InnerUnroll"] >= self.states.numReadsIterCoalescedB:
        numB //= self.states.numReadsIterCoalescedB
      if kernel["ProblemType"]["MXBlockB"]:
        if kernel["InnerUnroll"] >= self.states.numReadsIterCoalescedMXSB:
          numMXSB //= self.states.numReadsIterCoalescedMXSB

      # TileSpan collapses each 2-block group into a single ds_load (partner block read via
      # matrix_{a,b}_scale from the upper half-wave; wave-count independent), halving the
      # emitted MX scale local-read count. numReadsPerIterMXS* must match this or the
      # s_wait_dscnt (dscnt) waitcount is over-counted, the wait no-ops, and the WMMA
      # consumes not-yet-loaded scale/data registers (-> -nan). Mirrors the numVgprValu
      # halving done in the valu-footprint setup above.
      def _mxsTileSpanActive(tc):
        # getMxsTileSpanInfo is the single gate (MXS + HasWMMA_V3 + InMemorySwizzle + geometry).
        tile01 = 1 if kernel["ProblemType"]["Index01%s" % tc] else 0
        return Component.LocalRead.find(self).getMxsTileSpanInfo(kernel, tc, tile01, self.states.asmCaps) is not None
      if kernel["ProblemType"]["MXBlockA"] and numMXSA > 0 and _mxsTileSpanActive("MXSA"):
        numMXSA //= 2
      if kernel["ProblemType"]["MXBlockB"] and numMXSB > 0 and _mxsTileSpanActive("MXSB"):
        numMXSB //= 2

    else: # mac instruction
      if kernel["UseDotInstruction"]:
        # dot2: InnerUnroll are used for wider local read
        numA = kernel["ThreadTile0"] // tensorParametersA["localReadInstruction"].numOffsets
        numB = kernel["ThreadTile1"] // tensorParametersB["localReadInstruction"].numOffsets
      else:
        numA = kernel["InnerUnroll"]*(kernel["ThreadTile0"] // kernel["VectorWidthA"]) // tensorParametersA["localReadInstruction"].numOffsets
        numB = kernel["InnerUnroll"]*(kernel["ThreadTile1"] // kernel["VectorWidthB"]) // tensorParametersB["localReadInstruction"].numOffsets

    if not kernel["DirectToVgprA"]:
      self.states.numReadsPerIterA = numA
      if kernel["ProblemType"]["MXBlockA"]:
        self.states.numReadsPerIterMXSA = numMXSA
    if not kernel["DirectToVgprB"]:
      self.states.numReadsPerIterB = numB
      if kernel["ProblemType"]["MXBlockB"]:
        self.states.numReadsPerIterMXSB = numMXSB

    self.states.localReadDoCntA = 0
    if kernel["ProblemType"]["MXBlockA"]:
      self.states.localReadDoCntMXSA = 0
    self.states.localReadDoCntB = 0
    if kernel["ProblemType"]["MXBlockB"]:
      self.states.localReadDoCntMXSB = 0
    if kernel["ProblemType"]["Sparse"] and not kernel["DirectToVgprSparseMetadata"]:
      self.states.numReadsPerIterMetadata = numM
      self.states.localReadDoCntMetadata  = 0

    if kernel["EnableMatrixInstruction"]:
      from rocisa.instruction import getMFMAIssueLatency, getSMFMAIssueLatency
      miInputType = getMiInputType(kernel)

      if kernel["ProblemType"]["Sparse"]:
        self.states.miLatency, miIssueLatency = getSMFMAIssueLatency(
            miInputType.toEnum(), kernel["MatrixInstM"], kernel["MatrixInstB"])
      else:
        self.states.miLatency, miIssueLatency = getMFMAIssueLatency(
            miInputType.toEnum(), kernel["MatrixInstM"], kernel["MatrixInstB"])
      # TODO: Avoid the logic which does not make sense.
      # For gfx950, we can't issue any VALU or DS instruction in next 4 cycles.
      # Changed the value based on this and also to mitigate some instruction scheduling issues.
      # Invalidate this adjustment if ExtraMiLatencyLeft is >= 0
      if not kernel["ProblemType"]["Sparse"] and self.states.archCaps["MFMAF16LatencyHalfM"] and miInputType.numBytes() == 2 and kernel["ExtraMiLatencyLeft"]== -1:
        self.states.miLatency = kernel["MatrixInstM"] // 2
        miIssueLatency = 2
      # gfx1251 WMMA instructions take 2x more cycles than gfx1250
      if kernel['ISA'] == IsaVersion(12,5,1):
        self.states.miLatency *= 2
        miIssueLatency *= 2

      # give 1 quad-cycle buffer to prevend bubble from sync
      miLatencyBuffer = 1
      self.states.miLatencyLeft = max(self.states.miLatency - miLatencyBuffer - miIssueLatency,0)
      # add extra miLatencyLeft from parameter
      if kernel["ExtraMiLatencyLeft"] > 0:
        self.states.miLatencyLeft += kernel["ExtraMiLatencyLeft"]

      # Special dependency cases
      if kernel["ProblemType"]["ComputeDataType"].isDouble():
        if kernel["MatrixInstruction"] == [4, 4, 4, 4]:
          if self.states.archCaps["MFMAF64x4MiDependency"]:
            self.states.miDependency = self.states.archCaps["MFMAF64x4MiDependency"]

      # Next VALU instruction with source same as the previous XDL S/WMMA instruction's Matrix D (RAW)
      # Next VALU instruction with same vdst as the previous XDL S/WMMA instruction's Matrix D (WAW)
      # Next VALU instruction with same vdst as the previous XDL S/WMMA instruction's Matrix A/B/Index (WAR)
      self.states.miVALUInstrDataHazard = 0
      if self.states.archCaps["HasMiVALUInstrDataHazard"]:
        if kernel["ProblemType"]["Sparse"]:
          if (kernel["ProblemType"]["DataType"].isHalf() or \
            kernel["ProblemType"]["DataType"].isBFloat16() or \
            kernel["ProblemType"]["DataType"].is8bitFloat()):
            self.states.miVALUInstrDataHazard = 2
          elif kernel["ProblemType"]["DataType"].isInt8():
            self.states.miVALUInstrDataHazard = 4
        else:
          if (kernel["ProblemType"]["DataType"].isHalf() or \
            kernel["ProblemType"]["DataType"].isBFloat16() or \
            (kernel["ProblemType"]["DataType"].is8bitFloat() and kernel["MatrixInstK"] <= 64) or \
            kernel["ProblemType"]["DataType"].is6bitFloat() or \
            kernel["ProblemType"]["DataType"].isFloat4()):
            self.states.miVALUInstrDataHazard = 4
          elif (kernel["ProblemType"]["DataType"].isInt8() or \
            (kernel["ProblemType"]["DataType"].is8bitFloat() and kernel["MatrixInstK"] > 64)):
            self.states.miVALUInstrDataHazard = 8
      elif self.states.version == (12,5,1):
        if kernel["ProblemType"]["Sparse"]:
          if (kernel["ProblemType"]["DataType"].isHalf() or \
            kernel["ProblemType"]["DataType"].isBFloat16() or \
            kernel["ProblemType"]["DataType"].is8bitFloat()):
            self.states.miVALUInstrDataHazard = 8
          elif kernel["ProblemType"]["DataType"].isInt8():
            self.states.miVALUInstrDataHazard = 16
        else:
          if (kernel["ProblemType"]["DataType"].isHalf() or \
            kernel["ProblemType"]["DataType"].isBFloat16() or \
            (kernel["ProblemType"]["DataType"].is8bitFloat() and kernel["MatrixInstK"] <= 64) or \
            kernel["ProblemType"]["DataType"].is6bitFloat() or \
            kernel["ProblemType"]["DataType"].isFloat4()):
            self.states.miVALUInstrDataHazard = 8
            # e5m3 scale type on gfx1251 needs extra delay: the WMMA WAR hazard on
            # ValuMXSA/B for e5m3 (matrix_a/b_scale_fmt:1) requires more cycles to
            # clear than f8/e8 scale (fmt:2) under 2x WMMA occupancy.
            dtSA = kernel["ProblemType"].get("DataTypeMXSA")
            dtSB = kernel["ProblemType"].get("DataTypeMXSB")
            if (dtSA is not None and dtSA.toName() == "E5M3") or \
               (dtSB is not None and dtSB.toName() == "E5M3"):
              self.states.miVALUInstrDataHazard = 16
          elif (kernel["ProblemType"]["DataType"].isInt8() or \
            (kernel["ProblemType"]["DataType"].is8bitFloat() and kernel["MatrixInstK"] > 64)):
            self.states.miVALUInstrDataHazard = 16

      # num (GRInc) instruction per mfma
      minInst = kernel["MinGRIncPerMfma"]
      self.states.numInstPerMfma = max(roundUp(self.states.miLatencyLeft/2), minInst)

    # shift vectors determined later

    canCheckValueC = (kernel["ProblemType"]["DataType"].isHalf() or kernel["ProblemType"]["DataType"].isBFloat16()) and \
                      kernel["ProblemType"]["HighPrecisionAccumulate"]
    canCheckValueC = canCheckValueC or kernel["ProblemType"]["DataType"].isSingle()
    canCheckValueC = canCheckValueC or (kernel["ProblemType"]["DataType"].isInt8() and kernel["ProblemType"]["HighPrecisionAccumulate"])
    assert not self.db["CheckValueC"] or canCheckValueC

    # Epilogue related
    self.states.useBias = DataDirection.NONE
    self.states.needBiasType = False
    self.states.useGateResidual = kernel["ProblemType"].get("UseGateResidual", False)
    if kernel["ProblemType"]["UseBias"]:
      if kernel["ProblemType"]["Gradient"]:
        if kernel["ProblemType"]["BiasSrc"] == "D":
          self.states.useBias = DataDirection.WRITE
        elif kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B":
          self.states.useBias = DataDirection.WRITE
      else:
        self.states.useBias = DataDirection.READ
      # Need bias type if the kernel supports multiple bias type.
    if self.states.useBias == DataDirection.READ or (self.states.useBias == DataDirection.WRITE and (kernel["ProblemType"]["BiasSrc"] == "A" or kernel["ProblemType"]["BiasSrc"] == "B")):
      self.states.needBiasType = True
    else:
      self.states.needBiasType = False

    #########################################################
    # Below calculates the number of sgprs needed in epilogue
    #########################################################
    self.states.numStoreSgprNames = []
    self.states.numStoreSgprNameSizes = []
    storeSgprLoad = 0
    enableFactorDim = False;
    if kernel["ProblemType"]["UseScaleAB"]:
      self.states.numSgprAddressScaleA = self.states.rpga if (not self.states.preloadScaleA) else 0
      self.states.numSgprAddressScaleB = self.states.rpga if (not self.states.preloadScaleB) else 0
      storeSgprLoad += self.states.numSgprAddressScaleA + self.states.numSgprAddressScaleB
      if self.states.numSgprAddressScaleA:
        self.states.numStoreSgprNames.append("AddressScaleA")
        self.states.numStoreSgprNameSizes.append(self.states.numSgprAddressScaleA)
      if self.states.numSgprAddressScaleB:
        self.states.numStoreSgprNames.append("AddressScaleB")
        self.states.numStoreSgprNameSizes.append(self.states.numSgprAddressScaleB)
    if kernel["ProblemType"]["UseScaleCD"]:
      self.states.numSgprAddressScaleC = self.states.rpga
      self.states.numSgprAddressScaleD = self.states.rpga
      storeSgprLoad += self.states.numSgprAddressScaleC + self.states.numSgprAddressScaleD
      if self.states.numSgprAddressScaleC:
        self.states.numStoreSgprNames.append("AddressScaleC")
        self.states.numStoreSgprNameSizes.append(self.states.numSgprAddressScaleC)
      if self.states.numSgprAddressScaleD:
        self.states.numStoreSgprNames.append("AddressScaleD")
        self.states.numStoreSgprNameSizes.append(self.states.numSgprAddressScaleD)
    if kernel["ProblemType"]["UseScaleAlphaVec"]:
        storeSgprLoad += self.states.rpga
        self.states.numStoreSgprNames.append("AddressScaleAlphaVec")
        self.states.numStoreSgprNameSizes.append(self.states.rpga)
        self.states.FactorDim = max(self.states.FactorDim, scaleAlphaVectorMode(kernel["ProblemType"]["UseScaleAlphaVec"]))
        if self.states.FactorDim == 3:
          enableFactorDim = True
    if self.states.useBias != DataDirection.NONE:
      # Does not support atomic yet
      self.states.BiasType   = 0
      self.states.BiasStride = 0
      self.states.numSgprAddressBias = self.states.rpga # 64-bit
      self.states.numStoreSgprNames.append("AddressBias")
      self.states.numStoreSgprNameSizes.append(self.states.numSgprAddressBias)
      if self.states.needBiasType:
        self.states.BiasType   = 1
        self.states.BiasStride = 1
        self.states.numStoreSgprNames.append("BiasType")
        self.states.numStoreSgprNameSizes.append(self.states.BiasType)
        self.states.numStoreSgprNames.append("BiasStride")
        self.states.numStoreSgprNameSizes.append(self.states.BiasStride)
        self.states.FactorDim = max(self.states.FactorDim, kernel["ProblemType"]["UseBias"])
        if self.states.FactorDim == 3:
            enableFactorDim = True
      storeSgprLoad += self.states.numSgprAddressBias + self.states.BiasType + self.states.BiasStride

    if self.states.useGateResidual:
      self.states.numSgprAddressGate = self.states.rpga # 64-bit
      self.states.numStoreSgprNames.append("AddressGate")
      self.states.numStoreSgprNameSizes.append(self.states.numSgprAddressGate)
      self.states.GateType   = 1
      self.states.GateStride = self.states.gate.numSgprStrides
      self.states.numStoreSgprNames.append("GateType")
      self.states.numStoreSgprNameSizes.append(self.states.GateType)
      self.states.numStoreSgprNames.append("GateStride")
      self.states.numStoreSgprNameSizes.append(self.states.GateStride)
      storeSgprLoad += self.states.numSgprAddressGate + self.states.GateType + self.states.GateStride

    if enableFactorDim:
      self.states.numStoreSgprNames.append("FactorDim")
      self.states.numStoreSgprNameSizes.append(1)
      storeSgprLoad += 1

    if kernel["ProblemType"]["UseE"]:
      storeSgprLoad += self.states.rpga + self.states.e.numSgprStrides
      self.states.numStoreSgprNames.append("AddressE")
      self.states.numStoreSgprNameSizes.append(self.states.rpga)
      self.states.numStoreSgprNames.append("StridesE")
      self.states.numStoreSgprNameSizes.append(self.states.e.numSgprStrides)
    runActivation = True if ((kernel["ProblemType"]["ActivationType"] != 'none') \
        and kernel["ActivationFused"]) else False
    if runActivation:
      for name in kernel["ProblemType"]["ActivationType"].getAdditionalArgStringList():
        self.states.numStoreSgprNames.append(name)
        self.states.numStoreSgprNameSizes.append(self.states.numActivationArgSize)
      if kernel["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
        self.states.numActivationTypeArgSize = 1
        self.states.numStoreSgprNames.append("ActivationType")
        self.states.numStoreSgprNameSizes.append(1)
      storeSgprLoad += self.states.numActivationTypeArgSize + self.states.numactivationArgTotalSize

    # The distance to the peer D (64-bit) follows the activation arguments, as in the kernel
    # signature.
    if kernel["ProblemType"]["OutputPeerD"]:
      storeSgprLoad += self.states.rpga
      self.states.numStoreSgprNames.append("DeltaPeerD")
      self.states.numStoreSgprNameSizes.append(self.states.rpga)

    self.states.numStoreSgprToLoad = storeSgprLoad
    if self.db["InitLds"] : print ("\n***WARNING: InitLds enabled, may impact performance\n")
    if self.db["InitSgpr"] : print ("\n***WARNING: InitSgpr enabled, may impact performance\n")
    if self.db["InitVgpr"] : print ("\n***WARNING: InitVgpr enabled, may impact performance\n")
    if self.db["ConservativeWaitCnt"] : print ("\n***WARNING: ConservativeWaitCnt enabled, may impact performance\n")
    if self.do["KeepDirectToLdsAlloc"] : print ("\n***WARNING: KeepDirectToLdsAlloc enabled, may impact performance\n")
    if self.db["CheckValue1A"] : print ("\n***WARNING: CheckValue1A enabled, may impact performance\n")
    if self.db["CheckValue1B"] : print ("\n***WARNING: CheckValue1B enabled, may impact performance\n")
    if self.db["CheckValueC"] : print ("\n***WARNING: CheckValueC enabled, may impact performance\n")
    if self.db["ForceExpectedValue"] : print ("\n***WARNING: ForceExpectedValue enabled, may impact functionality\n")
    if self.db["ForceVSerial"] : print ("\n***WARNING: ForceVSerial enabled, will impact functionality\n")
    if self.db["ForceInputValueA"] : print ("\n***WARNING: ForceInputValueA enabled, may impact functionality\n")
    if self.db["ForceInputValueB"] : print ("\n***WARNING: ForceInputValueB enabled, may impact functionality\n")
    if self.db["CheckStoreC"] >=0  : print ("\n***WARNING: CheckStoreC enabled, may impact performance\n")
    if self.db["ForceEdgeStores"] : print ("\n***WARNING: ForceEdgeStores enabled, may impact performance\n")
    if self.db["AssertNoEdge"] : print ("\n***WARNING: AssertNoEdge enabled, may impact functionality and performance\n")
    if self.db["PrintRP"] : print ("\n***WARNING: PrintRP enabled, may generate verbose output\n")

  ##############################################################################
  # Function Signature
  ##############################################################################
  @abc.abstractmethod
  def functionSignature(self):
    return ""

  ##############################################################################
  # Local Read Addresses
  ##############################################################################
  @abc.abstractmethod
  def localReadAddresses(self, kernel, tPA, tPB, tPM):
    return ""

  ##############################################################################
  # Local Write Addresses
  ##############################################################################
  @abc.abstractmethod
  def localWriteAddresses(self, kernel, tPA, tPB, tPM):
    return ""

  ##############################################################################
  # Allocate Resources
  ##############################################################################
  @abc.abstractmethod
  def defineAndResources(self, kernel, tPA, tPB, tPM):
    return ""

  ##############################################################################
  # Allocate GR Address Resources
  ##############################################################################
  @abc.abstractmethod
  def removeGRSrdVariableSgprsFromPool(self, kernel):
    return ""

  ##############################################################################
  # Allocate GR Address Resources
  ##############################################################################
  @abc.abstractmethod
  def removeGROffsetsVariableSgprsFromPool(self, kernel):
    return ""

  def updateOccupancyFromMaxVgpr(self, kernel, mkb, max_vgpr: int) -> None:
    """Override in KernelWriterAssembly to update CUOccupancy after rocIsaPass
    using the pre-computed maxVgpr from rocIsaPassResult."""
    pass

  def stinkyTofuRegisterAllocationMode(self, kernel) -> int:
    """Effective register allocation mode from the kernel parameter: 0 off, 1 shadow,
    2 apply, 3 force apply -- the mode a config string starts with -- and 0 whenever
    the StinkyTofu path will not run. The module is built on the same conditions
    checked here, so mode 3 guarantees the resolver is reached, which is what makes
    deferring safe.

    Only mode 3 defers, because only it needs to: shadow could not lower a count,
    and plain apply admits no kernel the pool estimate rejected, since a verdict
    it reaches was never set aside to begin with.

    Every mode is still re-judged on the counts the emitted code declares, mode 0
    included -- emitAssembly() rewrites those counts whether or not allocation
    ran, and raises as well as lowers them. So any mode can newly *reject* a
    kernel the pool estimate admitted, which is the kernel no longer fitting
    rather than a policy this mode chose.
    """
    if kernel.get("_StinkyTofuOptLevel") is None:
      return 0
    if not rocisa.isSupportedByStinkyTofu(self.states.version):
      return 0
    # TODO: ask whether the backend's capabilities include the allocation passes
    return parseStinkyTofuRegisterAllocation(kernel.get("StinkyTofuRegisterAllocation", 0))[1]

  def deferRegisterOverflowForAllocation(self, kernel) -> None:
    """Override in KernelWriterAssembly to defer a budget verdict to allocation."""
    pass

  def applyOverflowVerdict(self, kernel, mkb, afterAllocation: bool = False) -> None:
    """Override in KernelWriterAssembly to report and act on an overflow."""
    pass

  def resolveDeferredRegisterOverflow(self, kernel, mkb, declaredVgprs: int, \
                                      declaredSgprs: int) -> int:
    """Override in KernelWriterAssembly to re-judge the budget after allocation."""
    return 0

  ##############################################################################
  # Check Resources
  ##############################################################################
  @abc.abstractmethod
  def checkResources(self, kernel, mkb) -> None:
    pass

  @abc.abstractmethod
  def printRejectionReason(self, kernel, mkb=None, afterAllocation: bool = False) -> None:
    """Print why overflowedResources rejects the kernel (PrintSolutionRejectionReason only)."""
    pass

  def _rejectStaticVgprOverflow(self, kernel) -> None:
    """Stop before generating a kernel whose static VGPR allocation already exceeds MaxVgpr.

    _initKernel creates the VGPR pool with the static allocation and the pool only grows, so
    checkResources is certain to reject the kernel (overflowedResources 1, "too many vgprs")
    after the whole kernel has been generated. Raise the same error now instead, unless
    ForceGenerateKernel asks for the source anyway.

    Not under force-apply register allocation (mode 3): there the pool estimate is only a
    proposal, which deferRegisterOverflowForAllocation reopens and allocation may still fit.
    """
    if self.debugConfig.forceGenerateKernel:
      return
    if self.vgprPool.size() <= self.states.regCaps["MaxVgpr"]:
      return
    if self.stinkyTofuRegisterAllocationMode(kernel) >= 3:
      return
    self.setOverflowedResources(kernel, 1)

  def setOverflowedResources(self, kernel, code: int) -> None:
    """Reject the kernel with overflowedResources `code` and stop generating it."""
    self.states.overflowedResources = code
    self.stopOnOverflowedResources(kernel)

  def _overflowAwaitsAllocation(self, kernel) -> bool:
    """Whether the recorded overflow is a register budget proposal that register allocation
    still has to settle (see KernelWriterAssembly.deferRegisterOverflowForAllocation)."""
    return False

  def handleSubtileRegisterOverflow(self, totalVgprs: int, totalSgprs: int) -> None:
    """Override in KernelWriterAssembly to exit or raise on a subtile register overflow."""
    pass

  def stopOnOverflowedResources(self, kernel, mkb=None, afterAllocation: bool = False) -> None:
    """Stop generating a kernel once overflowedResources is set.

    _getKernelSource rejects every kernel that ends with a code set, so the rest of the kernel
    would usually be generated only to be discarded. Raise the same error now instead, unless
    ForceGenerateKernel asks for the source anyway, or the code is a register budget verdict
    that allocation may still clear.

    This also fixes a latent bug. The ReuseAcrossPersistent fill copy (rapRestoreEmitterState)
    and the earlier AdaptiveGemmNTAB bodies (_restoreNtabState) restore emitter state after
    they are emitted, and the restore used to clear a code set during that emission. That code
    ships: the fill copy runs for the first tile, and every NTAB body is emitted and one of
    them runs, picked by the GSU bits. So the restore erased a real rejection, and the kernel
    was accepted. Now the kernel is rejected when the code is set, so some RAP and NTAB kernels
    that used to be accepted are dropped, which can change tuning results.

    mkb and afterAllocation are printRejectionReason's.
    """
    if not self.states.overflowedResources:
      return
    # A subtile kernel that overflows its registers must exit (library builds) or
    # raise (tuning), never be dropped silently.
    # The pools only grow, so an overflow they already show would have reached the same exit
    # in judgeRegisterBudget had generation run to the end.
    self.handleSubtileRegisterOverflow(self.vgprPool.size(), self.sgprPool.size())
    # Under force-apply allocation a register budget verdict is raised, like the others, when
    # code generation ends (a verdict allocation already ruled on included).
    if self._overflowAwaitsAllocation(kernel):
      return
    if self.debugConfig.forceGenerateKernel:
      return
    self.printRejectionReason(kernel, mkb, afterAllocation)
    raise RuntimeError("Generating kernel source resulted in error {}".format(self.states.overflowedResources))

  ##############################################################################
  # Global Read Addresses: Work-Group
  ##############################################################################
  @abc.abstractmethod
  def graWorkGroup(self, kernel):
    return ""

  def tpBpe(self, kernel, key, cM):
    if cM in ("Metadata", "MXSA", "MXSB"):
      return 1
    else:
      return kernel["ProblemType"][key].numBytes()

  ##############################################################################
  # Get Input Tensor Bpe
  ##############################################################################
  def tpBpe(self, kernel, key, cM):
    if cM in ("Metadata", "MXSA", "MXSB"):
      return 1
    else:
      return kernel["ProblemType"][key].numBytes()

  ##############################################################################
  # Get Params For Tensor A/B
  ##############################################################################
  def getTensorParameters(self, tP, kernel, itP, cM):
    tP["mirror"] = bool(kernel["ProblemType"]["MirrorDims%s" % (cM)])

    if ("A" in cM) or (kernel["ProblemType"]["Sparse"] == 1 and cM == "Metadata"): # A
      tP["tensorIdx"] = 0                                   # tensor index A=0, B=1
      tP["tileChar"] = self.states.tileChar0 if (kernel["ProblemType"]["Tensor0"]==0) \
        else self.states.tileChar1                       # tile char I0 or J1
    elif ("B" in cM) or (kernel["ProblemType"]["Sparse"] ==2 and cM == "Metadata"): # B
      tP["tensorIdx"] = 1
      tP["tileChar"] = self.states.tileChar0 if (kernel["ProblemType"]["Tensor0"]==1) \
        else self.states.tileChar1

    tP["isA"] = (cM == "A")                                      # is this tensor A
    tP["isB"] = (cM == "B")                                      # is this tensor B
    tP["isMXSA"] = (cM == "MXSA")                                # is this tensor MXSA
    tP["isMXSB"] = (cM == "MXSB")                                # is this tensor MXSB
    tP["isM"] = (cM == "Metadata")                               # is this tensor Metadata

    bpe = self.tpBpe(kernel, f"MacDataType{cM}", cM)
    bpetc = self.tpBpe(kernel, f"DataType{cM}", cM)
    bpeA = self.tpBpe(kernel, "DataTypeA", cM)

    tP["bpe"] = bpe
    tP["bpeA"]  = (bpeA if kernel["ConvertAfterDS"] else bpe)
    tP["bpeGR"] = bpetc
    tP["bpeDS"] = (bpetc if kernel["ConvertAfterDS"] else bpe)
    tP["tensorChar"] = cM                                        # tensor character A/B
    tP["tileIdx"] = kernel["ProblemType"]["Index01%s"%cM]        # is the tile dimension of A the 0th or 1th index, i.e. Aki, tileIdx=0
    tP["tile01Idx"] = 1 if tP["tileIdx"] else 0
    tP["lsc"] = "LSC%s"%cM                                       # load size coalesced A/B, number of elements that get loaded along coalesced dimension with each load
    tP["lsp"] = "LSP%s"%cM                                       # load size perpendicular A/B, number of elements that get loaded along non-coalesced dimension with each load
    tP["lvc"] = "LVC%s"%cM                                       # "load size" in terms of number of short-vectors and not elements
    tP["lvp"] = "LVP%s"%cM                                       # "load size" in terms of number of short-vectors and not elements
    tP["rtv"] = itP[cM].readTileDimVector                        # bool in the tile dimension, reads will read vectors
    tP["wg"] = "WorkGroup%u" % (tP["tile01Idx"])                 # these are storing the actual strong to lookup the number from kernel dictionary
    tP["sg"] = "SubGroup%u" % (tP["tile01Idx"])
    tP["tt"] = "ThreadTile%u" % (tP["tile01Idx"])
    tP["mt"] = "MacroTile%u" % (tP["tile01Idx"])
    tP["tlu"] = kernel["ProblemType"]["TLU%s"%cM]                # thread stride is less than unroll stride, i.e., not transposing matrix
    tP["ia"] = kernel["ProblemType"]["IndexAssignments%s"%cM]    # array of index assignments
    tP["nrt"] = itP[cM].numReadsTile                             # number of reads along tile dimension
    tP["nru"] = itP[cM].numReadsUnroll                           # number of reads along unroll dimension
    tP["nrc"] = kernel["NumLoadsCoalesced%s"%cM]                 # number of reads along coalesced dimension
    tP["nrcv"] = itP[cM].numReadsCoalVecComp                     # number of vector components along coalesced dimension
    tP["ntpl"] = kernel["NumTotalPackedLoads%s"%cM]
    tP["nrp"] = kernel["NumLoadsPerpendicular%s"%cM]             # number of reads along perpendicular dimension
    tP["nrpv"] = itP[cM].numReadsPerpVecComp                     # number of vector components along perpendicular dimension
    tP["nwcv"] = itP[cM].numWritesCoalVecComp                    # number of vector component writes along coalesced dimension
    tP["nwpv"] = itP[cM].numWritesPerpVecComp                    # number of vector component writes along perpendicular dimension
    tP["glvw"] = kernel["GlobalReadVectorWidth%s"%cM]
    tP["wtc"] = itP[cM].writeTileDimComponents                   # write vector components along tile dimension
    tP["idx"] = kernel["ProblemType"]["Index%d"%tP["tensorIdx"]] # index 0 is tile dimension belonging to A. Note 'idx' may not be in tP['ia'].
    tP["NonTemporal"] = kernel["NonTemporal%s"%cM]               # non-temporal read type
    tP["TemporalHint"] = kernel.get("TemporalHint%s"%cM, 0)      # temporal-hint read type
    tP["shiftGR"] = 0 if (tP["bpeGR"] >= tP["bpeDS"]) else int(tP["glvw"] // 2 * (tP["bpeDS"] / self.states.bpr))  # Shift global read register for cvt spaces
    tP["bpeRatio"] = tP["bpeDS"] // tP["bpeGR"] if tP["bpeGR"] < tP["bpeDS"] else 1                                # g2lIdx multiplier

    tP["is_sparse"] = (kernel["ProblemType"]["Sparse"] == 2 and tP["isB"]) or (kernel["ProblemType"]["Sparse"] == 1 and tP["isA"])
    # KernelWriterAssembly
    tP["localReadSwapByteOffset"]  = 0
    tP["localWriteSwapByteOffset"] = 0
    tP["gpr"] = {}
    tP["metadataWriteSwapByteOffset"] = 0
    swizzleFlag = (kernel["ProblemType"]["SwizzleTensorB"] and tP["isB"]) or (kernel["ProblemType"]["SwizzleTensorA"] and tP["isA"])
    # gfx1250 TDM swizzle: the operand is pre-swizzled in global memory into WMMA-optimal order,
    # DMA'd to LDS by TDM (tensor_load_to_lds), then read compactly by ds_load_b128 with no padding.
    # This does NOT use the DTV swizzle SRD-load / swizzled-LDS-write machinery, so it is tracked
    # separately and kept out of tP["isSwizzled"] to leave the gfx942 DTV path byte-for-byte intact.
    tdmForTc = bool((kernel["TDMInst"] & 0x02 and tP["isB"]) or (kernel["TDMInst"] & 0x01 and tP["isA"]))
    tP["isSwizzledTDM"] = bool(swizzleFlag and tdmForTc and self.states.asmCaps["HasWMMA_V3"])
    tP["isSwizzled"] = bool(swizzleFlag and not tP["isSwizzledTDM"])

    if tP["isSwizzled"]:
      swz = swizzleGeometry(kernel, cM)
      tP["swizzlePackK"]        = swz["packK"]
      tP["swizzleK"]            = swz["swizzleK"]
      tP["swizzleLayoutK"]      = swz["layoutK"]
      tP["swizzleLaneSize"]     = swz["laneSize"]
      tP["swizzleLanesUsed"]    = swz["lanesUsed"]
      tP["swizzleLoadsPerLane"] = swz["loadsPerLane"]
    elif tP["isSwizzledTDM"]:
      # Compact swizzle block along K, matching the host pre-swizzle (see SwizzledTdmGeometry, the single
      # source of the swizzled-TDM constants and offsets; its innerK asserts a whole 16-byte ds_load_b128).
      tP["swizzlePackK"] = 1
      tP["swzGeom"] = SwizzledTdmGeometry.fromKernel(kernel, cM)
      tP["swizzleK"] = tP["swzGeom"].swzK
      tP["swizzlePadK"] = tP["swzGeom"].padK

  ##############################################################################
  # Global Read Addresses: Tile Assignment A/B
  ##############################################################################
  @abc.abstractmethod
  def graTileAssignment(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Unroll Assignment A/B
  ##############################################################################
  @abc.abstractmethod
  def graUnrollAssignment(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Other Free Assignments
  ##############################################################################
  @abc.abstractmethod
  def graOtherFreeAssignments(self):
    return ""

  ##############################################################################
  # Global Read Addresses: Other Summation Assignments
  ##############################################################################
  @abc.abstractmethod
  def graOtherSummationAssignments(self, kernel):
    return ""

  ##############################################################################
  # Global Read Addresses: Tile Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def graTileOffsets(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Unroll Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def graUnrollOffsets(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Shift A/B
  ##############################################################################
  @abc.abstractmethod
  def graShift(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Final Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def graFinalOffsets(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Addresses A/B
  ##############################################################################
  @abc.abstractmethod
  def graAddresses(self, kernel, tP):
    return ""

  ##############################################################################
  # Global Read Addresses: Increments A/B
  # This function declares the increments
  ##############################################################################
  @abc.abstractmethod
  def graIncrements(self, kernel, loopIdx, tP):
    return ""

  ##############################################################################
  # Local Write Addresses: Unroll Assignment A/B
  ##############################################################################
  @abc.abstractmethod
  def lwaUnrollAssignment(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Write Addresses: First Offset A/B
  ##############################################################################
  @abc.abstractmethod
  def lwaFirstOffset(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Read Addresses: Tile Assignment
  ##############################################################################
  @abc.abstractmethod
  def lraTileAssignment(self, kernel, tPA, tPB):
    return ""

  ##############################################################################
  # Local Read Addresses: Final Offset A/B
  ##############################################################################
  @abc.abstractmethod
  def lraFinalOffset(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Read Addresses offset conversion for DTL + NLC > 1
  ##############################################################################
  @abc.abstractmethod
  def lraOffsetConversionForDTLandNLC(self, kernel, tP, offset_val, generateAsm=False, \
                                      finalVgpr=None, tmp1=None, tmp2=None):
    return ""

  ##############################################################################
  # Local Read Addresses: Declare Addresses A/B
  ##############################################################################
  @abc.abstractmethod
  def lraDeclareAddresses(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Read Addresses: Declare Addresses A/B
  ##############################################################################
  @abc.abstractmethod
  def lraAddressesInitFor3LDSBlk(self, kernel, tP, initSreg, initVreg):
    return ""

  ##############################################################################
  # Recalculate local read addresses A/B
  ##############################################################################
  @abc.abstractmethod
  def recalcLocalReadAddressesAB(self, kernel, tPA, tPB):
    return ""

  ##############################################################################
  # Recalculate local write addresses A/B
  ##############################################################################
  @abc.abstractmethod
  def recalcLocalWriteAddresses(self, kernel, tP):
    return ""

  ##############################################################################
  # Define stagger parms that will be used in calculateStagger
  ##############################################################################
  @abc.abstractmethod
  def declareStaggerParms(self, kernel):
    return ""


  ##############################################################################
  # Calculate and apply stagger offsets and edge
  ##############################################################################
  @abc.abstractmethod
  def calculateStagger(self, kernel, loopIdx):
    return ""

  ##############################################################################
  # Remove stagger offset (before tail loop)
  ##############################################################################
  @abc.abstractmethod
  def removeStaggerAB(self, kernel, tPA, tPB):
    return ""

  ##############################################################################
  # Calculate Loop Num Iter
  ##############################################################################
  @abc.abstractmethod
  def calculateLoopNumIter(self, kernel, tPA, tPB, loopIdx, tailloopInNll=False, NLLindex=0):
    return ""


  ##############################################################################
  # openShadowInit:
  # Top of shadow init code
  ##############################################################################
  @abc.abstractmethod
  def openShadowInit(self):
    return ""

  ##############################################################################
  # closeShadowInit:
  # Top of shadow init code
  ##############################################################################
  @abc.abstractmethod
  def closeShadowInit(self, kernel):
    return ""

  ##############################################################################
  # Initialize C
  ##############################################################################
  @abc.abstractmethod
  def initC(self, kernel):
    return ""

  ##############################################################################
  # Initialize Summ unroll
  ##############################################################################
  @abc.abstractmethod
  def initSumUnroll(self, kernel):
    return ""

  ##############################################################################
  # Open Loop
  # loopIdx<0 : tail loop
  ##############################################################################
  @abc.abstractmethod
  def openLoop(self, kernel, tPA, tPB, loopIdx, noLabelGen, beginLabelOnly, nta=0, ntb=0):
    return ""

  ##############################################################################
  # Close Loop
  ##############################################################################
  @abc.abstractmethod
  def closeLoop(self, kernel, tPA, tPB, loopIdx, \
                finalLoop, emitEndLabelOnly=False, oddLabel=False, \
                skipCondJumpCounter=-1, NLLlast=False, \
                nta=0, ntb=0, loopCopy=-1):
    return ""

  ##############################################################################
  # A2A-GEMM Segments
  ##############################################################################
  @abc.abstractmethod
  def a2aSetupSegments(self, kernel, tPA, tPB):
    return ""

  @abc.abstractmethod
  def a2aNextSegment(self, kernel, tPA, tPB, stepBack, targetLabel, skipLabel=None):
    return ""

  @abc.abstractmethod
  def a2aLoopLabel(self, kernel, name, nta=0, ntb=0):
    return ""

  @abc.abstractmethod
  def a2aLoopSkipLabel(self, kernel, nta=0, ntb=0):
    return ""

  @abc.abstractmethod
  def a2aSecondCopyLabel(self, kernel, nta=0, ntb=0):
    return ""

  @abc.abstractmethod
  def a2aGL2EarlyStop(self, kernel, tPB):
    return 0

  ##############################################################################
  # A2A-GEMM Exit Tally
  ##############################################################################
  @abc.abstractmethod
  def a2aExitTally(self, kernel):
    return ""

  ##############################################################################
  # End Summation
  ##############################################################################
  @abc.abstractmethod
  def endSummation(self, kernel, tPA, tPB, noSkipLoad = True, label = None, isOptNLL = False):
    return ""

  ##############################################################################
  # At Least 1 Unroll
  ##############################################################################
  @abc.abstractmethod
  def openSumAtLeastUnroll(self, kernel, prefetch, isOptNLL, isNGLL=False, NLLindex=0, NLLnum=1, NLLindexLast=False):
    return ""

  @abc.abstractmethod
  def closeSumAtLeastUnroll(self, kernel, tPA, tPB, prefetch, isOptNLL, isNGLL, isNotLast=False, remainPgr=0):
    return ""

  ##############################################################################
  # Global Read: Increment A/B
  ##############################################################################
  @abc.abstractmethod
  def globalReadIncrementAB(self, kernel, tPA, tPB, loopIdx, prefetchIndex):
    return ""

  ##############################################################################
  # Global Read: Do It A/B
  # mode: 0=prefetch, 1=unroll loop, 2=guardK
  ##############################################################################
  @abc.abstractmethod
  def globalReadDo(self, kernel, mode, tP):
    return ""

  ##############################################################################
  # directToLds m0 update: Do It A/B
  # mode: 0=prefetch, 1=unroll loop, 2=guardK
  ##############################################################################
  @abc.abstractmethod
  def directToLdsM0Update(self, kernel, mode, tP, skipWait):
    return ""

  ##############################################################################
  # Local Write: Swap Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def localWriteSwapOffsets(self, kernel, internalPointerSwap, tP, prefetch=False, skipMetaSwap=False):
    return ""

  ##############################################################################
  # Local Write: Reset Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def localWriteResetOffsets(self, kernel, internalPointerSwap, tP):
    return ""

  def localWriteResetOffsetsAB(self, kernel, tPA, tPB):
    module = Module("localWriteResetOffsetsAB")
    #TODO: TDM
    module.addComment1("local write reset offsets a")
    if not kernel["enableTDMA"]:
      module.add(self.localWriteResetOffsets(kernel,  kernel["ExpandPointerSwap"], tPA))
      if kernel["ExpandPointerSwap"]:
        # reset local write offset in asm code as well
        module.add(self.localWriteResetOffsets(kernel, False, tPA))

    module.addComment1("local write reset offsets b")
    if not kernel["enableTDMB"]:
      module.add(self.localWriteResetOffsets(kernel,  kernel["ExpandPointerSwap"], tPB))
      if kernel["ExpandPointerSwap"]:
        # reset local write offset in asm code as well
        module.add(self.localWriteResetOffsets(kernel, False, tPB))

    if kernel["ProblemType"]["MXBlockA"]:
      if not kernel["enableTDMA"]:
        module.addComment1("local write reset offsets mxsa")
        module.add(self.localWriteResetOffsets(kernel,  kernel["ExpandPointerSwap"], tPA["MX"]))
        if kernel["ExpandPointerSwap"]:
          # reset local write offset in asm code as well
          module.add(self.localWriteResetOffsets(kernel, False, tPA["MX"]))

    if kernel["ProblemType"]["MXBlockB"]:
      if not kernel["enableTDMA"]:
        module.addComment1("local write reset offsets mxsb")
        module.add(self.localWriteResetOffsets(kernel,  kernel["ExpandPointerSwap"], tPB["MX"]))
        if kernel["ExpandPointerSwap"]:
          # reset local write offset in asm code as well
          module.add(self.localWriteResetOffsets(kernel, False, tPB["MX"]))
    return module

  ##############################################################################
  # Local Write in Prefetch Pass (PreLoop): Do It A/B
  ##############################################################################
  @abc.abstractmethod
  def preLoopLocalWriteDo(self, kernel, tPA, tPB):
    return ""

  ##############################################################################
  # Local Write: Do It A/B
  ##############################################################################
  @abc.abstractmethod
  def localWriteDo(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Read: Swap Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def localReadSwapOffsets(self, kernel, internalPointerSwap, tP):
    return ""

  ##############################################################################
  # Local Read: Reset Offsets A/B
  ##############################################################################
  @abc.abstractmethod
  def localReadResetOffsets(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Read: Init Pointers A/B
  ##############################################################################
  @abc.abstractmethod
  def localReadInitPointers(self, kernel, tPA, tP):
    return ""

  ##############################################################################
  # Local Read: Increment A/B
  ##############################################################################
  @abc.abstractmethod
  def localReadInc(self, kernel, tP):
    return ""

  ##############################################################################
  # Local Read: Do It A/B
  ##############################################################################
  @abc.abstractmethod
  def localReadDo(self, kernel, bufferIdx, innerUnrollIndex, epsi, tP):
    return ""

  ##############################################################################
  # Shift Vector Components d0/1
  ##############################################################################
  @abc.abstractmethod
  def shiftVectorComponents(self, kernel, tP):
    return ""

  ##############################################################################
  # globalWriteWorkGroupInit:
  # Perform work-group granularity init
  ##############################################################################
  @abc.abstractmethod
  def globalWriteWorkGroupInit(self, kernel):
    return ""

  ##############################################################################
  # LocalSplitU: Global Write Indices
  ##############################################################################
  @abc.abstractmethod
  def localSplitUGlobalWriteIndices(self, kernel):
    return ""

  ##############################################################################
  # LocalSplitU: Global Write
  ##############################################################################
  @abc.abstractmethod
  def localSplitUGlobalWrite(self, kernel, tPA, tPB):
    return ""

  ##############################################################################
  # Not LocalSplitU: Global Write Indices
  ##############################################################################
  @abc.abstractmethod
  def notLocalSplitUGlobalWriteIndices(self, kernel):
    return ""

  ##############################################################################
  # Not LocalSplitU: Global Write
  ##############################################################################
  @abc.abstractmethod
  def notLocalSplitUGlobalWrite(self, kernel, tPA, tPB):
    return ""

  ##############################################################################
  # PrefetchGlobalRead2
  ##############################################################################
  @abc.abstractmethod
  def openPrefetchGlobalRead2orMore(self, kernel, tPA, tPB, idxPgr):
    return ""

  @abc.abstractmethod
  def closePrefetchGlobalRead2orMore(self, kernel, tensorParametersA, tensorParametersB, idxPgr):
    return ""

  ##############################################################################
  # Function End
  ##############################################################################
  @abc.abstractmethod
  def functionEnd(self, kernel, addLabel=True):
    return ""

  ##############################################################################
  # waitcnt code for DirectToVgpr
  ##############################################################################
  @abc.abstractmethod
  def getWaitcntCodeForDirectToVgpr(self, kernel, tensorParametersA, tensorParametersB, localWriteEndIter, u, isNLL=False, beforeBarrier=False, NLLlast=False, oddLast=False):
    return ""

  ##############################################################################
  # waitcnt code for PrefetchGlobalRead
  ##############################################################################
  @abc.abstractmethod
  def getWaitcntCodeForPGR(self, kernel, tensorParametersA, tensorParametersB, comment):
    return ""

  ##############################################################################
  # isSwapGlobalReadOrderForDtvOrDtl
  ##############################################################################
  @abc.abstractmethod
  def isSwapGlobalReadOrderForDtvOrDtl(self, kernel, prefetch1=False):
    return ""

  ##############################################################################
  # WaveSplitK Reduction
  ##############################################################################
  @abc.abstractmethod
  def waveSplitKReduction(self, kernel):
    return ""

  ##############################################################################
  # SIMD Specialized Dispatch
  ##############################################################################
  @abc.abstractmethod
  def simdSpecDispatch(self, kernel, numCodePath, nta=0, ntb=0):
    return ""

  ##############################################################################
  # longBranchScc0 - 32 bit offset
  ##############################################################################
  @abc.abstractmethod
  def longBranchScc0(self, label: Label, posNeg: int=0, comment=""):
    return ""

  ##############################################################################
  # longBranchScc1 - 32 bit offset
  ##############################################################################
  @abc.abstractmethod
  def longBranchScc1(self, label: Label, posNeg: int=0, comment=""):
    return ""

  ##############################################################################
  # longBranchVccnz - 32 bit offset
  ##############################################################################
  @abc.abstractmethod
  def longBranchVccnz(self, label: Label, posNeg: int=0, comment=""):
    return ""

  ##############################################################################
  # WaitCnt
  ##############################################################################
  def _wait(self, kernel, tPA, tPB, skipGlobalRead, skipLocalWrite, skipLocalRead, comment, skipGlobalReadInst=-1):
    if not self.do["Wait"]: return Module("noWait")
    if kernel["enableTDMA"] and kernel["enableTDMB"] and skipGlobalRead > -1:
      return tdmWait(self.states, kernel, tPA, tPB, skipGlobalRead, comment)
    return wait(self.states, kernel, tPA, tPB, skipGlobalRead, \
      skipLocalWrite, skipLocalRead, self.db["ConservativeWaitCnt"], comment, skipGlobalReadInst)

  def _waitLocalReadsBeforeDirectToLdsBarrier(self, kernel, tPA, tPB):
    """Wait for this iteration's local reads before the main-loop barrier.

    Direct-to-LDS global reads issued after that barrier can refill the LDS
    buffer those reads use, and s_barrier does not wait for outstanding LDS
    reads. A separate wait: _wait drops the vmcnt part when asked for both.
    """
    if not (kernel["DirectToLdsA"] or kernel["DirectToLdsB"]):
      return Module("noLocalReadWait")
    return self._wait(kernel, tPA, tPB, -1, -1, 0, "wait for local reads before direct-to-LDS refill")

  ##############################################################################
  # SyncThreads
  ##############################################################################
  def _syncThreads(self, kernel, comment="", skipForceWaitcnt0=False, memoryToken=None):
    if self.do["Sync"]:
      return syncThreads(kernel, self.states.archCaps, self.states.asmCaps, comment, skipForceWaitcnt0=skipForceWaitcnt0, memoryToken=memoryToken)
    return Module("SyncThreads (Empty)")

  def _pgrEscapeBarrier(self, kernel, comment):
    """An escape barrier the token planner must keep and the loop model must not strip.

    The module name is the mark. ``SBarrier`` does not take extra fields, and the
    planner does not read the comment.
    """
    module = self._syncThreads(kernel, comment, skipForceWaitcnt0=True)
    module.name = "pgrEscapeBarrier"
    return module

  def tailFoldGsu(self, kernel):
    return False

  def _releaseMiscAndLocalReadAddrVgprs(self):
    """After the last local read: add the misc VGPRs and the LocalReadAddrA/B VGPRs to the pool."""
    module = Module("releaseMiscAndLocalReadAddrVgprs")
    self.vgprPool.add(self.states.startVgprMisc , \
      self.states.startVgpr - self.states.startVgprMisc, "misc vgpr") # Add as available
    module.addComment1("Tail: add MISC Vgpr [%u...%u) to pool" % \
                      (self.states.startVgprMisc, self.states.startVgpr))
    for tc, s in (("A", self.states.a), ("B", self.states.b)):
      if s.startVgprLocalReadAddr > self.states.startVgpr:
        # Not in the MISC. Release here.
        self.vgprPool.add(s.startVgprLocalReadAddr, s.numVgprLocalReadAddr, "LocalReadAddr%s vgpr" % tc) # Add as available
        module.addComment1("Tail: add LocalReadAddr%s Vgpr [%u...%u) to pool" % \
                          (tc, s.startVgprLocalReadAddr, s.startVgprLocalReadAddr + s.numVgprLocalReadAddr))
    return module

  def tailFoldingGL2Clamp(self, kernel):
    """TailFolding (not RAP): the last k-tile is partial, so the GL2 prefetch stops one k-tile
    earlier; a prefetch of it would reach up to DepthU - 1 elements past K."""
    return kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]

  def girContractActive(self) -> bool:
    """Whether StinkyTofu, not the token planner, orders the accesses tagged for the frame contract."""
    # Several loop bodies per trip advance the ring more than once; not modeled yet.
    return self.states.useGirFrame and self.states.unrollLoopCopies == 1

  def _tailLoopBarrierTokens(self, kernel):
    # Explicit tail barriers must list every token; the auto-barrier pass doesn't cover them.
    tokens = [self.states.memTokenLdsBuffer0]
    if self.states.dcpTokenGate:
      for stages in self.states.memTokenLdsDcp.values():
        tokens.extend(stages)
    if _tdm_split.any_split(kernel):
      for row in self.states.memTokenLdsSplit:
        tokens.extend(row)
    return sorted(set(tokens))

  ##############################################################################
  # PostMainLoopBarrierCheckAndReset
  # Rebuild SBarrier placement by memory-token read/write phase transitions.
  ##############################################################################
  def _usesMainLoopTokenBarrierPlanner(self, kernel):
    # the loop model hands fence placement to GIR, so postMainLoopBarrierCheckAndReset strips
    # and never re-inserts: the token planner this names does not run.
    if kernel.get("UseLoopModel", False):
      return False
    scheduleIterAlg = kernel.get("_ScheduleIterAlg", self.states.scheduleIterAlg)
    stOptLevel = kernel.get("_StinkyTofuOptLevel", 0)
    numWaves = kernel["NumThreads"] // kernel["WavefrontSize"]
    return scheduleIterAlg == 0 \
      and (stOptLevel == 3 or dcpThickGateFromTokenPasses(kernel)) \
      and kernel["enableTDMA"] and kernel["enableTDMB"] \
      and numWaves > 1

  def _papWriteToken(self, kernel):
    """Token of the LDS bank a PAP group writes.

    The group refills the bank the trip before it read: the NGLL with PGR2,
    the last main-loop iteration with PGR1, the last RAP k-tile, or the
    HalfPLR loop copy. The reads after it use the other bank. With
    numItersPLR == 0 the read token still names that bank at the issue, since
    the next trip swaps it at the start of its body. With numItersPLR >= 1 the
    read-ahead has already swapped it to the bank read next, so the group
    writes the other one. ldsTensorTokenIdx is no guide: no load advances it
    in the NLLs.
    The token barrier planner drops the barrier ahead of the issue and rebuilds
    barriers from the tags alone, so a tag naming the other bank hides the other
    waves' reads of this one from it.
    The HalfPLR body, shared by every loop copy, has no single static bank; each
    entry follows its copy's own TDM issue and the barrier ahead of it, after
    which the copy reads only the other bank.
    A spatial cluster keeps ldsTensorTokenIdx: persistentClusterPrefetchHandoff
    already drains the reads, barriers and syncs the cluster ahead of the
    group, and a bank tag would make the planner and the cluster barrier pass
    add a second barrier and cluster sync of their own.
    The decoupled-wave token mode tags from ldsTensorTokenIdxA/B, which this
    does not touch; PAP rejects it.
    """
    assert not self.states.dcpTokenGate, "PAP write tag: decoupled-wave tokens are not supported"
    if persistentSpatialCluster(kernel):
      return self.states.ldsTensorTokenIdx
    if self.states.numItersPLR == 0:
      return self.states.ldsReadTokenIdx
    return self._nextLdsToken(self.states.ldsReadTokenIdx)

  def _needsSingleLoopPGRSync(self, kernel):
    # PGL1+ and a pre-loop local-read transition drain tensorcnt and barrier
    # before openLoop emits the one-tile escape. Only the unfenced PGL0 path
    # with no prefetched local reads needs synchronization on the escape itself.
    return self._usesMainLoopTokenBarrierPlanner(kernel) \
      and kernel["PrefetchGL2"] == 0 \
      and self.states.numItersPLR == 0

  def _needsLoopSkipPGRSync(self, kernel):
    # PGR2 with a loop counter of 2 skips the unroll loop and enters the first
    # NGLL from the prologue, with the second prefetched tile still in flight.
    # With fewer than two prefetched local-read iterations the NGLL starts with
    # a planner barrier whose tensorcnt drain covers that edge; draining it
    # separately lets the wait pass drop that drain, which the loop exit and the
    # NLL behind the OptNLL dispatch still need. So sync only for PLR >= 2.
    return kernel["PrefetchGlobalRead"] == 2 \
      and not kernel["SuppressNoLoadLoop"] \
      and self._usesMainLoopTokenBarrierPlanner(kernel) \
      and self.states.numItersPLR >= 2

  def postMainLoopBarrierCheckAndReset(self, kernel, rootModule):
    """
    Rebuild SBarrier placement from dynamic memory-token usage:
      - Token count is discovered from instruction token API at runtime
      - tensor_load / ds_write => write access
      - ds_read => read access
      - Writing -> Read transition: insert barrier, state=Reading
      - Reading -> Write transition: insert barrier, state=Writing
    """
    if kernel.get("UseLoopModel", False):
      # GIR OWNS LDS FENCE PLACEMENT — strip at every ScheduleIterAlg, never re-insert.
      removedCount = 0
      modulesToScan = [rootModule]
      while modulesToScan:
        currentModule = modulesToScan.pop()
        keptItems = []
        for item in currentModule.items():
          if isinstance(item, Module):
            # GIR's program is the LOOP NEST, so the epilogue is not its to fence: nothing
            # re-inserts what is stripped under `GlobalWriteElements`, and the OptNLL copy of
            # it is already in this tree. Its LDS is the vector scratch, not the A/B tiles.
            if item.name not in ("pgrEscapeBarrier", "GlobalWriteElements"):
              modulesToScan.append(item)
            keptItems.append(item)
          elif sched_is_barrier(item) \
               and "-3" not in str(sched_rocisa_view(item)).split("//", 1)[0]:
            # Escape barriers sit in a pgrEscapeBarrier module, which this walk
            # does not enter. The emit sites do not produce them when the loop
            # model owns the fences. Routed through the scheduler seam (not raw
            # isinstance) so a logical-IR barrier leaf is stripped the same as
            # the rocisa SBarrier it replaces (logical-IR migration); on a
            # pure-rocisa tree sched_rocisa_view returns the item itself, so
            # this is byte-identical to the previous isinstance/str check.
            removedCount += 1
            continue
          else:
            keptItems.append(item)
        currentModule.setItems(keptItems)
      print2(f"[postMainLoopBarrierCheckAndReset] the loop model: stripped {removedCount} "
             f"barrier(s); placement is GIR's")
      return

    numWaves = kernel["NumThreads"] // kernel["WavefrontSize"]
    stOptLevel = kernel.get("_StinkyTofuOptLevel", 0)
    scheduleIterAlg = kernel.get("_ScheduleIterAlg", self.states.scheduleIterAlg)
    # Token-based DCP: rebuild barriers at every opt level (not only StinkyTofu level 3).
    if scheduleIterAlg != 0 or (stOptLevel != 3 and not dcpThickGateFromTokenPasses(kernel)):
      print2(f"[postMainLoopBarrierCheckAndReset] skip: _StinkyTofuOptLevel={stOptLevel}, _ScheduleIterAlg={scheduleIterAlg} (expect 3 and 0, or a decoupled token gate)")
      return
    if not kernel["enableTDMA"] or not kernel["enableTDMB"]:
      print2(f"[postMainLoopBarrierCheckAndReset] skip: enableTDMA={kernel['enableTDMA']}, enableTDMB={kernel['enableTDMB']} (both must be True)")
      return
    if numWaves == 1:
      print2(f"[postMainLoopBarrierCheckAndReset] skip: numWaves={numWaves} (must be > 1)")
      return

    # Scalar PGR1 TDM requires a second authored barrier and tensor-counter
    # drain. Decoupled PGR still needs its text- or token-based planner.
    if kernel["PrefetchGlobalRead"] == 1 \
       and decoupledThickGateRelaxation(kernel) is None:
      print2("[postMainLoopBarrierCheckAndReset] skip: PGR1 TDM requires writer-authored synchronization")
      return

    removedCount = 0
    insertedCount = 0

    # Pass-1: remove existing barriers first.
    modulesToScan = [rootModule]
    while modulesToScan:
      currentModule = modulesToScan.pop()
      # An explicit cluster handshake owns its local rendezvous too: all waves
      # must finish reading before the elected wave releases a peer's LDS bank.
      # LDS-token transitions cannot reconstruct that peer-wide publication.
      clusterHandoff = any(isinstance(item, SBarrier) and "-3" in str(item).split("//", 1)[0]
                           for item in currentModule.items())
      keptItems = []
      for item in currentModule.items():
        if isinstance(item, Module):
          if item.name != "pgrEscapeBarrier" or self.girContractActive():
            modulesToScan.append(item)
          keptItems.append(item)
        elif sched_is_barrier(item) and not clusterHandoff \
             and "-3" not in str(sched_rocisa_view(item)).split("//", 1)[0] \
             and not any(kept in sched_rocisa_view(item).comment for kept in _PLANNER_KEPT_BARRIERS):
          # Pass-2 rebuilds only workgroup-scope barriers from token-state
          # transitions, so only those are cleared here. Cluster-scope split
          # barriers (s_barrier_signal/wait -3), e.g. the StreamKMulticast
          # prologue arrive, are placed deliberately by other components and
          # carry no LDS token, so preserve them rather than dropping a half of
          # a cluster handshake. An escape barrier sits in a pgrEscapeBarrier
          # module, which this walk enters only under the GIR frame contract: StinkyTofu
          # fences the skip edges too, and its fence placement cannot credit a barrier it
          # did not place. The planner's kept barriers
          # (`_PLANNER_KEPT_BARRIERS`) are matched on the comment attribute: str()
          # drops comments under --disable-asm-comments.
          removedCount += 1
          continue
        else:
          keptItems.append(item)
      currentModule.setItems(keptItems)

    # Pass-2: insert barriers by token state transitions.
    tokenState = {}
    branchTokenStateSnapshot = {}

    def _isOptNllEndLabelName(labelName):
      return isinstance(labelName, str) and "OptNLL_End" in labelName

    def _classifyTokenAccess(inst: Instruction):
      # tensor_load / ds_write => write, ds_read / tensor_store_from_lds => read.
      # Routed through the scheduler seam (not raw isinstance) so this pass,
      # which runs on the mixed rocisa/logical tree before toStinkyTofuModule,
      # classifies a logical-IR ds_load/ds_store/tensor_load leaf the same way
      # it classifies the rocisa instruction it replaces (logical-IR migration
      # Phase 3 §10.2 B). Byte-identical for a pure-rocisa tree.
      # tensor_store_from_lds stays a raw isinstance: it is an upstream-only
      # read op with no seam helper and is never flipped to a logical leaf.
      if sched_is_ds_store(inst):
        return "write"
      if sched_is_tensor_load_to_lds(inst):
        return "write"
      if sched_is_ds_load(inst) or isinstance(inst, TensorStoreFromLds):
        return "read"
      return None

    def _getTokenList(inst: Instruction):
      # This pass only relies on the existing mem-token API.
      if self.girContractActive() and girNamesStorage(inst):
        # StinkyTofu places the barriers for accesses the frame contract names.
        return []
      if hasattr(inst, "getMemToken"):
        memTokenObj = inst.getMemToken()
        if memTokenObj is not None and hasattr(memTokenObj, "tokens"):
          return list(memTokenObj.tokens)
      return []

    def _accessPhase(access):
      return "writing" if access == "write" else "reading"

    def _conflicts(access, state):
      return (access == "read" and state == "writing") or \
             (access == "write" and state == "reading")

    def _isUnrollLoopBeginLabel(labelName):
      # The repeating unroll loop is delimited by a "LoopBegin<char>" label and
      # a backward branch that targets it. Tail-loop begin labels ("TailLoopBegin")
      # are excluded - they are handled by their own pass and are not the main
      # unroll loop we model the back-edge for.
      return isinstance(labelName, str) and "LoopBegin" in labelName and "TailLoopBegin" not in labelName

    def _isLabelDef(leaf):
      return hasattr(leaf, "getLabelName") and not isinstance(leaf, Instruction)

    # Detect the real loop span(s) from the back-edge, not from module names.
    # A module named "loopBody" also contains the odd/even-iter exit code and
    # the loop-end label that execute AFTER the back-branch, so its last token
    # access is not the loop tail. Instead, flatten leaves in program order,
    # find each backward branch to a "LoopBegin" label, and treat
    # [begin .. back-branch] as the loop body; each leaf carries its
    # (owner, index) so inserts land back in the right module.
    flatLeaves = []
    seenModules = set()
    aliasedModules = set()

    def _flattenLeaves(mod: Module):
      if id(mod) in seenModules:
        aliasedModules.add(id(mod))
      seenModules.add(id(mod))
      for pos, item in enumerate(mod.items()):
        if isinstance(item, Module):
          _flattenLeaves(item)
        else:
          flatLeaves.append((item, mod, pos))

    _flattenLeaves(rootModule)

    labelDefIndex = {}
    for idx, (leaf, _leafMod, _leafPos) in enumerate(flatLeaves):
      if _isLabelDef(leaf):
        labelDefIndex.setdefault(leaf.getLabelName(), idx)

    # beginLabelName -> (beginIdx, backBranchIdx) using the widest back-edge span.
    loopSpanByLabel = {}
    for idx, (leaf, _leafMod, _leafPos) in enumerate(flatLeaves):
      target = getattr(leaf, "labelName", None)
      if target is None or not _isUnrollLoopBeginLabel(target):
        continue
      beginIdx = labelDefIndex.get(target, None)
      if beginIdx is None or beginIdx >= idx:
        continue  # forward branch, not a back-edge
      prev = loopSpanByLabel.get(target)
      if prev is None or idx > prev[1]:
        loopSpanByLabel[target] = (beginIdx, idx)

    # Every point a barrier must not be moved across, because crossing one
    # changes how many times it executes.
    loopBoundaryIndices = sorted(
      {beginIdx for beginIdx, _branchIdx in loopSpanByLabel.values()} |
      {branchIdx for _beginIdx, branchIdx in loopSpanByLabel.values()})

    # Track only wave-divergent SCC guards (parity / named wave), not trip-count
    # branches that the whole workgroup takes together.
    sccCompareClassPrefixes = ("SBitcmp", "SCmp")
    sccClobberClassPrefixes = (
      "SAdd", "SSub", "SAnd", "SOr", "SXor", "SNand", "SNor", "SXnor",
      "SNot", "SLShift", "SAShift", "SBfe", "SAbs", "SBcnt", "SFf",
      "SFlbit", "SQuadmask", "SWqm", "SBitset", "SPack", "SMin", "SMax",
    )

    # List unconditional branches explicitly; unknown branch types are treated
    # as conditional (safe to hoist once, unsafe to ignore).
    unconditionalBranchClassNames = (
      "SBranch", "SLongBranch", "SLongBranchPositive", "SLongBranchNegative",
    )

    # A flipped region may feed this SCC/sgpr dataflow analysis LogicalLeaf items;
    # read each item's rocisa view so type-name / .dst / .srcs introspection matches
    # the rocisa instruction it replaced, instead of being silently blind to the leaf
    # (sched_rocisa_view). Byte-identical for a pure-rocisa tree.
    def _isConditionalBranch(leaf):
      leaf = sched_rocisa_view(leaf)
      return isinstance(leaf, BranchInstruction) and \
             type(leaf).__name__ not in unconditionalBranchClassNames

    def _writtenSgprNumbers(leaf):
      leaf = sched_rocisa_view(leaf)
      dst = getattr(leaf, "dst", None)
      if not isinstance(dst, RegisterContainer) or dst.regType != "s" or \
         dst.regName is not None or dst.regIdx < 0:
        return ()
      return range(dst.regIdx, dst.regIdx + max(dst.regNum, 1))

    def _readsAnySgprNumber(leaf, numbers):
      leaf = sched_rocisa_view(leaf)
      for src in (getattr(leaf, "srcs", None) or []):
        if isinstance(src, RegisterContainer) and src.regType == "s" and \
           src.regName is None and src.regIdx >= 0 and \
           any(n in numbers
               for n in range(src.regIdx, src.regIdx + max(src.regNum, 1))):
          return True
      return False

    sgprNumberPattern = re.compile(r"\bs\[?(\d+)")
    waveIdSgprs = set()
    guardEndByIndex = {}
    sccIsWaveDivergent = False
    for idx, (leaf, _leafMod, _leafPos) in enumerate(flatLeaves):
      if not sched_is_instruction(leaf):
        continue
      # rocisa view of the (possibly leaf) item for all raw type/text introspection.
      leafView = sched_rocisa_view(leaf)
      if _isConditionalBranch(leaf):
        endIdx = labelDefIndex.get(getattr(leafView, "labelName", None))
        # A backward branch is a loop back-edge, and a target this tree does not
        # define is not a region that closes at a known point either.
        if sccIsWaveDivergent and endIdx is not None and endIdx > idx:
          guardEndByIndex[idx] = endIdx
        continue
      className = type(leafView).__name__
      if className.startswith(sccCompareClassPrefixes):
        text = str(leafView)
        # ArgType bits 8+ are the released WaveIdx; domain tests mask into a temp, naming it in a comment only.
        sccIsWaveDivergent = "WaveIdx" in text or "sgprArgType" in text or \
            any(int(n) in waveIdSgprs for n in sgprNumberPattern.findall(text))
      elif className.startswith(sccClobberClassPrefixes):
        sccIsWaveDivergent = False

      # Track numbered sgpr temporaries that hold a recomputed WaveIdx between
      # v_readfirstlane_b32(vgprSerial) and the parity compare that consumes them.
      written = _writtenSgprNumbers(leaf)
      if written:
        if isinstance(leafView, VReadfirstlaneB32) and "vgprSerial" in str(leafView):
          waveIdSgprs.update(written)
        elif not _readsAnySgprNumber(leaf, waveIdSgprs):
          waveIdSgprs.difference_update(written)

    def _detectLoopHeadInfo():
      # Returns beginLabelName -> {token: [firstAccess, tailState]} where:
      #   firstAccess: access ("read"/"write") of the token's FIRST occurrence in
      #                the body (what the back-edge feeds into).
      #   tailState:   phase ("reading"/"writing") of the token's LAST occurrence
      #                in the body (the phase the back-edge carries out).
      headInfo = {}
      for beginName, (beginIdx, branchIdx) in loopSpanByLabel.items():
        info = {}
        for k in range(beginIdx, branchIdx + 1):
          leaf = flatLeaves[k][0]
          if not sched_is_instruction(leaf):
            continue
          access = _classifyTokenAccess(leaf)
          tokens = _getTokenList(leaf)
          if access is None or not tokens:
            continue
          phase = _accessPhase(access)
          for token in tokens:
            if token not in info:
              info[token] = [access, phase]  # [firstAccess, tailState]
            else:
              info[token][1] = phase          # update tail to the last access
        headInfo[beginName] = info
      return headInfo

    # Back-edge modeling is only needed when the loop head's incoming token phase
    # differs from what a plain linear walk computes. With PrefetchGlobalRead >= 2
    # the pipelined prologue pre-stages the next iteration's LDS data, so the
    # steady-state phase is already established and a single linear pass is
    # correct - leaving loopHeadInfo empty makes the flat walk below degrade to
    # exactly that linear pass. Rotating tokens are the exception at any PGR: the
    # back edge renames them, so the linear walk reads each token's phase off the
    # wrong buffer and misses every loop-carried hazard.
    ldsTokenBackEdgeMap = self._ldsTokenBackEdgeMap()
    loopEntryOverride = {}
    loopPendingTokens = set()
    loopHeadInfo = _detectLoopHeadInfo() \
      if kernel["PrefetchGlobalRead"] < 2 or ldsTokenBackEdgeMap else {}
    # Under RAP the persistent loop branches back to the peeled second copy, so
    # that copy is entered with the loop's entry state, not with whatever the
    # first copy left behind. A linear walk would carry the wrong phase across and
    # invent barriers the first copy does not have.
    rapLoopEntryTokenState = {}
    rapIterNLabel = Label.getFormatting("RAP_IterN")
    rapLoopEntryLabel = Label.getFormatting("PersistentLoopStart")

    plannedBarriers = []
    # Open wave-divergent regions, outermost first.
    openGuards = []
    # A barrier only some waves reach is not a workgroup barrier.
    unsafeBarriers = []
    # Branch-aware token state. The linear walk below would otherwise carry the
    # state left by one arm of an if/else-style forward branch into the next arm
    # (e.g. the FactorDim/BiasType arms of the epilogue vector load), although the
    # arms are mutually exclusive and each one needs its own barrier. Remember the
    # state at every forward branch and restore it when the walk reaches the branch
    # target with an unreachable fall-through (previous instruction was an
    # unconditional branch / end of program).
    forwardBranchStates = {}
    fallthroughDead = False
    unconditionalEndClassNames = unconditionalBranchClassNames + ("SEndpgm",)

    def _mergeBranchStates(dst, src):
        # Tokens whose state differs between two incoming edges are dropped, so
        # the walk keeps its current (linear) value for them.
        for token in list(dst.keys()):
          if src.get(token, "standby") != dst[token]:
            del dst[token]

    def _crossesLoopBoundary(fromIdx, toIdx):
      return any(fromIdx < b <= toIdx for b in loopBoundaryIndices)

    for idx, (item, owner, pos) in enumerate(flatLeaves):
      if openGuards:
        openGuards = [guard for guard in openGuards if guard[0] > idx]

      if _isLabelDef(item):
        labelName = item.getLabelName()
        if _isOptNllEndLabelName(labelName) and labelName in branchTokenStateSnapshot:
          # recover token state from the snapshot
          tokenState.clear()
          tokenState.update(deepcopy(branchTokenStateSnapshot[labelName]))
        if fallthroughDead and labelName in forwardBranchStates and \
           labelName not in loopHeadInfo and not _isOptNllEndLabelName(labelName):
          # Entered only through forward branches: continue from their state.
          tokenState.update(forwardBranchStates[labelName])
        fallthroughDead = False
        if labelName == rapLoopEntryLabel:
          rapLoopEntryTokenState.clear()
          rapLoopEntryTokenState.update(deepcopy(tokenState))
        elif labelName == rapIterNLabel:
          tokenState.clear()
          tokenState.update(deepcopy(rapLoopEntryTokenState))
        if labelName in loopHeadInfo:
          # Entering the unroll loop. The loop-head barrier is driven purely by
          # the back-edge (loop-tail) state, so a steady-state iteration only
          # gets a barrier when the carried phase truly conflicts with the
          # first access. The first iteration's pre-loop conflict, if any and
          # not already covered by a back-edge barrier, is satisfied ONCE by a
          # barrier hoisted into the prologue (emitted right before the loop
          # label) instead of one that re-fires every iteration.
          prologueBarrierTokens = []
          tailStates = {token: info[1] for token, info in loopHeadInfo[labelName].items()}
          for token, (firstAccess, _) in loopHeadInfo[labelName].items():
            # Next iteration this token names the buffer that
            # ldsTokenBackEdgeMap[token] names now, so the phase the back edge
            # carries in is that token's tail phase. Without rotation the map is
            # empty and a token simply carries its own tail phase. A buffer the
            # body never touches stays standby.
            carriedToken = ldsTokenBackEdgeMap.get(token, token)
            carriedState = tailStates.get(carriedToken, "standby")
            preState = tokenState.get(token, "standby")
            loopEntryOverride[token] = carriedState
            loopPendingTokens.add(token)
            if _conflicts(firstAccess, preState) and not _conflicts(firstAccess, carriedState):
              prologueBarrierTokens.append(token)
          if prologueBarrierTokens:
            # Prologue barrier must stay at the loop label; do not hoist across guards.
            if openGuards:
              unsafeBarriers.append(
                  (sorted(set(prologueBarrierTokens)),
                   "the loop prologue barrier for %s has to stay on the loop label, "
                   "which is inside a wave-divergent region" % labelName))
            plannedBarriers.append((owner, pos, sorted(set(prologueBarrierTokens)),
                                    "auto token transition barrier (loop prologue)"))
        continue

      if not sched_is_instruction(item):
        continue

      # rocisa view for raw type/label introspection on a possibly-leaf item.
      itemView = sched_rocisa_view(item)
      branchLabelName = getattr(itemView, "labelName", None)
      if isinstance(itemView, BranchInstruction) and branchLabelName is not None and \
         labelDefIndex.get(branchLabelName, -1) > idx:
        if branchLabelName not in forwardBranchStates:
          forwardBranchStates[branchLabelName] = dict(tokenState)
        else:
          _mergeBranchStates(forwardBranchStates[branchLabelName], tokenState)
      fallthroughDead = type(itemView).__name__ in unconditionalEndClassNames
      if _isOptNllEndLabelName(branchLabelName) and branchLabelName not in branchTokenStateSnapshot:
        # Save token state at the first branch to OptNLL_End.
        branchTokenStateSnapshot[branchLabelName] = deepcopy(tokenState)
      if branchLabelName in loopHeadInfo:
        # Reached the loop back-branch: drop any stale loop-entry overrides.
        loopEntryOverride.clear()
        loopPendingTokens.clear()
      if idx in guardEndByIndex:
        openGuards.append([guardEndByIndex[idx], idx, owner, pos, set()])

      access = _classifyTokenAccess(item)
      tokens = _getTokenList(item)
      if access is None and tokens:
        print2(f"[postMainLoopBarrierCheckAndReset] WARNING: instruction {type(sched_rocisa_view(item)).__name__} has tokens {tokens} but no classified access — barrier may be missing")
      if access is None or not tokens:
        continue

      barrierTokens = []
      for token in tokens:
        if token in loopPendingTokens:
          # First access of this token inside the loop body: evaluate it
          # against the back-edge (loop-tail) state.
          state = loopEntryOverride.get(token, tokenState.get(token, "standby"))
          loopPendingTokens.discard(token)
        else:
          state = tokenState.get(token, "standby")
        if _conflicts(access, state):
          barrierTokens.append(token)

      if barrierTokens:
        uniqueTokens = sorted(set(barrierTokens))
        if not openGuards:
          plannedBarriers.append((owner, pos, uniqueTokens, "auto token transition barrier"))
        else:
          outer = openGuards[0]
          blockers = sorted(outer[4].intersection(uniqueTokens))
          if blockers:
            reason = ("%s is also accessed inside that region" % blockers)
          elif _crossesLoopBoundary(outer[1], idx):
            reason = "the region begins outside this access's loop"
          else:
            reason = None
          if reason is None:
            plannedBarriers.append((outer[2], outer[3], uniqueTokens,
                                    "auto token transition barrier (ahead of a wave-divergent branch)"))
          else:
            unsafeBarriers.append(
                (uniqueTokens,
                 "the barrier for tokens %s cannot leave the wave-divergent region it "
                 "falls in, because %s" % (uniqueTokens, reason)))

      nextState = _accessPhase(access)
      for token in tokens:
        tokenState[token] = nextState
      for guard in openGuards:
        guard[4].update(tokens)

    if unsafeBarriers:
      if self.debugConfig.printSolutionRejectionReason:
        for tokens, why in unsafeBarriers:
          printWarning("%s: no workgroup-wide LDS-barrier position for tokens %s: %s"
                       % (self.states.kernelName, tokens, why))
      self.setOverflowedResources(kernel, 10)
      return

    # Two transitions relocated to the same point want one barrier, not two
    # adjacent ones. plannedBarriers is in program order, so they are adjacent.
    mergedBarriers = []
    for owner, pos, tokens, prefix in plannedBarriers:
      if mergedBarriers and mergedBarriers[-1][0] is owner and mergedBarriers[-1][1] == pos:
        mergedBarriers[-1][2] = sorted(set(mergedBarriers[-1][2]) | set(tokens))
        continue
      mergedBarriers.append([owner, pos, tokens, prefix])

    # Insert from highest index downward; reverse equal-index entries to preserve order.
    barriersByOwner = {}
    for order, (owner, pos, tokens, prefix) in enumerate(mergedBarriers):
      barriersByOwner.setdefault(id(owner), (owner, []))[1].append((pos, order, tokens, prefix))
    # Reject barriers targeting an aliased module: one index names multiple positions.
    ambiguousOwners = sorted({owner.name for ownerId, (owner, _entries)
                              in barriersByOwner.items() if ownerId in aliasedModules})
    if ambiguousOwners:
      if self.debugConfig.printSolutionRejectionReason:
        printWarning("%s: no workgroup-wide LDS-barrier position; modules %s occur multiple times"
                     % (self.states.kernelName, ambiguousOwners))
      self.setOverflowedResources(kernel, 10)
      return

    # logical-IR migration (Phase 3, [D] post-mainloop barrier): the SBarrier
    # this pass inserts is the last rocisa barrier left in the datapath. Flip
    # each inserted barrier to a LogicalLeaf (the SBarrier oracle is already
    # proven by P3-7's syncThreads-barrier flip). This pass runs on the mixed
    # rocisa/logical tree *before* toStinkyTofuModule, so the eager leaf lowers
    # through the same createLogicalFromRocisa path the lazy converter would use
    # -> byte-identical. The memToken is set *before* maybe_logical_leaf so the
    # eager lowering captures it (same requirement as the ds_load flip). flip
    # only fires inside a logical_region on gfx1250+trial; subtile keeps pure
    # rocisa (own emitter/scheduler, never opens a region), so guard the region
    # on not-subtile exactly like the other epilogue flips.
    barrierRegion = (logical_region("postMainLoopBarrier")
                     if not kernel.get("UseSubtileImpl", False) else contextlib.nullcontext())
    with barrierRegion:
      for owner, entries in barriersByOwner.values():
        items = list(owner.items())
        for pos, _order, tokens, prefix in sorted(entries, key=lambda e: (e[0], e[1]), reverse=True):
          syncComments = ", ".join([f"sync LDS{token}" for token in tokens])
          barrier = SBarrier(comment=f"{prefix}, {syncComments}")
          barrier.setMemToken(MemTokenData(tokens))
          barrier = maybe_logical_leaf(barrier)
          items.insert(pos, barrier)
          insertedCount += 1
        owner.setItems(items)

    print2(f"[postMainLoopBarrierCheckAndReset] removed {removedCount} barriers, inserted {insertedCount} barriers")
    return

  ##############################################################################
  #
  #   Internal helper functions for entry functions
  #
  ##############################################################################


  def _registerKernelArgs(self, kernel):
    """Register all kernel arguments for the CustomKernel definition.

    Populates self.kernelArgDefs in kernarg-buffer-layout order
    (matching Signature.py).  Must be called after _initKernel so that
    self.states is fully set up."""

    def _reg(argType, semantic, index=0):
      entry = {"type": argType, "semantic": semantic}
      if index:
        entry["index"] = index
      self.kernelArgDefs.append(entry)

    # -- Header ----------------------------------------------------------------
    _reg("uint32", "GemmInfo")
    _reg("uint32", "InternalArgs")
    if kernel["InternalSupportParams"]["KernArgsVersion"] >= 1:
      _reg("uint32", "InternalArgs1")
      _reg("uint32", "NumWorkGroups")

    # -- Sizes -----------------------------------------------------------------
    for i in range(self.states.numSgprSizesFree):
      _reg("uint32", "SizeFree%d" % i)
    for i in range(self.states.numSgprSizesSum):
      _reg("uint32", "SizeSum" if i == 0 else "SizeSum%d" % i)

    # -- Debug buffer ----------------------------------------------------------
    if self.debugConfig.debugKernel:
      _reg("address", "DebugBuffer")

    # -- Tensor addresses ------------------------------------------------------
    _reg("address", "AddressD")
    _reg("address", "AddressC")
    _reg("address", "AddressA")
    if kernel["ProblemType"]["MXBlockA"]:
      _reg("address", "AddressMXScaleA")
    _reg("address", "AddressB")
    if kernel["ProblemType"]["MXBlockB"]:
      _reg("address", "AddressMXScaleB")
    if kernel["ProblemType"]["Sparse"]:
      _reg("address", "AddressMetadata")
    if isStreamK(kernel) and kernel["StreamKAtomic"] == 0:
      _reg("address", "AddressWorkspace")
      _reg("address", "AddressFlags")

    # -- Strides ---------------------------------------------------------------
    for i in range(self.states.d.numSgprStrides):
      _reg("uint32", "StrideD%d" % i)
    for i in range(self.states.c.numSgprStrides):
      _reg("uint32", "StrideC%d" % i)
    for i in range(self.states.a.numSgprStrides):
      _reg("uint32", "StrideA%d" % i)
    if kernel["ProblemType"]["MXBlockA"]:
      for i in range(self.states.mxsa.numSgprStrides):
        _reg("uint32", "StrideScaleA%d" % i)
    for i in range(self.states.b.numSgprStrides):
      _reg("uint32", "StrideB%d" % i)
    if kernel["ProblemType"]["MXBlockB"]:
      for i in range(self.states.mxsb.numSgprStrides):
        _reg("uint32", "StrideScaleB%d" % i)
    if kernel["ProblemType"]["Sparse"]:
      for i in range(self.states.m.numSgprStrides):
        _reg("uint32", "StrideMetadata%d" % i)

    # -- Packed-batch magic divisors -------------------------------------------
    for i, _ in enumerate(kernel["PackedC0IdxChars"][:-1]):
      idx = kernel["PackedC0IndicesX"][i]
      _reg("uint32", magicSizeSemantic("MagicNumberSize", kernel["MagicDivAlg"]), idx)
      _reg("uint32", magicSizeSemantic("MagicShiftSize", kernel["MagicDivAlg"]), idx)
    for i, _ in enumerate(kernel["PackedC1IdxChars"][:-1]):
      idx = kernel["PackedC1IndicesX"][i]
      _reg("uint32", magicSizeSemantic("MagicNumberSize", kernel["MagicDivAlg"]), idx)
      _reg("uint32", magicSizeSemantic("MagicShiftSize", kernel["MagicDivAlg"]), idx)

    # -- Alpha / Beta ----------------------------------------------------------
    numSgprAlpha = max(1, int(self.states.bpeCinternal / 4))
    _reg("float64" if numSgprAlpha > 1 else "uint32", "Alpha")
    if kernel["ProblemType"]["UseBeta"] or isPersistentDataParallel(kernel):
      numSgprBeta = max(1, int(self.states.bpeCinternal / 4))
      _reg("float64" if numSgprBeta > 1 else "uint32", "Beta")

    # -- StreamK scalar args ---------------------------------------------------
    if isPersistentDataParallel(kernel):
      _reg("uint32", "ItersPerTile")
      _reg("uint32", "PersistentGrid")
    elif hasDynamicAssignment(kernel):
      _reg("uint32", "ItersPerTile")
      _reg("uint32", "TotalItems")
      _reg("uint32", "SKTiles")
      _reg("uint32", "SKSplit")
      _reg("uint32", "SKItersPerWI")
      _reg("uint32", "SKGrid")
    elif hasHybridAssignment(kernel):
      _reg("uint32", "ItersPerTile")
      _reg("uint32", "HybridMagicNumberItersPerTileOrTotalItems")
      _reg("uint32", "HybridMagicShiftItersPerTileOrSKTiles")
      _reg("uint32", "HybridSKItersPerWGOrSKSplit")
      _reg("uint32", "HybridSKGridOrSKItersPerWI")
      _reg("uint32", "HybridSKTilesAndSplitOrSKGrid")
    elif isStreamK(kernel):
      _reg("uint32", "ItersPerTile")
      _reg("uint32", "MagicNumberItersPerTile")
      _reg("uint32", "MagicShiftItersPerTile")
      _reg("uint32", "SKItersPerWG")
      _reg("uint32", "SKGrid")
      _reg("uint32", "SKTilesAndSplit")

    if isPersistentDataParallel(kernel):
      # DataParallel uses KernArgsVersion=3, including its permanent beta slot.
      # Preserve argument order inside each group (strides and packed indices).
      def dataParallelArgPrefixOrder(arg):
        name = arg["semantic"]
        fixed = {
          "GemmInfo": 0, "InternalArgs": 1, "InternalArgs1": 2, "NumWorkGroups": 3,
          "DebugBuffer": 6, "AddressA": 7, "AddressMXScaleA": 8,
          "AddressB": 9, "AddressMXScaleB": 10, "AddressMetadata": 16,
          "ItersPerTile": 17, "PersistentGrid": 18, "Alpha": 19, "Beta": 20,
          "AddressD": 21, "AddressC": 22,
        }
        if name in fixed:
          return fixed[name]
        for prefix, rank in (("SizeFree", 4), ("SizeSum", 5), ("StrideA", 11),
                             ("StrideScaleA", 12), ("StrideB", 13), ("StrideScaleB", 14),
                             ("StrideMetadata", 15), ("StrideD", 23), ("StrideC", 24),
                             ("MagicNumberSize", 25), ("MagicShiftSize", 25)):
          if name.startswith(prefix):
            return rank
        raise ValueError("Unknown DataParallel argument: " + name)
      self.kernelArgDefs.sort(key=dataParallelArgPrefixOrder)

    # -- Scale addresses -------------------------------------------------------
    if kernel["ProblemType"]["UseScaleAB"]:
      _reg("address", "AddressScaleA")
      _reg("address", "AddressScaleB")
    if kernel["ProblemType"]["UseScaleCD"]:
      _reg("address", "AddressScaleC")
      _reg("address", "AddressScaleD")
    if kernel["ProblemType"]["UseScaleAlphaVec"]:
      _reg("address", "AddressScaleAlphaVec")

    # -- Bias ------------------------------------------------------------------
    if self.states.useBias != DataDirection.NONE:
      _reg("address", "AddressBias")
      if self.states.needBiasType:
        _reg("uint32", "BiasType")
        _reg("uint32", "StrideBias")

    if isPersistentDataParallel(kernel) and self.states.useGateResidual:
      _reg("address", "AddressGateResidual")
      _reg("uint32", "GateResidualType")
      for i in range(self.states.gate.numSgprStrides):
        _reg("uint32", "StrideGate%d" % i)

    # -- FactorDim -------------------------------------------------------------
    enableFactorDim = False
    if scaleAlphaVectorMode(kernel["ProblemType"]["UseScaleAlphaVec"]) == 3:
      enableFactorDim = True
    if self.states.needBiasType and kernel["ProblemType"]["UseBias"] == 3:
      enableFactorDim = True
    if enableFactorDim:
      _reg("uint32", "FactorDim")

    # -- E tensor --------------------------------------------------------------
    if kernel["ProblemType"]["UseE"]:
      _reg("address", "AddressE")
      for i in range(self.states.e.numSgprStrides):
        _reg("uint32", "StrideE%d" % i)

    # -- Activation args -------------------------------------------------------
    if ((kernel["ProblemType"]["ActivationType"] != 'none') and kernel["ActivationFused"]):
      actArgType = "float64" if self.states.numActivationArgSize > 1 else "float32"
      for idx in range(len(kernel["ProblemType"]["ActivationType"].getAdditionalArgStringList())):
        _reg(actArgType, "ActivationArg", idx)
      if kernel["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
        _reg("uint32", "ActivationTypeArg")

    # -- Peer D output ---------------------------------------------------------
    if kernel["ProblemType"]["OutputPeerD"]:
      _reg("int64", "DeltaPeerD")

    # -- Amax output -----------------------------------------------------------
    if kernel["ProblemType"]["OutputAmaxD"]:
      _reg("address", "AddressAmaxOut")
      _reg("address", "AmaxWS")
      _reg("address", "AmaxSync")

    # -- MBSK (MultipleBufferSingleKernel) -------------------------------------
    # Must match the canonical condition used by Signature.py and elsewhere in
    # this file (e.g. the ExpertSchedulingMode gate above): AdaptiveGemmGSUA=1
    # also requires these trailing args, even for plain MultipleBuffer mode.
    if kernel["GlobalSplitUAlgorithm"] == 'MultipleBufferSingleKernel' or kernel["AdaptiveGemmGSUA"] == 1:
      _reg("address", "AddressTD")
      _reg("address", "Synchronizer")
      _reg("uint32", "GSUSync")

    if not kernel["ProblemType"]["GroupedGemm"]:
      for tensor in ("D", "C", "A", "B"):
        _reg("uint64", "BatchOffset" + tensor)

    # One entry for the whole fixed-size fusegemmm a2a segment
    if isFusedA2A(kernel["ProblemType"]):
      _reg("uint32", "FusedA2ASegment")

    if kernel["ProblemType"]["StochasticRounding"] and not self.states.asmCaps["v_prng_b32"]:
      _reg("uint32", "RNDSeed")

  def _getKernelSource(self, kernel: Solution):
    """
    Returns the source of the kernel, either C++ or assembly.
    """
    fileString = ""
    tensorParametersA = {}
    tensorParametersB = {}
    self._initKernel(kernel, tensorParametersA, tensorParametersB)
    self._rejectStaticVgprOverflow(kernel)
    # _initKernel only records a rejection (subtile LDS layout), so that validating a solution
    # with _initKernel alone (ductile) does not raise; stop here instead.
    self.stopOnOverflowedResources(kernel)

    self._registerKernelArgs(kernel)
    gridX = "TilesXYBatchGSU"
    if isPersistent(kernel):
      gridX = "PersistentGrid" if isPersistentDataParallel(kernel) else ("PersistentWithBatch" if kernel["ProblemType"]["NumIndicesC"] > 2 else "PersistentNoBatch")
    kernel["CustomKernel"] = {
      "name": self.states.kernelName,
      "args": self.kernelArgDefs,
      "macrotile": [kernel["MacroTile0"], kernel["MacroTile1"], kernel["DepthU"]],
      "threads": [kernel["NumThreads"], 1, 1],
      "grid": [gridX, "One", "One"],
      "workspaceType": "None",
      "workspaceSizePerElemC": 0,
      "workspaceSizePerElemBias": 0,
      "generated": True,
    }
    from .CustomKernels import validateCustomPersistentArgs
    validateCustomPersistentArgs(kernel)

    self.stringIdx = 0
    if not kernel["UseSubtileImpl"]:
      (error, kb) = self.kernelBody(kernel, tensorParametersA, tensorParametersB)
    else:
      (error, kb) = self.kernelBodySubtile(kernel, tensorParametersA, tensorParametersB)

    kb = str(kb)
    if self.states.archCaps["HasVALUReadSGPRHazard"]:
      kb, numHazards = insertSgprHazardWaits(kb)
      print2(f"  {numHazards} gfx12 SGPR read hazards covered with s_wait_alu")
    fileString += kb

    if isPersistentDataParallel(kernel) or isStreamKSpatialCluster(kernel):
      # rocisa emits the outer ABI version. Persistent kernels with a newer
      # payload must carry its version when this assembly is reused without
      # its original solution record. This also prevents unsupported custom
      # StreamK ABI2 descriptors from being mistaken for legacy ABI0.
      legacyMetadata = "custom.config:\n  InternalSupportParams:\n    KernArgsVersion: 3\n"
      policyMetadata = (
        "custom.config:\n"
        f"  TileProcessingStrategy: {kernel['TileProcessingStrategy']}\n"
        "  WorkAssignment: StaticGrid\n"
      )
      if isStreamKSpatialCluster(kernel):
        policyMetadata += f"  ClusterDim: {list(kernel['ClusterDim'])}\n"
      policyMetadata += (
        "  InternalSupportParams:\n"
        "    KernArgsVersion: 3\n"
        f"    PersistentLoopArgsVersion: {kernel['InternalSupportParams']['PersistentLoopArgsVersion']}\n"
      )
      if legacyMetadata not in fileString:
        raise ValueError("Persistent kernel is missing its KernArgsVersion=3 assembly metadata")
      fileString = fileString.replace(legacyMetadata, policyMetadata, 1)

    if error != 0:
      if self.debugConfig.forceGenerateKernel:
        printWarning("Generating kernel source resulted in error {}, but ForceGenerateKernel=1 so saving source".format(error))
      else:
        raise RuntimeError("Generating kernel source resulted in error {}".format(error))
    return fileString


  @abc.abstractmethod
  def getSourceFileString(self, kernel) -> Tuple[int, str]:
    """
    Returns a string suitable for placing in Kernels.cpp.  This means the actual kernel source in the case
    of a source kernel, or an assembled code object byte array definition in the case of an assembly kernel.

    In the case of an assembly kernel, this function has the side effect of creating the following files:
     * An assembly source file
     * An object file
     * A code object file
     * A Python script which can create byte array variable definitions.
    """

  def getHeaderFileString(self, kernel):
    kernelName = getKernelNameMin(kernel, self.debugConfig.splitGSU)
    fileString = "" # CHeader
    fileString += "extern const unsigned char %s_coba[]; // code object byte array\n" % kernelName

    return fileString


  def setRocIsa(self, data, outOptions):
    ti = rocIsa.getInstance()
    ti.setData(data)
    ti.setOutputOptions(outOptions)

  def updateBranchPlaceHolder(self, module, placeholders, targets, operations):
    phs = [ ph for ph in placeholders ]
    found_phs = {}

    def findInstByName(module, names, count):
      for inst in module.items():
        if isinstance(inst, Module):
          if inst.name in phs:
            found_phs[count] = inst
            count += 1
          else:
            count = findInstByName(inst, names, count)
        elif (not isinstance(inst, TextBlock)):
          count += 1
      return count

    currentInstLength = findInstByName(module, phs, 0)
    if len(found_phs) == 0:
      return

    counts = reversed(sorted(found_phs.keys())) if sys.version_info < (3,8) else reversed(found_phs.keys())
    for count in counts:
      _placeholder = found_phs[count]
      ph_idx = placeholders.index(_placeholder.name)

      _target = Label(targets[ph_idx], "")
      _operation = operations[ph_idx]

      _placeholder.name = "Branch_%s"%_target.getLabelName()
      if _operation == "SCBranchSCC0":
        if currentInstLength - count + 1 >= self.states.asmCaps["ShortBranchMaxLength"]:
          with self.allocTmpSgpr(3, tag="updateBranchPlaceHolder_tmpSgprInfo") as tmpSgprInfo:
              _placeholder.add(self.longBranchScc0(_target, 1, tmpSgprInfo))
        else:
          _placeholder.add(SCBranchSCC0(labelName=_target.getLabelName()))
      elif _operation == "SCBranchSCC1":
        if currentInstLength - count + 1 >= self.states.asmCaps["ShortBranchMaxLength"]:
          with self.allocTmpSgpr(3, tag="updateBranchPlaceHolder_tmpSgprInfo2") as tmpSgprInfo:
              _placeholder.add(self.longBranchScc1(_target, 1, tmpSgprInfo))
        else:
          _placeholder.add(SCBranchSCC1(labelName=_target.getLabelName()))
      elif _operation == "SCBranchVCCNZ":
        if currentInstLength - count + 1 >= self.states.asmCaps["ShortBranchMaxLength"]:
          with self.allocTmpSgpr(3, tag="updateBranchPlaceHolder_tmpSgprInfo3") as tmpSgprInfo:
              _placeholder.add(self.longBranchVccnz(_target, 1, tmpSgprInfo))
        else:
          _placeholder.add(SCBranchVCCNZ(labelName=_target.getLabelName()))
      elif _operation == "SBranch":
        if currentInstLength - count + 1 >= self.states.asmCaps["ShortBranchMaxLength"]:
          with self.allocTmpSgpr(3, tag="updateBranchPlaceHolder_tmpSgprInfo4") as tmpSgprInfo:
            _placeholder.add(SLongBranchPositive(_target, tmpSgprInfo))
        else:
          _placeholder.add(SBranch(labelName=_target.getLabelName()))
      currentInstLength += countInstruction(_placeholder)

  @property
  def isa(self):
    return self.states.version

  def initTDMDescriptor(self, kernel, tP) -> Module:
    assert False, "Should be overrided"

  def initTDMDescriptorWaveSeparated(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def tdmGlobalOffset(self, kernel, tP, useDescriptor=False) -> Module:
    assert False, "Should be overrided"

  def tdmGlobalOffsetWaveSeparated(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def tdmApplyTileKOffsetWaveSeparated(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def tdmApplyTileKOffset(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def papResetTDMDescriptorForTailWaveSeparated(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def papTdmUpdateDescriptor(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def papTdmSaveLdsBank(self, kernel) -> Module:
    assert False, "Should be overrided"

  def papTdmRestoreLdsBank(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def papDtlSaveLdsBank(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def papDtlRestoreLdsBank(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def papTdmShiftTailLdsBank(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def tdmIncrementAB(self, kernel, tP, loopIdx=None, prefetchIndex=0) -> Module:
    assert False, "Should be overrided"

  def tdmIncrementABWaveSperated(self, kernel, tPA, tPB, loopIdx=None, prefetchIndex=0,
                                 hoistedWrapUSel=False) -> Module:
    assert False, "Should be overrided"

  def hoistWaveParityWrapUSel(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def packTdmParityIntoArgType(self, kernel) -> Module:
    assert False, "Should be overrided"

  def cmpNamedArgTypeEq(self, module, value, comment=""):
    """Compare the named ArgType domain (low 8 bits) to *value*.

    Bits above the low byte of sgpr ArgType are internal side channels: bit 8
    is TDM wave parity, bit 9 is device scalar alpha and bit 29 is the host's
    pure-gemm bit. Masking every named
    value test keeps == 2 / == 3 dispatch correct independent of those flags
    (persistent graWorkGroup is emitted before parity packing but runs after it
    on tile N+1).
    """
    with self.allocTmpSgpr(1, tag="cmpNamedArgTypeEq") as tmp:
      module.add(SAndB32(dst=sgpr(tmp.idx), src0=sgpr("ArgType"), src1=hex(0xFF),
                         comment="mask ArgType domain (bits 8+ are internal flags)"))
      module.add(SCmpEQU32(src0=sgpr(tmp.idx), src1=value, comment=comment))

  def tdmSetupIncrementWaveSeparated(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"
  
  @abc.abstractmethod
  def gl2PrefetchInit(self, kernel, tPA, tPB):
    return ""

  @abc.abstractmethod
  def allocGL2PrefetchAddrVgprs(self, kernel, tPA, tPB, vgprIdx: int) -> int:
    return vgprIdx
  
  @abc.abstractmethod
  def gl2PrefetchCalcAddr(self, kernel, tPA, tPB) -> Module:
    return ""
  
  def gl2PrefetchIncrementFor(self, kernel, tPA, tPB, tcs=None) -> Module:
    """The GL2 prefetch address advance for `tcs` (None = every tensor), clamp included.

    The clamp re-reads the same loop counter and only zeroes increments, so a per-unit caller
    running it once per unit lands on the same state a single whole-tensor call would.
    """
    mod = Module()
    loopCounter = self.loopCounter(kernel, self.states.unrollIdx)
    # TailFolding: the last k-tile is partial; stop one k-tile earlier so no prefetch passes K.
    if kernel.get("_TailFolding", False) and self.tailFoldingGL2Clamp(kernel):
      # TailFolding: PGR+GL2, +1 when K has a tail, recomputed here (no SGPR kept across the loop)
      with self.allocTmpSgpr(1, tag="gl2FoldThreshold") as tmp:
        mod.add(SAndB32(dst=sgpr(tmp.idx), src0=sgpr("SizesSum+%u" % self.states.unrollIdx), \
          src1=kernel["DepthU"] - 1, comment="TailFolding: SCC = (K %% %u != 0)" % kernel["DepthU"]))
        mod.add(SAddCU32(dst=sgpr(tmp.idx), src0=kernel["PrefetchGlobalRead"] + kernel["PrefetchGL2"], src1=0, \
          comment="TailFolding: GL2 threshold = PGR+GL2 (+1 if K tail)"))
        mod.add(SCmpLeU32(loopCounter, sgpr(tmp.idx), \
          comment="TailFolding: counterL <= PGR+GL2 (+1 if K tail)"))
    else:
      mod.add(SCmpLeU32(loopCounter, kernel["PrefetchGlobalRead"] + kernel["PrefetchGL2"] \
        + self.a2aGL2EarlyStop(kernel, tPB), comment="counterL<=PGR+GL2"))
    mod.add(self.gl2PrefetchClearIncrement(kernel, tPA, tPB, tcs))
    mod.add(self.gl2PrefetchIncrementAddr(kernel, tPA, tPB, tcs))
    return mod

  @abc.abstractmethod
  def gl2PrefetchIssueLoad(self, kernel, tPA, tPB, tcs=None) -> Module:
    return ""

  @abc.abstractmethod
  def gl2PrefetchLeadCycles(self, kernel, tPA, tPB) -> int:
    return 0

  @abc.abstractmethod
  def gl2PrefetchClearIncrement(self, kernel, tPA, tPB, tcs=None) -> Module:
    return ""

  @abc.abstractmethod
  def gl2PrefetchIncrementAddr(self, kernel, tPA, tPB, tcs=None) -> Module:
    return ""
  
  @abc.abstractmethod
  def gl2PrefetchSkipPGR(self, kernel, tPA, tPB) -> Module:
    return ""

  def _nextLdsToken(self, idx: int) -> int:
    """Advance an LDS memory-token index to the next physical buffer.

    For the 3-buffer non-DTL TDM TDMPlusLdsBuf path the tokens rotate 0->1->2->0
    (mod ``numLDSBlk``) so each token names exactly one physical LDS buffer and
    stays in lockstep with the modulo-N address rotation in ``tdmSwapLdsOffset`` /
    ``localReadSwapOffsets``. That keeps the auto barrier pass from either missing
    a write/read hazard or over-syncing the prefetch the 3rd buffer exists to
    hide. Every other configuration (2 buffers, DTL, PGR>=3) keeps the original
    binary 0<->1 toggle so its token stream is byte-for-byte unchanged.

    ``TDMPlusLdsBuf == 1`` alone names this path: assignDerivedParameters clears
    the parameter unless TDM A+B + PGR2, and pins NumLdsBlk to 3 wherever it stays
    set (the one path that falls back to 2 buffers also clears it), so numLDSBlk
    needs no separate check here. It is compared against 1 rather than tested for
    truth because the unresolved auto value is -1, which is itself truthy.
    """
    if self.states.kernel.get("TDMPlusLdsBuf", 0) == 1:
      return (idx + 1) % self.states.numLDSBlk
    return self.states.memTokenLdsBuffer1 if idx == self.states.memTokenLdsBuffer0 \
      else self.states.memTokenLdsBuffer0

  def _ldsTokenBackEdgeMap(self) -> dict:
    """Map each LDS token to the token naming the same LDS region one iteration later.

    A token names a physical buffer only for the iteration it was emitted from:
    the runtime LDS addresses advance one block per loop body, so on trip ``k+1``
    the instruction tagged ``t`` touches whatever the instruction tagged
    ``map[t]`` touched on trip ``k``. postMainLoopBarrierCheckAndReset uses that
    to carry loop-tail phases onto the right token across the back edge. Empty
    when the tokens do not rotate, which leaves the carry an identity - the
    classic behaviour, and what the binary 0<->1 toggle already amounts to once
    ExpandPointerSwap's two loop copies have each taken it.

    A token is not an LDS buffer index, so the advance cannot be arithmetic on
    the token itself: ``_getLdsReadMemToken`` builds it as
    ``memTokenLdsSplit[buffer][half]``, which for TDMSplit puts the half-1 tokens
    in a numbering disjoint from the buffer tokens. Rotate the buffer row with
    ``_nextLdsToken``, the same primitive codegen swaps with, then read the token
    back out of the same table so each LDS region stays in its own ring.
    Tokens outside the table (the metadata token) name no rotating buffer and are
    left out, so the caller's lookup falls back to identity for them.
    """
    if self.states.kernel.get("TDMPlusLdsBuf", 0) != 1:
      return {}
    splitTable = self.states.memTokenLdsSplit
    backEdgeMap = {}
    for buf, row in enumerate(splitTable):
      # One _nextLdsToken per loop body is what the body itself does to the read
      # and tensor tokens, so a whole iteration advances the buffer loopCopies times.
      nextBuf = buf
      for _ in range(self.states.unrollLoopCopies):
        nextBuf = self._nextLdsToken(nextBuf)
      for half, token in enumerate(row):
        backEdgeMap[token] = splitTable[nextBuf][half]
    return backEdgeMap

  def resetLdsTokensForTailLoop(self) -> None:
    """Point all LDS-related memory tokens at buffer 0 before tail-loop codegen.

    Keep assignments in sync with the baseline next to ``memTokenLdsBuffer*`` setup
    (``ldsReadTokenIdx`` / ``ldsTensorTokenIdx`` / ``ldsDirectToLDSTokenIdx`` /
    ``ldsWriteTokenIdx``).
    """
    t0 = self.states.memTokenLdsBuffer0
    self.states.ldsWriteTokenIdx = t0
    self.states.ldsReadTokenIdx = t0
    self.states.ldsTensorTokenIdx = t0
    self.states.ldsDirectToLDSTokenIdx = t0
    if self.states.dcpTokenGate:
      for side in ("A", "B"):
        token = self.states.memTokenLdsDcp[side][0]
        setattr(self.states, "ldsReadTokenIdx%s" % side, token)
        setattr(self.states, "ldsTensorTokenIdx%s" % side, token)

  def resetTDMDescriptorForTail(self, kernel, tP) -> Module:
    assert False, "Should be overrided"

  def resetTDMDescriptorForTailWaveSeparated(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

  def graIncrementMask(self, kernel, tPA, tPB) -> Module:
    assert False, "Should be overrided"

##############################################################################
# Assert
##############################################################################

def bomb(scratchVgpr, cookie=None):
    """
    Cause a GPUVM fault.
    Instruction after the bomb will write the cookie to SGPR0, so you can see the cookie in the
    backtrace. Useful for locating which spot in code generated the bomb
    vgprAddr controls which vgpr to overwrite with the null pointer address
    """

    module = Module("bomb")
    vgprAddr = scratchVgpr

    if cookie != None:
        if cookie < 0:
            module.add(Label("bomb_neg%u" % abs(cookie), ""))
        else:
            module.add(Label("bomb_%u" % abs(cookie), ""))
    module.add(VMovB32(dst=vgpr(vgprAddr+0), src=0))
    module.add(VMovB32(dst=vgpr(vgprAddr+1), src=0))
    module.add(FlatLoadB32(dst=vgpr(vgprAddr), vaddr=vgpr(vgprAddr,2), comment="bomb - force fault" ))

    # This move does not execute but appears in the instruction stream immediately following
    # the faulting load:
    if cookie != None:
        module.add(SMovB32(dst=sgpr(0), src=cookie, comment="bomb cookie=%d(0x%x)"%(cookie,cookie&0xffffffff)))

    return module

class Assert():
    def __init__(self, laneSGPRCount, wavefrontSize, enableAsserts):
        self.printedAssertCnt = 0
        self.laneSGPRCount = laneSGPRCount
        self.wavefrontSize = wavefrontSize
        self.enableAsserts = enableAsserts

    ##############################################################################
    # assertCommon : Common routine for all assert functions.
    # On entry, we have already set the exec-mask so any enabled lanes should bomb
    ##############################################################################
    def assertCommon(self, vtmp, cookie=-1):
        module = Module("assertCommon")
        if self.enableAsserts:
            self.printedAssertCnt += 1
            # Default cookie for asserts is negative of printed #asserts
            # Can be used to roughly identify which assert in the code is firing
            module.add(bomb(vtmp, cookie if cookie != -1 else -self.printedAssertCnt))
        return module

    ##############################################################################
    # assertCmpCommon : Common routine for all assert comparison functions
    ##############################################################################
    def assertCmpCommon(self, inst, val0, val1, vtmp, cookie=-1):
        assert issubclass(inst, VCmpXInstruction)
        module = Module("assertCmpCommon")
        if self.enableAsserts:
            module.add(SOrSaveExecMask(dst=sgpr("SaveExecMask",self.laneSGPRCount), src=0, \
                comment="assert: saved execmask"))
            # true16: 16-bit compares need a .l/.h suffix on their vgpr operands.
            # Tag .l on NoSDWA (no-op on legacy); only vgpr operands are tagged.
            if inst.__name__.endswith(("I16", "U16", "F16")):
                if getattr(val0, "regType", None) == "v":
                    val0 = t16(val0, HighBitSel.LOW)
                if getattr(val1, "regType", None) == "v":
                    val1 = t16(val1, HighBitSel.LOW)
            module.add(inst(dst=VCC(), src0=val0, src1=val1, comment="v_cmp")) # type: ignore
            module.add(self.assertCommon(vtmp, cookie))
            module.add(SOrSaveExecMask(dst=VCC(), src=sgpr("SaveExecMask",self.laneSGPRCount), \
                comment="assert: restore execmask"))
        return module

    ##############################################################################
    # Handle different conditions for the asserts:
    # These support uin32 compare, float could be added later
    # Asserts currently modify vcc
    ##############################################################################
    def eq(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXNeU32, val0, val1, vtmp, cookie)

    def eq_u16(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXNeU16, val0, val1, vtmp, cookie)

    def ne(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXEqU32, val0, val1, vtmp, cookie)

    def lt_u32(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXGeU32, val0, val1, vtmp, cookie)

    def gt_u32(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXLeU32, val0, val1, vtmp, cookie)

    def le_u32(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXGtU32, val0, val1, vtmp, cookie)

    def ge_u32(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXLtU32, val0, val1, vtmp, cookie)

    def ge_i32(self, val0, val1, vtmp, cookie=-1):
        return self.assertCmpCommon(VCmpXLtI32, val0, val1, vtmp, cookie)

    # can left shift w/o losing non-zero bits:
    def no_shift_of(self, val0, shift, stmp, vtmp, cookie=-1):
        module = Module("Assert no shift of")
        # TODO - use BFE here:
        module.add(SMovB32(dst=stmp, src=hex((shift-1) << (32-log2(shift))), comment="assert_no_shift_of - compute mask"))
        module.add(SAndB32(dst=stmp, src0=stmp, src1=val0, comment="assert_no_shift_of"))
        module.add(self.eq(stmp, 0, vtmp, cookie))
        return module

    # asserts if val0 is not an integer multiple of multiple2
    # multiple2 must be a constant and power of 2
    # for example assert_multiple(A, 8) will assert if A is not multiple of 8
    def multiple_b32(self, sval, multiple2, vtmp, cookie=-1):
        module = Module("Assert multiple b32")
        if self.enableAsserts:

            stmp = sgpr("SaveExecMask") # repurpose to get a tmp sgpr
            # Width-neutral wave-mask ops (W2): rocisa ctor picks b32/b64 from the wave
            # size, so we no longer hard-select by self.wavefrontSize (which was also a
            # latent bug here: `if self.wavefrontSize` is truthy for wave32 too).
            module.add(SAndMask(dst=stmp, src0=sval, src1=multiple2-1, comment="mask" ))
            module.add(SCmpEQU32(src0=stmp, src1=0, comment="if maskedBits==0 then SCC=1 == no fault" ))
            module.add(SMovMask(dst=sgpr("SaveExecMask",self.laneSGPRCount), src=-1))
            module.add(SCMovMask(dst=sgpr("SaveExecMask", self.laneSGPRCount),  src=0, comment="Clear exec mask"))

            module.add(SAndSaveExecMask(dst=sgpr("SaveExecMask",self.laneSGPRCount), src=sgpr("SaveExecMask",self.laneSGPRCount), \
                comment="assert: saved execmask"))

            module.add(self.assertCommon(vtmp, cookie))

            module.add(SOrSaveExecMask(dst=VCC(), src=sgpr("SaveExecMask",self.laneSGPRCount), \
                comment="assert: restore execmask"))

        return module

    # assert v0 + expectedScalarDiff == v1
    # Verify that each element in v1 is scalar offset from v0
    def assert_vector_diff(self, v0, v1, expectedScalarDiff, cmpvtmp, vtmp, cookie=-1):
        module = Module("assert_vector_diff")
        module.add(VAddCOU32(dst=vgpr(cmpvtmp), \
                       dst1=VCC(), \
                       src0=expectedScalarDiff, \
                       src1=v0, \
                       comment="assert_vector_diff add expectedScalarDiff"))
        module.add(self.eq(vgpr(cmpvtmp), v1, vtmp, cookie))
        return module
