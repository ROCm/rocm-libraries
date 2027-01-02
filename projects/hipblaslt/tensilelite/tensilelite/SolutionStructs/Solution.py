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

from ..ExecutionPolicy import isStreamKSpatialCluster, isPersistent, isStreamK, isPersistentDataParallel, hasStaticAssignment, hasDynamicAssignment, hasHybridAssignment, hasDynamicPath, requiresPartialReduction, normalize_execution_policy, usesStreamKArrivalFixup, usesStreamKDynamicParallel

import collections
import copy
import contextlib
import io
import math
import sys

from enum import Enum
from typing import List, Dict, Literal, Tuple

from ..AsmStoreState import VectorDataTypes
from ..Activation import ActivationType
from ..AsmStoreState import VectorDataTypes
from ..Common import assignParameterWithDefault, IsaInfo, \
                    print1, print2, printExit, printWarning, \
                    roundUp, INDEX_CHARS, IsaVersion, SemanticVersion, \
                    roundUpToNearestMultiple, effectiveMatrixInstMN, isPow2, \
                    clusterEnabled, streamKCluster, streamKMulticast, \
                    deriveWaveParams, \
                    swizzleGeometry
from ..Common.Architectures import codeObjectVersionFor
from ..Common.DataType import DataType
from ..Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar, scaleAlphaVectorMode
from ..Common.LdsPaddingLimits import B128_PAD_STEP_BYTES, LDS_PAD_STEP_BYTES, \
                                       ldsBlockError, ldsPadError
from ..Common.LdsReadPlan import effective_lrvw_tile, fp32_lds_read_bytes
from ..Components.DecouplePGR import pgrLevelsForTensors, ldsBlocksForPgrLevel, \
                                       dcpLdsSide, \
                                       decoupledOneBlockBoth, decouplePGRBlocks, \
                                       equalPairDegeneratesToScalar, \
                                       divergentPairUnsupportedReason, \
                                       decoupledThickGateRelaxation, \
                                       DCP_THICK_GATE_TEXT, \
                                       pgrAutoPairRequested, \
                                       resolvePrefetchGlobalReadSpecialValues
from ..Components.TDMFuse import TDM_FUSE_GROUPING, TDM_SCALE_TENSORS, tdmBothTensors, \
                                       tdmFusedGroups, tdmGroupingAccepted, \
                                       tdmGroupingName, tdmKDimTrackable, tdmLiveScales, \
                                       tdmOneSidedBlockFuse, \
                                       tdmSetGroup, tdmTailFoldKDimField, tdmTailFoldKDimInRows, \
                                       TdmArrangementNotEmittable, tdmScaleKGroups, tdmWaveComponents, \
                                       tdmABShareOneLoad, tdmPairOnEveryWave, \
                                       tdmPapRejectReason, tdmScaleSharesDataSet, tdmSeparateABDescriptors, \
                                       tdmSharedScaleSetActive, tdmFusePaired, \
                                       tdmWavePartition, tdmWaveSeparated
from ..Components.NonTemporal import ntBitIgnored, tdmAbsentHints, tdmIgnoredHints
from ..Components.LoopModel import Order, Registers
from ..Common.TypeValidationErrors import ConfigTypeError
from ..CustomKernels import isCustomKernelConfig, supportsUserSgprKernargPreload, validateCustomPersistentArgs
from ..Components import TDMSplit
from ..SolutionStructs.LdsPadding import get_fp4_mt_config, get_fp8_mt_config, get_mxs_mt_config, \
                                               get_fp16_mt_config, get_fp32_mt_config, get_metadata_mt_config, \
                                               get_fp4_valid_blocks, get_fp8_valid_blocks, \
                                               get_fp16_valid_blocks, get_fp32_valid_blocks, \
                                               MXS_LDS_BLOCK_BYTES, MXS_LDS_PAD_BYTES
from ..Common.GlobalParameters import defaultSolution, \
                                            defaultInternalSupportParams, \
                                            globalParameters
from ..Common.MxScaleLayout import mxFreePhase, mxFreeTile, mxLdsAlign, mxLdsNumBytes, mxTdmTileM
from ..Common.ValidParameters import validParameters, \
                                            _getExpectedTypes, \
                                            _expectedParamTypes, \
                                            _skipTypeCheck, \
                                            normalizeSwInstructionPrefetch, \
                                            parseStinkyTofuRegisterAllocation, \
                                            SW_INSTRUCTION_PREFETCH_ABSOLUTE, \
                                            SW_INSTRUCTION_PREFETCH_AUTO
from .Naming import getSolutionNameFull
from .mxs_interleave_extra import extraVgprMatters
from .Problem import ProblemType, isFusedA2A
from .lds_layout import format_lds_layout
from .segment_interleave import evaluate as segIntEval, aligned_budget_ok as segAlignedBudget, \
  b_rotate_reason as segBRotateReason, a_rotate_reason as segARotateReason, \
  b_contiguous_reason as segBContiguousReason, \
  contiguous_mi_supported as segContiguousMISupported, \
  paired_buffer_reason as segPairedReason, paired_buffer_offsets as segPairedOffsets, \
  paired_buffer_layout_reason as segPairedLayoutReason, \
  persistent_keeps_unpaired as segPersistentKeepsUnpaired
from ..Toolchain.Component import Assembler
from ..Components.CustomSchedule import hasCustomSchedule

from ..Component import TensorDataMover
from ..Components.TDMStoreInst import tdmStoreLdsBytes, tdmStoreLdsPads, tdmStoreRejectReason, tdmStoreVectorRejectReason
from ..Components.ScalarLoadB import scalarLoadBChunk
from ..Components.TensorDataMover import TensorDataMoverLoad
from ..GirContract import girFrameSupports
from .Utilities import TDM_PAD_INTERVAL_LIMIT, isSubtileIterateMode, reject, roundupRatio, pvar
from .Validators.LocalReadPrefetch import localReadPrefetchRejections
from .Validators.TDMSplit import duSplitQuantumRejection, fusedRegionRejection, \
                                 segmentInterleaveSplitRejection, waveTileSplitRejection
from .Validators.MXScaleFormat import validateHostPreSwizzle128x4, validateMXScaleFormatCombination
from .Validators.Subtile import (subtileStackForTLU1, subtileTLU1StackReason,
                                 validateSubtileGRKPartition)
from ..Common.Utilities import complexWmmaSplitSupported, isMxf4SubtilePath, isSubtileSwizzledTensor, plsinFp8Operand, plsinStoreDataTypes, swizzleTensorMaxDepthU, SWIZZLE_BLOCK_ROWS


def _splitVectorWidthCap(state, tc):
  """The widest VectorWidth `tc` may take under UseLoopModel, or None for no cap.

  A TDMSplit that cuts `tc`'s M/N axis needs a vector to stay inside one region of the wave
  tile, so the vector cannot be the whole wave tile: at most MIWaveTile / factor."""
  if not state.get("UseLoopModel"):
    return None
  factor, axis = TDMSplit.split_of(state, tc)
  if axis != TDMSplit.AXIS_MT or factor <= 1:
    return None
  return max(1, int(state["MIWaveTile"][0 if tc == "A" else 1]) // factor)


def _capSplitVectorWidth(state, tc, vw):
  """An auto-derived `vw`, halved until it fits `_splitVectorWidthCap`."""
  cap = _splitVectorWidthCap(state, tc)
  while cap is not None and vw > cap and vw > 1:
    vw //= 2
  return vw


def _oneSidedMX(state):
  """True when exactly one of A and B carries MX scales."""
  problemType = state["ProblemType"]
  return bool(problemType.get("MXBlockA", 0)) != bool(problemType.get("MXBlockB", 0))


def _oneSidedMXHead(state):
  """The subject of every one-sided MX rejection, with both MXBlock values."""
  problemType = state["ProblemType"]
  return ("MX scales on one tensor only (MXBlockA=%d, MXBlockB=%d)"
          % (problemType.get("MXBlockA", 0), problemType.get("MXBlockB", 0)))


def _lowPrecisionComplexUnsupportedReason(state):
  """Keep new complex storage types on the paths with a defined epilogue."""
  problem = state["ProblemType"]
  dtype = problem["DataType"]
  if not dtype.isLowPrecisionComplex():
    return None

  if tuple(state["ISA"]) != (12, 5, 1):
    return "CH/CBF kernels are supported only on gfx1251"
  if problem["MXBlockA"] or problem["MXBlockB"]:
    return "CH/CBF does not support nonzero MXBlockA/MXBlockB"
  if (problem["DataTypeA"] != dtype or problem["DataTypeB"] != dtype or
      problem["MacDataTypeA"] != dtype or problem["MacDataTypeB"] != dtype):
    return "CH/CBF requires matching packed A/B and MAC types"
  if not problem["ComputeDataType"].isSingleComplex() or not problem["HighPrecisionAccumulate"]:
    return "CH/CBF requires complex-f32 compute and HighPrecisionAccumulate"
  if state.get("StreamK", 0) or state.get("TileProcessingStrategy") == "StreamK" or state["GlobalSplitU"] != 1:
    return "CH/CBF does not support StreamK or GlobalSplitU != 1"
  if state["GlobalSplitUAlgorithm"] != "MultipleBuffer":
    return "CH/CBF requires GlobalSplitUAlgorithm=MultipleBuffer"
  if state.get("WaveSplitK", False) or state["WorkGroup"][2] != 1 or state.get("LocalSplitU", 1) > 1:
    return "CH/CBF does not support LocalSplitU > 1 or WaveSplitK"
  if state["UseSubtileImpl"] or state["StoreRemapVectorWidth"]:
    return "CH/CBF does not support UseSubtileImpl or store remap"
  hasMI = state.get("EnableMatrixInstruction", bool(state.get("MatrixInstruction")))
  if state["TDMInst"] and not hasMI:
    return "CH/CBF TDM requires WMMA"
  if state["ClusterDim"] != [1, 1] and state["TDMInst"] != 3:
    return "CH/CBF clusters require TDMInst=3"

  unsupported = (
      "UseBias", "UseE", "Gradient", "UseGateResidual", "UseScaleAB", "UseScaleCD",
      "UseScaleAlphaVec", "OutputAmaxD", "StochasticRounding", "Sparse",
      "FusedGemmA2A", "ScaleBlockSizesA", "ScaleZeroPointA", "Activation",
  )
  for key in unsupported:
    if problem.get(key, False):
      return f"CH/CBF does not support {key}"
  if problem["ActivationType"] != 'none':
    return "CH/CBF does not support activation"

  if hasMI and state["WavefrontSize"] != 32:
    return "CH/CBF WMMA requires WavefrontSize=32"
  if dtype.isComplexBFloat16() and not hasMI:
    return "CBF VALU is unsupported; use WMMA"
  return None


def _deriveAndValidateMXScaleLayoutAndTransport(state, asmCaps, archCaps, printRejectionReason):
  """Resolve the ``MXLoadInst`` / ``MXScaleFormat`` / ``TDMInst`` triple.

  Lifted out of ``Solution.assignDerivedParameters`` so it can be exercised
  by unit tests without standing up an entire solution-derivation pipeline.

  The function:
    * Resolves the ``"Auto"`` sentinels on ``MXLoadInst`` / ``MXScaleFormat``
      against the current ISA's caps and the problem's MX block presence.
    * Promotes ``TDMInst`` to ``3`` (A + B) when ``MXLoadInst="TDM"`` is
      paired with the default ``TDMInst=0``, honoring the "both-or-none"
      TDMInst invariant.
    * Enforces every reject the original PR added: ``GlobalLoad`` not yet
      implemented, ``TDM`` requires ``HasTDM``, non-TDM transport with a
      non-zero ``TDMInst`` is incompatible, any swizzled format requires
      ``HasMXScaleSwizzle``, the format/transport pairing rules, and the
      gfx1250 "MX needs TDMInst unless StreamK" guard.

  Args:
      state: Solution state dict; mutated in place.  Must contain
          ``MXLoadInst``, ``MXScaleFormat``, ``TDMInst``, ``ISA``,
          ``StreamK``, and ``ProblemType[MXBlockA|MXBlockB]``.
      asmCaps: Mapping with at least ``"HasTDM"`` (bool).
      archCaps: Mapping that may contain ``"HasMXScaleSwizzle"`` (bool).
      printRejectionReason: Forwarded to :func:`reject`.

  Returns:
      ``True`` if the state is valid (no reject fired); ``False`` if a
      reject was emitted, in which case ``state["Valid"]`` is also ``False``
      and the caller should propagate the early return upstream.
  """
  hasMXBlock      = bool(state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"])
  hasMxSwizCap    = bool(archCaps.get("HasMXScaleSwizzle", False))
  hasHostPreSwiz  = bool(archCaps.get("SupportsHostPreSwizzleMxScale", False))

  if not validateHostPreSwizzle128x4(state, False, printRejectionReason):
    return False

  # MXLoadInst default: TDM iff TDMInst != 0; otherwise BufferLoad.
  if state["MXLoadInst"] == "Auto":
    state["MXLoadInst"] = "TDM" if state["TDMInst"] != 0 else "BufferLoad"

  # GlobalLoad is reserved for a future flat/global_load MX path.
  if state["MXLoadInst"] == "GlobalLoad":
    reject(state, printRejectionReason, "MXLoadInst=GlobalLoad not implemented yet")
    return False

  # Transport-vs-cap.
  if state["MXLoadInst"] == "TDM" and not asmCaps["HasTDM"]:
    reject(state, printRejectionReason, "MXLoadInst=TDM requires asmCaps.HasTDM")
    return False

  # TDMInst must agree with MXLoadInst so downstream enableTDMA/B is consistent.
  # When MXLoadInst=TDM and TDMInst=0, promote TDMInst to 3 (A and B), which
  # honors the "both-or-none" invariant on TDMInst. Disagreements are rejected.
  if state["MXLoadInst"] == "TDM" and state["TDMInst"] == 0:
    state["TDMInst"] = 3
  elif state["MXLoadInst"] != "TDM" and state["TDMInst"] != 0:
    reject(state, printRejectionReason,
           "MXLoadInst=%s is incompatible with TDMInst=%d" % (state["MXLoadInst"], state["TDMInst"]))
    return False

  # MXScaleFormat default:
  #   MXLoadInst=TDM            -> InMemorySwizzle
  #   MX on gfx950 + BufferLoad -> HostPreSwizzle (gfx950's only swizzling mode)
  #   otherwise                 -> NoSwizzle (canonical)
  if state["MXScaleFormat"] == "Auto":
    if state["MXLoadInst"] == "TDM":
      state["MXScaleFormat"] = "InMemorySwizzle"
    elif hasMXBlock and hasHostPreSwiz:
      state["MXScaleFormat"] = "HostPreSwizzle"
    else:
      state["MXScaleFormat"] = "NoSwizzle"

  # Cap guard: any swizzled format requires HasMXScaleSwizzle.
  if state["MXScaleFormat"] in ("InMemorySwizzle", "HostPreSwizzle") and not hasMxSwizCap:
    reject(state, printRejectionReason,
           "MXScaleFormat=%s requires archCaps.HasMXScaleSwizzle" % state["MXScaleFormat"])
    return False

  # Format-vs-transport. These compatibility rules apply only when MX scales
  # are present; without MX scales MXScaleFormat is a don't-care.
  if hasMXBlock:
    if state["MXScaleFormat"] == "InMemorySwizzle" and state["MXLoadInst"] != "TDM":
      reject(state, printRejectionReason,
             "MXScaleFormat=InMemorySwizzle requires MXLoadInst=TDM "
             "(in-memory MX scale swizzling is not supported with %s)" % state["MXLoadInst"])
      return False
    if state["MXScaleFormat"] == "HostPreSwizzle" and state["MXLoadInst"] != "BufferLoad":
      reject(state, printRejectionReason,
             "MXScaleFormat=HostPreSwizzle requires MXLoadInst=BufferLoad")
      return False
    if state["MXScaleFormat"] == "HostPreSwizzle" and not hasHostPreSwiz:
      reject(state, printRejectionReason,
             "MXScaleFormat=HostPreSwizzle is only implemented on the gfx950 host pipeline")
      return False
    if state["MXLoadInst"] == "TDM" and state["MXScaleFormat"] != "InMemorySwizzle":
      reject(state, printRejectionReason,
             "MXLoadInst=TDM currently always produces MXScaleFormat=InMemorySwizzle "
             "(got %s)" % state["MXScaleFormat"])
      return False
    # The subtile scale path derives its group span from the swizzled layout --
    # KernelWriter computes roundUp(ceil(K/mxBlock), 8) * 32, which is the host
    # pre-swizzle padding and grouping, not anything the canonical layout has.
    # Measured on gfx950, NoSwizzle under UseSubtileImpl faults or returns NaN on
    # all four layouts, and nothing selects it there (Auto gives HostPreSwizzle),
    # so refuse it rather than emit a kernel that reads the wrong scales.
    if state["MXScaleFormat"] == "NoSwizzle" and state.get("UseSubtileImpl", False):
      reject(state, printRejectionReason,
             "MXScaleFormat=NoSwizzle is not implemented for UseSubtileImpl=1 "
             "(the subtile scale group span assumes the swizzled layout)")
      return False

    # gfx1250 MX scales require a swizzled format (InMemorySwizzle via TDM).
    # NoSwizzle is not supported on this arch.
    if state["MXScaleFormat"] == "NoSwizzle" and not archCaps.get("SupportsNoSwizzleMxScale", True):
      reject(state, printRejectionReason,
             "MXScaleFormat=NoSwizzle is not supported on gfx1250")
      return False

  return True


def _validateMXBlock128Arch(state, asmCaps, printRejectionReason):
  """Reject MXBlock 128 and 2D MX scales off gfx1250.

  Only the WMMA_V3 path splats one scale byte per WMMA and indexes 2D scale
  rows; elsewhere (e.g. gfx950) these solutions fail kernel generation.
  """
  if asmCaps.get("HasWMMA_V3", False):
    return True
  for tc in ("A", "B"):
    mxBlock = state["ProblemType"][f"MXBlock{tc}"]
    if mxBlock == 128 or (mxBlock and state["ProblemType"][f"MXBlockFree{tc}"] > 1):
      reject(state, printRejectionReason,
             f"MXBlock{tc} 128 and 2D MX scales require WMMA_V3 (gfx1250)")
      return False
  return True


def _validateMXLocalReadWidth(state, asmCaps, printRejectionReason):
  """Reject invalid MX scale units and undersized M-major local reads.

  The WMMA_V3 in-memory-swizzle path reads one byte per MX scale. Every MX
  local-read layout requires a positive ``MatrixInstK // MXBlock`` scale unit.
  For an M-major LDS layout, one local read spans ``VectorWidth`` scale bytes;
  a narrower read makes ``LocalReadMFMA.localReadMX`` compute zero tiles per
  read.
  """
  if not asmCaps.get("HasWMMA_V3", False) \
      or state["MXScaleFormat"] != "InMemorySwizzle":
    return True

  for tc in ("A", "B"):
    mxBlock = state["ProblemType"][f"MXBlock{tc}"]
    if not mxBlock:
      continue

    mxUnit = state["MatrixInstK"] // mxBlock
    if mxUnit <= 0:
      reject(
          state,
          printRejectionReason,
          f"MX-scale local read for {tc} requires "
          f"MatrixInstK >= MXBlock{tc} ({state['MatrixInstK']} < {mxBlock})")
      return False

    if state[f"UnrollMajorLDS{tc}"]:
      continue

    vectorWidth = state[f"VectorWidth{tc}"]
    if vectorWidth < mxUnit:
      reject(
          state,
          printRejectionReason,
          f"M-major MX-scale local read for {tc} requires "
          f"VectorWidth{tc} >= MatrixInstK // MXBlock{tc} ({mxUnit}), "
          f"got {vectorWidth}")
      return False

  return True


def _validateMX2DFreeTile(state, printRejectionReason):
  """Reject 2D MX tiles whose scale rows the TDM / LRA codegen misplaces.

  The 2D scale path loads ``mxTdmTileM(MT, MXBlockFree)`` scale rows, enough for
  the worst workgroup phase, from ``(wg*MT)/MXBlockFree`` and picks a row with
  ``(phase + localM) >> log2(MXBlockFree)``. A MacroTile neither a multiple nor a
  divisor of MXBlockFree starts WGs partway into a row; _validateMXFreePhase
  checks the phase fixup can index it.

  2D also requires ``MXBlock == MatrixInstK`` (one scale byte per row along K);
  the TDM, LRA and local-read 2D paths do not handle ``mxUnit > 1``.

  2D supports ``MXBlockFree == 128`` only (``[128, 128]``). The 2D local read
  address has no lane term, so one scale row must cover a wave's whole free
  extent; smaller free blocks read row 0's scale for every row (e.g. ``[32, 128]``
  with VW 8 gets 75% of A rows wrong).

  2D also requires ``MXBlock == MatrixInstK`` (one scale byte per row along K);
  the TDM, LRA and local-read 2D paths do not handle ``mxUnit > 1``.

  The wave-separated TDM M-split gives each of ``numComp`` components
  ``scaleRows // numComp`` rows; a remainder is never loaded, and an unaligned
  MT puts MT/numComp off a row boundary. Fewer rows than components is fine
  (every component loads the full tile).
  """
  for tc, tile01 in (("A", 0), ("B", 1)):
    mxTile = state["ProblemType"][f"MXBlockFree{tc}"]
    # 1 is the 1D layout; 2D is validated for [128, 128] only.
    if state["ProblemType"][f"MXBlock{tc}"] and mxTile not in (1, 128):
      reject(state, printRejectionReason,
             f"2D MX scale for {tc} supports MXBlockFree{tc} 128 only, got {mxTile}")
      return False
    if mxTile <= 1:
      continue
    # 2D addressing (TDM wg offset, LRA wave offset, the one-VGPR local read)
    # assumes one scale byte per scale row along K, i.e. MXBlock == MatrixInstK.
    mxBlock = state["ProblemType"][f"MXBlock{tc}"]
    mxUnit = state["MatrixInstK"] // mxBlock if mxBlock else 1
    if mxUnit != 1:
      reject(state, printRejectionReason,
             f"2D MX scale for {tc} requires MXBlock{tc} == MatrixInstK ({state['MatrixInstK']}), "
             f"got mxUnit {mxUnit}")
      return False
  return True


# K extent of one HostPreSwizzle MX scale swizzle tile.
MX_SCALE_SWIZZLE_K = 256


def mxDepthUFinerThanScaleSwizzleTile(depthU) -> bool:
  """The data unroll divides the scale swizzle tile at least twice.

  This is the DepthU condition of the dual-period MXFP8 path (ScaleReuse >= 2,
  i.e. DepthU 128): only then does one scale epoch span the whole swizzle tile
  instead of DepthU.  The one-load scale check and depthUIteration both ask it.
  """
  return depthU > 0 and MX_SCALE_SWIZZLE_K % depthU == 0 and MX_SCALE_SWIZZLE_K // depthU >= 2


def mxOddWaveTileAdmitted(state, dim):
  """May dimension dim (0 = M/A, 1 = N/B) of an MX subtile solution have an odd MIWaveTile?

  Only an MX scale dimension of an mxfp8 problem (8-bit-float A and B): that
  is what the odd scale schemes serve and oddScaleSchemeRefusal looks at
  (SubtileScaleEmit.isOddScaleDim).  The side of a one-sided MX problem that
  has no scales keeps the even count every MX subtile dimension had.
  """
  pt = state["ProblemType"]
  return bool(pt["MXBlock%s" % "AB"[dim]]) and pt["DataTypeA"].is8bitFloat() and pt["DataTypeB"].is8bitFloat()


def mxScaleOverOneLoad(state, scalePeriodK):
  """Name of the first MX scale tensor ("MXSA" / "MXSB") that one subtile scale load cannot bring in, or None.

  The subtile path fetches a scale tensor with a single 16-byte load per thread
  and scale epoch (SubtileScaleEmit.emitScaleGRLoad), and the LDS scale region
  is sized to exactly that (SubtileLdsLayout._mxScaleRegionSize).  One epoch of
  scalePeriodK K needs scalePeriodK / MXBlock bytes per row, for the macro tile
  rounded up to whole 32-row swizzle groups: the scales are swizzled in groups
  of 32 rows and the load brings in whole groups, so a tile that ends inside a
  group still needs that group.  For a macro tile that is a multiple of 32
  (every even MIWaveTile) this is the macro tile itself.
  """
  bytesLoaded = state["NumThreads"] * 16
  for tc, macroTile in (("A", state["MacroTile0"]), ("B", state["MacroTile1"])):
    mxBlock = state["ProblemType"]["MXBlock%s" % tc]
    if mxBlock and bytesLoaded < (scalePeriodK // mxBlock) * roundUpToNearestMultiple(macroTile, 32):
      return "MXS%s" % tc
  return None


def _validateMX2DTdmMSplit(state, printRejectionReason):
  """Reject a 2D MX wave-separated TDM M-split that drops scale rows.

  The M-split gives each of ``numComp`` components ``scaleRows // numComp`` rows;
  a remainder is never loaded, and an unaligned MT puts MT/numComp off a row
  boundary. Fewer rows than components is fine (every component loads the full
  tile). Whether the TDM splits M or K depends on DepthU, so this
  runs once DepthU is resolved.
  """
  waveSeparated = tdmWaveSeparated(state) and not state.get("UseSubtileImpl") \
      and state["ProblemType"]["MXBlockA"] and state["ProblemType"]["MXBlockB"]
  if not waveSeparated:
    return True
  for tc, tile01 in (("A", 0), ("B", 1)):
    mxTile = state["ProblemType"][f"MXBlockFree{tc}"]
    if mxTile <= 1:
      continue
    mxBlock = state["ProblemType"][f"MXBlock{tc}"]
    mxUnit = state["MatrixInstK"] // mxBlock
    if mxUnit <= 0:
      continue  # _validateMXLocalReadWidth rejects it
    numMxKGroups = (state["DepthU"] // mxBlock) // mxUnit
    numComp, _ = tdmWavePartition(state, f"MXS{tc}")
    mt = state[f"MacroTile{tile01}"]
    scaleRows = mxTdmTileM(mt, mxTile)
    if numMxKGroups < numComp and scaleRows >= numComp \
        and (mt % mxTile != 0 or scaleRows % numComp != 0):
      reject(state, printRejectionReason,
             f"2D MX TDM M-split for {tc} requires MacroTile{tile01} ({mt}) aligned to "
             f"MXBlockFree{tc} ({mxTile}) and scale rows ({scaleRows}) a multiple of TDM "
             f"components ({numComp}); otherwise rows are dropped")
      return False
  return True


def _validateMXScaleKGroupSplit(state, printRejectionReason):
  """Reject a wave-separated MX scale tile that the row split would load in the wrong layout.

  With two or more K-groups in DepthU, a scale that rides more waves than it has K-groups either
  repeats each K-group on a run of waves (tdmWaveComponents) or falls back to the writer's row
  split. That split is laid out per component, but the local read expects K-group-major rows, so
  the scales land in the wrong rows. One K-group has no such axis and is unaffected.
  """
  if not tdmWaveSeparated(state) or state.get("UseSubtileImpl"):
    return True
  for tc in ("A", "B"):
    if not state["ProblemType"][f"MXBlock{tc}"]:
      continue
    mxTc = f"MXS{tc}"
    kGroups = tdmScaleKGroups(state, mxTc)
    if not kGroups or kGroups < 2:
      continue
    try:
      numComp = tdmWaveComponents(state, mxTc)[0]
    except TdmArrangementNotEmittable:
      continue  # reported where the arrangement is emitted
    if numComp > kGroups:
      reject(state, printRejectionReason,
             f"MX scale {tc} spans {kGroups} K-groups at DepthU={state['DepthU']} but "
             f"NumWaves={state['NumWaves']} TDMFuse={state['TDMFuse']} gives it {numComp} TDM "
             f"components; the row split would misplace scale rows. Use a DepthU whose K-group "
             f"count divides the components, or TDMFuse=0/1")
      return False
  return True


def _validateMXFreePhase(state, printRejectionReason):
  """Reject 2D MX tiles whose workgroup phase the kernel cannot index.

  A MacroTile that is neither a multiple nor a divisor of MXBlockFree starts
  workgroups partway into a scale row (e.g. MT=224 puts WG1 at N=224, 96 into
  row 1). KernelWriterAssembly.mxPhaseLraFixup adds that phase per tile and
  gives each WaveTile vector its own LocalReadAddr. It counts free elements,
  so it needs a one-byte LDS tile-stride (swizzled, MatrixInstK == MXBlock),
  needs LRA rebuilt by setupNewTile every tile, and keeps one scale per
  vector, so a vector's MI * VW columns must not straddle a row at any phase.

  The one-scale-per-vector read holds for aligned 2D tiles as well, so a vector
  wider than ``MXBlockFree`` (e.g. 256-column vectors, MI 16 * VW 16) is
  rejected there too.
  """
  for tc in ("A", "B"):
    mxTc = "MXS" + tc
    mxBlock = state["ProblemType"]["MXBlock%s" % tc]
    mxTile = mxFreeTile(state, mxTc)
    if not mxBlock or mxTile <= 1:
      continue
    mt = state["MacroTile%s" % mxTc]
    miT = state["MatrixInstM"] * state["MatrixInstBM"] if tc == "A" else state["MatrixInstN"] * state["MatrixInstBN"]
    vecCols = miT * state["VectorWidth%s" % tc]
    if not mxFreePhase(state, mxTc):
      # Aligned tiles read one scale per WaveTile vector too, so a vector wider than a
      # scale row would take one row's scale for all of them.
      if math.gcd(mt, mxTile) % vecCols:
        reject(state, printRejectionReason,
               "2D MX scale for %s: a WaveTile vector (%u columns) spans more than one "
               "MXBlockFree%s %u scale row; the 2D local read loads one scale per vector"
               % (tc, vecCols, tc, mxTile))
        return False
      continue
    why = None
    if state["MXScaleFormat"] not in ("InMemorySwizzle", "HostPreSwizzle") \
        or state["MatrixInstK"] // mxBlock != 1:
      why = "a swizzled scale with MatrixInstK == MXBlock%s" % tc
    elif state["UseSubtileImpl"] or state["PrefetchAcrossPersistent"] or state["DirectToVgpr%s" % mxTc]:
      why = "no UseSubtileImpl, PrefetchAcrossPersistent or DirectToVgpr%s" % mxTc
    else:
      if math.gcd(mt, mxTile) % vecCols:
        why = "WaveTile vectors (%u columns) dividing gcd(MT, MXBlockFree) = %u" % (vecCols, math.gcd(mt, mxTile))
    if why:
      reject(state, printRejectionReason,
             "MacroTile%s %u is not aligned to MXBlockFree%s %u; the workgroup phase needs %s"
             % (tc, mt, tc, mxTile, why))
      return False
  return True


def _validateMXFreePhaseReadOffset(state, printRejectionReason):
  """Reject a 2D MX workgroup phase whose scale reads need offsets of 64K or more.

  The per-vector LocalReadAddr of the phase fixup replaces the +64K
  LocalReadAddr fan-out, so every scale ds_load offset must stay below 64K.
  The offset is the read position inside one MXS buffer plus, under
  ExpandPointerSwap without StoreSwapAddr, the buffer swap LdsOffsetA_Blk.
  """
  if not state["ExpandPointerSwap"] or state["StoreSwapAddr"]:
    return True
  for tc in ("A", "B"):
    mxTc = "MXS" + tc
    mxBlock = state["ProblemType"]["MXBlock%s" % tc]
    if not mxBlock or not mxFreePhase(state, mxTc):
      continue
    bufferBytes = mxLdsNumBytes(state["MacroTile%s" % mxTc], state["DepthU"], mxBlock,
                                mxTile=mxFreeTile(state, mxTc), ldsPad=state["LdsPad%s" % mxTc],
                                unrollMajor=state["UnrollMajorLDS%s" % mxTc],
                                padInterval=state["LdsBlockSizePerPad%s" % mxTc])
    if state["LdsOffsetA_Blk"] + bufferBytes > 65536:
      reject(state, printRejectionReason,
             "%s 2D workgroup phase (MacroTile not aligned to MXBlockFree) needs scale read "
             "offsets below 64K; ExpandPointerSwap without StoreSwapAddr adds LdsOffsetA_Blk (%u)"
             % (mxTc, state["LdsOffsetA_Blk"]))
      return False
  return True


def papBankGapEpilogueOffset(state, epilogueSize):
  """LDS offset for the PAP vector-epilogue scratch inside the unused tail of
  compute bank 0, or None to append it after every bank.

  While the epilogue runs, PAP's prefetched next tile is being written into one
  compute bank (either one, depending on parity), so the scratch must avoid both
  banks. Only the ordinary two-bank layout is handled: [A|MXSA|MXSB|Metadata|B]
  repeated at stride LdsOffsetA_Blk, which may be rounded up to a power of two
  and leave a gap after bank 0's data.
  """
  if (epilogueSize <= 0 or state["1LDSBuffer"] != 0 or state["NumLdsBlk"] != 2
      or not state["PrefetchGlobalRead"] or state["LocalSplitU"] > 1
      or state["LDSSegmentInterleave"] in (1, 2) or state["LDSSegInterleaveOffsets"]
      or state.get("TDMSplit") or state.get("LDSSegmentBRotate") or state.get("LDSSegmentARotate")
      or decouplePGRBlocks(state)[0]):
    return None
  stride = state["LdsOffsetA_Blk"]
  regions = []
  for tc in ("A", "MXSA", "MXSB", "Metadata", "B"):
    size = state["LdsNumElementsAligned%s" % tc]
    if size > 0:
      base = state["LdsOffset%s" % tc]
      regions.extend((base + bank * stride, base + bank * stride + size) for bank in (0, 1))
  if not regions:
    return None
  bank0End = max(end for start, end in regions if start < stride)
  start = int(math.ceil(bank0End / 16) * 16)
  end = start + int(epilogueSize)
  if end > stride or any(start < hi and lo < end for lo, hi in regions):
    return None
  return start


def separateEpilogueLdsOverlap(state, epilogueSize):
  """Why the PAP vector-epilogue scratch overlaps other LDS, or None.

  The scratch [LdsOffsetBias, +epilogueSize) must miss the data range of
  compute banks 0 and 1 (the prefetched next tile may write either while the
  epilogue runs) and the AmaxD reduction region [LdsBytesNoAmax, LdsNumBytes).
  An overlap rejects the solution rather than stopping kernel generation.

  Unpaired, bank 1 repeats bank 0 at LdsOffsetA_Blk, and a bank's data ends
  where TDM stops writing B: LdsOffsetB + ldsNumBytesB, padding included. The
  alignment round-up to LdsNumElementsAlignedB after bank 1 is never written,
  and the append fallback may start inside it. Paired buffers interleave both
  banks below pairedUsedBytes instead, so that whole range is checked."""
  start = state["LdsOffsetBias"]
  end = start + int(epilogueSize)
  stride = state["LdsOffsetA_Blk"]
  bankSize = state["LdsOffsetB"] + state["ldsNumBytesB"]
  ranges = [("compute bank %u" % bank, bank * stride, bank * stride + bankSize) for bank in (0, 1)]
  segOffsets = state.get("LDSSegInterleaveOffsets") or {}
  if segOffsets.get("pairedBuffers"):
    # Paired buffers interleave both banks below pairedUsedBytes.
    ranges = [("paired compute buffers", 0, segOffsets["pairedUsedBytes"])]
  ranges.append(("AmaxD reduction", state["LdsBytesNoAmax"], state["LdsNumBytes"]))
  for name, lo, hi in ranges:
    if start < hi and lo < end:
      return "PAP vector-epilogue LDS scratch [%u, %u) overlaps %s [%u, %u)" % (start, end, name, lo, hi)
  return None


def _wmmaHiPrecRejectReason(state):
  """Why the state cannot run WmmaHiPrec FlipNegate or DoubleStep, None when it can."""
  pt = state["ProblemType"]
  # gfx1250-strict has the same ISA and the same WMMAs, so it is accepted too.
  if tuple(state["ISA"]) != (12, 5, 0) or not state["EnableMatrixInstruction"]:
    return "gfx1250 WMMA only"
  if not all(pt["DataType%s" % tc].is8bitFloat() or pt["DataType%s" % tc].isFloat4() for tc in ("A", "B")):
    return "FP8/BF8/FP4 A and B only (MX allowed)"
  if pt["DataTypeA"].isFloat4() and pt["DataTypeB"].isFloat4():
    return "A and B must not both be FP4"
  if not pt["ComputeDataType"].isSingle():
    return "FP32 accumulator only"
  if pt["Sparse"] or pt["DataType"].isComplex():
    return "no sparse or complex"
  if (state["MatrixInstM"], state["MatrixInstN"], state["MatrixInstB"]) != (16, 16, 1):
    return "16x16 WMMA only"  # 32x16 exists for FP4 x FP4 only
  if state.get("DirectToVgprA") or state.get("DirectToVgprB"):
    return "no DirectToVgpr"
  if state.get("UseSubtileImpl"):
    return "no UseSubtileImpl"
  if state.get("UseLoopModel"):
    return "no UseLoopModel"
  if state.get("numSubTiles", 1) > 1 or state.get("ForceUnrollSubIter") or state.get("InnerUnroll", 1) != 1:
    return "each operand fragment must be loaded once per K step"
  if state.get("UseF32XEmulation") or state.get("ReuseAcrossPersistent", 0):
    return "no F32X emulation or ReuseAcrossPersistent"
  # FlipNegate emits one main loop per wave coin, and the frame contract that orders a third LDS
  # buffer needs a single loop. An auto TDMPlusLdsBuf (-1) has already fallen back to two buffers.
  if state.get("WmmaHiPrec") == "FlipNegate" and state.get("TDMPlusLdsBuf", 0) == 1:
    return "no third LDS buffer (TDMPlusLdsBuf=1) with FlipNegate"
  # Wider wave tiles are validated for FP8 only: unscaled, or with MX block 32 on both sides.
  if max(state["MIWaveTile"]) > 16 and not (
      all(pt["DataType%s" % tc].isFloat8() for tc in ("A", "B"))
      and ((pt["MXBlockA"], pt["MXBlockB"]) == (0, 0)
           or ((pt["MXBlockA"], pt["MXBlockB"]) == (32, 32)
               and (pt["MXBlockFreeA"], pt["MXBlockFreeB"]) == (1, 1)))):
    return "MIWaveTile <= 16"
  return None


def _disableRuntimeStaggerU(state):
  state["StaggerU"] = 0
  state["StaggerUMapping"] = 0
  state["StaggerUStride"] = 0
  state["InternalSupportParams"]["SupportCustomStaggerU"] = False


def _checkScalarLoadB(state, isaInfoMap, printRejectionReason):
  """Validate ScalarLoadB; returns False if the solution was rejected."""
  depth = state["ScalarLoadB"]
  if not depth:
    state["ScalarLoadBPrefetch"] = 0
    return True
  pt = state["ProblemType"]
  def no(why):
    reject(state, printRejectionReason, "ScalarLoadB: " + why)
    return False
  if state["KernelLanguage"] != "Assembly" or state["EnableMatrixInstruction"]:
    return no("assembly source (non-matrix-instruction) kernels only")
  isa = tuple(state["ISA"])
  if not (isa[0] == 11 or isa[:2] == (12, 0)):
    return no("gfx11 and gfx120x only")
  isXF32 = "F32XdlMathOp" in pt and not pt["F32XdlMathOp"].isSingle()
  if not (pt["DataType"].isSingle() and pt["DataTypeB"].isSingle() and pt["ComputeDataType"].isSingle()) or isXF32:
    return no("f32 only")
  if pt["Sparse"] or pt["MXBlockA"] or pt["MXBlockB"] or pt["SwizzleTensorB"] or pt["NumIndicesSummation"] != 1:
    return no("unsupported problem type")
  if pt["UseInitialStridesAB"] or pt["MirrorDimsB"]:
    return no("B needs a unit leading stride and no mirrored dimensions")
  if state["SubGroup0"] % state["WavefrontSize"] != 0:
    return no("SubGroup0 (%u) must be a multiple of the wavefront size so B is uniform within a wave" % state["SubGroup0"])
  if not state["BufferLoad"] or state["LocalSplitU"] != 1 or state["InnerUnroll"] != 1:
    return no("requires BufferLoad, LocalSplitU=1 and InnerUnroll=1")
  if isPersistent(state):
    return no("no persistent kernels (the next tile's setup would read SGPRs the ring reuses)")
  if state["GlobalSplitU"] != 1:
    return no("requires GlobalSplitU=1 (the summation range of a workgroup must be contiguous)")
  if state["StaggerU"] != 0:
    return no("requires StaggerU=0")
  if state["PrefetchLocalRead"] != 1 or state["PrefetchGlobalRead"] not in (1, 2) or state["1LDSBuffer"]:
    return no("requires PrefetchLocalRead=1, PrefetchGlobalRead in (1,2) and two LDS buffers")
  if state["DirectToVgprA"] or state["DirectToVgprB"] or state["DirectToLdsA"] or state["DirectToLdsB"]:
    return no("no DirectToVgpr/DirectToLds")
  if state["OptNoLoadLoop"]:
    return no("requires OptNoLoadLoop=0")
  if state["SuppressNoLoadLoop"]:
    return no("requires SuppressNoLoadLoop=0 (the last block must not fetch B past the summation range)")
  if state["PrefetchGlobalRead"] == 2 and state["AssertSummationElementMultiple"] % (2 * state["DepthU"]) == 0:
    # that loop close tests the runtime StaggerU, whose SGPR the ring reuses
    return no("PrefetchGlobalRead=2 needs AssertSummationElementMultiple not a multiple of 2*DepthU")
  if not state["NoTailLoop"]:
    return no("no tail loop support: AssertSummationElementMultiple must be a multiple of DepthU")
  if state["AssertFree1ElementMultiple"] % state["MacroTile1"] != 0:
    return no("no partial tiles along B: AssertFree1ElementMultiple must be a multiple of MacroTile1")
  if state["DepthU"] % depth != 0:
    return no("must divide DepthU")
  chunk = scalarLoadBChunk(state)
  vwb = state["VectorWidthB"]
  if vwb & (vwb - 1) or state["ThreadTile1"] % vwb:
    return no("VectorWidthB must be a power of two that divides ThreadTile1")
  if depth % chunk != 0:
    return no("ring depth must be a multiple of the load chunk")
  if depth < 2 * chunk:
    return no("the ring must hold at least two load chunks")
  if depth * state["ThreadTile1"] > 32:
    # coarse bound: other SGPRs (e.g. scalar global-read offsets of A) can still exhaust the file
    return no("ring of %u SGPRs (ScalarLoadB * ThreadTile1) exceeds 32" % (depth * state["ThreadTile1"]))
  if state["ScalarLoadBPrefetch"]:
    cols = state["ThreadTile1"] // vwb if pt["TLUB"] else state["ThreadTile1"]
    if cols & (cols - 1) or cols > state["WavefrontSize"]:
      return no("ScalarLoadBPrefetch needs a power-of-two number of columns per wave")
    if state["PrefetchGlobalRead"] == 2 and not state["ScheduleGlobalRead"]:
      # the local-write waits assume the warming load is newer than the reads they wait for
      return no("ScalarLoadBPrefetch with PrefetchGlobalRead=2 needs ScheduleGlobalRead")
  # The stream of B is read in summation order, so the runtime StaggerU has to be off as well,
  # and so does a runtime GlobalSplitU: A would advance by GSU blocks and B by one.
  _disableRuntimeStaggerU(state)
  state["InternalSupportParams"]["SupportUserGSU"] = False
  return True


def _disableUnsupportedRuntimeStaggerU(state):
  # PAP+TDM StaggerU is not implemented (the staggered TDM descriptor isn't carried
  # across the PAP persistent-tile handoff), so force runtime StaggerU off.
  if state["PrefetchAcrossPersistent"] and state["TDMInst"] == 3:
    _disableRuntimeStaggerU(state)
  # Workgroup cluster: staggerU breaks cross-WG multicast, so force the runtime
  # StaggerU path off too (KernelWriter already gates staggerUCode off for clusters).
  if state.get("ClusterDim", [1, 1]) != [1, 1]:
    _disableRuntimeStaggerU(state)
  # ReuseAcrossPersistent holds A across every tile the persistent workgroup
  # visits, so the summation start has to be the same for all of them. Mappings 1
  # and 3 take it from wg1 and 4 moves it every tile, which leaves A at the fill
  # tile's offset while B is reloaded at the new one and the two are multiplied
  # across different K windows -- measured wrong on gfx1250. Compile-time StaggerU
  # is only half of it: the kernel reads its stagger from the runtime field alone
  # when SupportCustomStaggerU is set, so the whole path has to go.
  if state.get("ReuseAcrossPersistent", 0):
    _disableRuntimeStaggerU(state)


def _supportStreamKPerTileExtraIters(state):
  """Whether this solution's asm claims the Stream-K per-tile extra-iters capability.

  Newly generated SK3 / SK5 kernels emit both K-split mappings and honor bit 29
  of MagicShiftItersPerTile as the runtime USO selector. SK4, SK0, and
  handwritten custom kernels do not. Detection goes through
  ``isCustomKernelConfig`` because GFA dropped the flat ``CustomKernelName``
  key from defaultSolution; indexing it here KeyErrors on ordinary GFA states.
  """
  return isStreamK(state) and not hasDynamicAssignment(state) and not isCustomKernelConfig(state)


def _supportStreamKArrivalFixup(state, hasSAtomic):
  """SupportStreamKArrivalFixup: generated StreamK kernels whose dynamic path
  uses the arrival fixup (usesStreamKArrivalFixup)."""
  return bool(isStreamK(state) and hasDynamicPath(state)
              and not isCustomKernelConfig(state)
              and usesStreamKArrivalFixup(state.get("DebugStreamK", 0), hasSAtomic,
                                          _prefetchAcrossPersistentEnabled(state)))


def _prefetchAcrossPersistentEnabled(state):
  """PersistentLoop.isPrefetchAcrossPersistentEnabled, for states loaded without
  the derived key too."""
  return bool(state.get("_PrefetchAcrossPersistentEnabled",
                        state.get("PrefetchAcrossPersistent", 0)))


def _supportStreamKDynamicUnevenParts(state):
  """SupportStreamKDynamicUnevenParts: generated StreamK kernels with a dynamic
  path, all of which decode uneven parts (StreamK.dynamicPartRange)."""
  return bool(isStreamK(state) and hasDynamicPath(state) and not isCustomKernelConfig(state))


def _supportStreamKDynamicParallel(state):
  """SupportStreamKDynamicParallel: generated StreamK Hybrid kernels where
  usesStreamKDynamicParallel holds."""
  return bool(isStreamK(state) and hasHybridAssignment(state)
              and not isCustomKernelConfig(state)
              and usesStreamKDynamicParallel(state.get("DebugStreamK", 0),
                                             state.get("StreamKAtomic", 0),
                                             _prefetchAcrossPersistentEnabled(state)))


def _supportOccupancyProbe(state):
  """Whether this solution's asm takes the ProbeAddr/ProbeEpoch/ProbeGrid tail args.

  Opt-in at build time (EmitOccupancyProbe); generated non-grouped StreamK kernels
  with hybrid work assignment on gfx95x only, the arch the slot layout (SH == 0,
  SE < 4, XCC < 8) is verified on.
  """
  return bool(globalParameters.get("EmitOccupancyProbe", False)) \
      and tuple(state["ISA"])[:2] == (9, 5) \
      and hasHybridAssignment(state) \
      and not state["ProblemType"]["GroupedGemm"] \
      and not isCustomKernelConfig(state)


def _supportPureGemmArgBit(state):
  """Whether the host may set the pure-gemm bit (kernarg dword 0 bit 29) for this solution.

  A state-level superset of KernelWriterAssembly.pureGemmArgBitEnabled: non-persistent
  CompactLoopStore kernels whose only epilogue features are bias, scaleAlphaVec and a
  runtime activation. A kernel without the codegen ignores the bit: it sits in the gemm
  count, which only grouped gemm reads, and the host sets it only for single calls.
  """
  pt = state["ProblemType"]
  if state["KernelLanguage"] != "Assembly" or isCustomKernelConfig(state):
    return False
  if not state["CompactLoopStore"] or isPersistent(state) or state["GlobalSplitU"] == 0:
    return False
  if not state["InternalSupportParams"].get("UseUniversalArgs", True):
    return False
  if state.get("UseSubtileImpl") or state.get("PostLoopStoreInNll") or state["StoreRemapVectorWidth"]:
    return False
  if state["AdaptiveGemmGSUA"] or state.get("_GlobalAccumulation") == "MultipleBufferSingleKernel":
    return False
  if any(pt[k] for k in ("Gradient", "UseE", "UseScaleAB", "UseScaleCD", "OutputAmaxD", "Sparse")) \
      or pt.get("UseGateResidual") or pt.get("OutputPeerD"):
    return False
  activation = pt["ActivationType"].value
  if activation not in ("none", "all", "hipblaslt_all"):
    return False
  if pt["UseScaleAlphaVec"] and scaleAlphaSupportsDeviceScalar(pt["UseScaleAlphaVec"]):
    return False
  if pt["UseBias"] == 3 or (pt["UseScaleAlphaVec"] and scaleAlphaVectorMode(pt["UseScaleAlphaVec"]) == 3):
    return False
  return bool(pt["UseBias"] or pt["UseScaleAlphaVec"] or (activation != "none" and state["ActivationFused"]))


def _supportGroupedNativeArgs(state):
  """Whether this grouped kernel can read the native argument block
  (Common/GroupedNativeArgs.py).

  The native path runs on the wave search, so it keeps the limits of
  groupedGemmWaveSearchSupported in KernelWriterAssembly. The block replaces the
  record head, which the kernel must then read with the KernArgsVersion 3 layout,
  one-dword alpha and beta, and two strides per tensor. Kernels that load scalar
  scale pointers with the record head (preloadScaleA/B in KernelWriter) are left
  out: those loads do not read the record tail. So are kernels with a gate, a peer
  D or an amax output, whose arguments are not in the record: the kernel reads them
  from the regular arguments, which the block overwrites. And so are kernels with a
  bias or scale alpha vector along both M and N (mode 3), whose record also holds
  factorDim, so it no longer has the layout hipBLASLt writes.
  """
  pt = state["ProblemType"]
  mt0, mt1 = state["MacroTile0"], state["MacroTile1"]
  gsuOn = state["GlobalSplitU"] > 0 or state["GlobalSplitU"] == -1
  gsuPerGemmCode = gsuOn and (state["_GlobalAccumulation"] == "MultipleBufferSingleKernel"
                              or state["AdaptiveGemmGSUA"] == 1)
  preloadScale = pt["UseScaleAB"] == "Scalar" and \
      (pt["DataTypeA"].numRegisters() > pt["MacDataTypeA"].numRegisters()
       or pt["DataTypeB"].numRegisters() > pt["MacDataTypeB"].numRegisters())
  return bool(pt["GroupedGemm"] and pt["SupportUserArgs"]) \
      and tuple(state["ISA"]) in ((9, 4, 2), (9, 5, 0)) \
      and state["WavefrontSize"] == 64 \
      and mt0 & (mt0 - 1) == 0 and mt1 & (mt1 - 1) == 0 \
      and not gsuPerGemmCode \
      and state["InternalSupportParams"]["KernArgsVersion"] >= 3 \
      and not isPersistent(state) \
      and not clusterEnabled(state["ClusterDim"]) \
      and not isCustomKernelConfig(state) \
      and pt["ComputeDataType"].isSingle() \
      and pt["NumIndicesC"] == 3 \
      and len(pt["IndexAssignmentsA"]) == 3 and len(pt["IndexAssignmentsB"]) == 3 \
      and not pt["UseInitialStridesAB"] and not pt["UseInitialStridesCD"] \
      and not pt["Sparse"] and not pt["StochasticRounding"] and not isFusedA2A(pt) \
      and not pt.get("UseGateResidual") and not pt.get("OutputPeerD") and not pt["OutputAmaxD"] \
      and pt["UseBias"] != 3 and scaleAlphaVectorMode(pt["UseScaleAlphaVec"]) != 3 \
      and not preloadScale \
      and bool(pt["MXBlockA"]) == bool(pt["MXBlockB"])


def _validateStreamKForceDPOnly(state, printRejectionReason):
  """Legacy validation entry point retained for downstream callers."""
  try:
    normalize_execution_policy(state)
    return True
  except ValueError as error:
    reject(state, printRejectionReason, str(error))
    return False


def _validateStreamKClusterShape(cs, ck):
  """Shape check for a StreamK cluster [Cs, Ck].

  Cs and Ck must each be powers of two and the total cluster C = Cs*Ck must lie
  in the hardware-supported [2, 16] range. The mask bit-math assumes powers of
  two, so a non-pow2 factoring is rejected. A 1-D [Cs, 1] cluster is the Ck == 1
  case of the same check.
  """
  return isPow2(cs) and isPow2(ck) and 2 <= cs * ck <= 16


def _validateStreamKMulticast(state, printRejectionReason, isaInfoMap):
  """Validate persistent spatial TDM multicast on gfx1250.

  M-adjacent peers share B and N-adjacent peers share A over the same K
  interval. DataParallel assigns complete blocks; StreamK splits
  block K ranges between logical cluster workers. Boundary peers retain their
  phantom identity, participate in loads, and suppress every completion path.
  """
  if isStreamKSpatialCluster(state):
    constraints = (
        (not state.get("PrefetchAcrossPersistent", 0), "PrefetchAcrossPersistent=0"),
        (state.get("PrefetchGlobalRead", 1) in (1, 2) or state.get("UseSubtileImpl", False),
         "PrefetchGlobalRead in (1,2) without UseSubtileImpl"),
        (not state.get("ProblemType", {}).get("OutputAmaxD", False), "OutputAmaxD=False"),
        (not (state.get("ProblemType", {}).get("Gradient", False)
              and state.get("ProblemType", {}).get("UseBias", False)), "no bias-gradient reduction"),
        (not state.get("DebugStreamK", 0), "DebugStreamK=0"),
    )
    for supported, requirement in constraints:
      if not supported:
        reject(state, printRejectionReason, "StreamK spatial clustering requires " + requirement)
        return False
  if not streamKCluster(state):
    return True

  # Cluster peers must advance together through the static grid's tile blocks.
  if not hasStaticAssignment(state):
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires WorkAssignment=StaticGrid")
    return False

  # The atomic path skips the workspace/tile DP structure the cooperative loads
  # rely on.
  if state["StreamKAtomic"]:
    reject(state, printRejectionReason,
           "Persistent spatial clustering is not supported with StreamKAtomic")
    return False

  # StreamKXCCMapping remap is bypassed under clustering and XCC=3 overflows the
  # SGPR budget alongside the cluster coords; require the default (no remap).
  if state["PersistentXCCMapping"] != 0:
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires PersistentXCCMapping=0 (WGM/XCC remap is bypassed under clustering)")
    return False

  # The cluster-block walk fixes each peer's tile from its hardware position; a
  # space-filling remap would separate the multicast partners.
  if state.get("SpaceFillingAlgo"):
    reject(state, printRejectionReason,
           "Persistent spatial clustering does not support SpaceFillingAlgo")
    return False

  # The ReuseAcrossPersistent reuse copy issues B loads with no cluster wait ahead
  # of them, so a peer could multicast into LDS its partner is still reading.
  if state.get("ReuseAcrossPersistent", 0):
    reject(state, printRejectionReason,
           "Persistent spatial clustering does not support ReuseAcrossPersistent")
    return False

  # Cluster shape: Cs = ClusterDim[0] M-axis peers sharing B, Ck = ClusterDim[1]
  # N-axis peers sharing A. Ck == 1 (the 1-D [Cs, 1] cluster) is the degenerate
  # case where A has no peers, so one shape check covers both.
  clusterDim = state["ClusterDim"]
  if not _validateStreamKClusterShape(clusterDim[0], clusterDim[1]):
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires Cs=ClusterDim[0] and "
           "Ck=ClusterDim[1] each a power of two with C=Cs*Ck in [2, 16] "
           "(got %s)" % clusterDim)
    return False

  # gfx1250 and gfx1251 with TDM multicast loads (multicast is a TDM feature).
  isa = tuple(state["ISA"])
  if isa not in ((12, 5, 0), (12, 5, 1)):
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires gfx1250 ISA (12, 5, 0) or gfx1251 ISA (12, 5, 1)")
    return False
  if not isaInfoMap[isa].asmCaps.get("HasTDM", False):
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires asmCap HasTDM")
    return False
  # The cluster-scope barrier handshake that keeps the C multicast peers in
  # lockstep around each tensor_load_to_lds needs the HasClusterBarrier asm cap.
  if not isaInfoMap[isa].asmCaps.get("HasClusterBarrier", False):
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires asmCap HasClusterBarrier (cluster-scope "
           "barrier handshake around the multicast loads)")
    return False
  # ClusterLoadTDM (the component that emits/applies the multicast masks) matches
  # only TDMInst == 3, so TDMInst in {1, 2} would produce no multicast component
  # and silently drop the masks. Require TDMInst == 3.
  if state["TDMInst"] != 3:
    reject(state, printRejectionReason,
           "Persistent spatial clustering requires TDMInst == 3 (TDM multicast loads on A and B)")
    return False

  return True


# _getExpectedTypes / _expectedParamTypes / _skipTypeCheck were moved into
# tensilelite/Common/ValidParameters.py to keep the registry and its derived
# type map co-located (and to keep the Common -> Solution import direction).
# They are re-imported above and re-exported here for the existing test
# module (tensilelite/Tests/unit/test_validateParameterTypes.py) that imports
# them from Solution.

_cacheHintTensors = ("A", "B", "C", "D", "E", "Gate", "MXSA", "MXSB", "WS", "Metadata")
_cacheHintLoadTensors = ("A", "B", "C", "E", "Gate", "MXSA", "MXSB", "WS", "Metadata")

# Module-level collector that accumulates type mismatches across all Solution
# instances during a build.  Key is (param_name, actual_type_name,
# expected_type_str); value is a dict with 'count', 'values' (set of unique
# repr(value)), and 'files' (set of source file paths).
_typeMismatchCollector = {}


def resetTypeMismatchCollector():
  """Clear the module-level type mismatch collector.

  Call this before a new build pass or in test setUp to ensure a clean
  slate.  Safe to call even when the collector is already empty.

  Uses dict.clear() so that any existing references to
  ``_typeMismatchCollector`` (e.g. in tests) see the same empty dict.
  """
  _typeMismatchCollector.clear()


def getTypeMismatchCollector():
  """Return a copy of the current collector state.

  Used by worker processes to return their collected mismatch data to the
  main process after parallel YAML parsing.
  """
  return {k: {"count": v["count"], "values": set(v["values"]), "files": set(v["files"])}
          for k, v in _typeMismatchCollector.items()}


def mergeTypeMismatchCollector(data):
  """Merge mismatch data returned from a worker process into the main collector.

  Args:
      data: A dict in the same format as ``_typeMismatchCollector``, as
            returned by ``getTypeMismatchCollector()`` in a worker process.
  """
  for key, entry in data.items():
    if key not in _typeMismatchCollector:
      _typeMismatchCollector[key] = {"count": 0, "values": set(), "files": set()}
    _typeMismatchCollector[key]["count"] += entry["count"]
    _typeMismatchCollector[key]["values"] |= entry["values"]
    _typeMismatchCollector[key]["files"] |= entry["files"]


def mergeMismatchRecords(records):
  """Fold a list of mismatch records into the module-level collector.

  This is the single place that knows the collector's internal dict
  shape. Each record is a ``(collectorKey, valueRepr, srcFile)`` tuple as
  returned by :func:`validateParameterTypes`, where ``collectorKey`` is
  ``(param_name, actual_type_name, expected_type_str)``.

  The records are an in-process return value; this merge populates the
  same module-level ``_typeMismatchCollector`` that
  ``getTypeMismatchCollector`` snapshots across the joblib worker
  boundary, so the cross-process transport is unchanged.

  Args:
      records: list of ``(collectorKey, valueRepr, srcFile)`` tuples.
  """
  for collectorKey, valueRepr, srcFile in records:
    if collectorKey not in _typeMismatchCollector:
      _typeMismatchCollector[collectorKey] = {
        "count": 0,
        "values": set(),
        "files": set(),
      }
    entry = _typeMismatchCollector[collectorKey]
    entry["count"] += 1
    entry["values"].add(valueRepr)
    if srcFile:
      entry["files"].add(srcFile)


def validateParameterTypes(state, srcFile=""):
  """Validate that every solution parameter has the correct Python type.

  Compares each value in *state* against the types implied by
  ``validParameters``.  A ``bool`` where ``int`` is expected (or vice
  versa) is the most common error -- YAML ``false``/``true`` vs ``0``/``1``
  are different Python types and produce different msgpack wire types,
  which causes ``std::bad_cast`` at C++ deserialization time.

  Instead of raising on the first mismatch, the function builds and
  returns a list of mismatch records (one per offending key) without
  touching module-level state. A record is a
  ``(collectorKey, valueRepr, srcFile)`` tuple, where ``collectorKey`` is
  ``(param_name, actual_type_name, expected_type_str)``. Returning ``[]``
  means the state is clean. Callers fold the records into the warn-only
  collector via :func:`mergeMismatchRecords`.

  Args:
      state: The solution state dict (parameter name -> value).
      srcFile: The YAML source file path, included in warning messages.

  Returns:
      list: mismatch records, empty if every parameter is well-typed.
  """
  records = []
  for key, value in state.items():
    if key not in _expectedParamTypes or key in _skipTypeCheck:
      continue
    expectedTypes = _expectedParamTypes[key]
    actualType = type(value)
    # Use type() not isinstance() so that bool and int are distinguished
    if actualType not in expectedTypes:
      expectedStr = " or ".join(sorted(t.__name__ for t in expectedTypes))
      collectorKey = (key, actualType.__name__, expectedStr)
      records.append((collectorKey, repr(value), srcFile))
  return records


def raiseIfTypeMismatches() -> None:
  """Raise when collected type mismatches exist.

  The library-logic loading path intentionally collects mismatches from every
  parsed file before reporting. This checker preserves that aggregate behavior
  but makes the final create-library gate fatal.
  """
  if not _typeMismatchCollector:
    return

  totalCount = sum(e["count"] for e in _typeMismatchCollector.values())
  allFiles = set()
  for e in _typeMismatchCollector.values():
    allFiles |= e["files"]

  lines = []
  lines.append("===========================================================")
  lines.append(
    f"ERROR: YAML parameter type mismatches detected "
    f"({totalCount} total across {len(allFiles)} files):"
  )
  lines.append("===========================================================")

  # Sort by parameter name for stable output
  for (paramName, actualType, expectedStr), entry in sorted(
    _typeMismatchCollector.items(), key=lambda kv: kv[0][0]
  ):
    valuesStr = ", ".join(sorted(entry["values"]))
    lines.append(
      f"  {paramName}: found {actualType} in {entry['count']} solutions "
      f"(values: {valuesStr}) - expected {expectedStr}"
    )

  lines.append("-----------------------------------------------------------")
  lines.append("  This will cause std::bad_cast at runtime because msgpack")
  lines.append("  serializes bool and int as different wire types.")
  lines.append("  Fix these type mismatches before building.")
  lines.append("===========================================================")

  raise ConfigTypeError("\n".join(lines))


class Fbs(Enum):
  Free=0     # Expect to be free dimension
  Batch=1    # Expect to be batch dimension
  Sum=2      # Expect to be summation dimension

################################################################################
# Factor Type
################################################################################
class FactorDimArgs:

  ########################################
  def __init__(self, problemType, config):
    self.factorDims = []
    self.totalProblemSizes = 0
    if problemType["UseScaleAlphaVec"] or problemType["UseBias"]:
      for fdim in config:
        dim = int(fdim)
        if dim not in [0, 1]:
          printWarning("Factor Dim: must be 0 or 1, current is %s."%(dim))
        self.factorDims.append(dim)
      self.totalProblemSizes = len(self.factorDims)

  def __str__(self):
    s = "FactorDimArgs\n"
    return s

class NullTypeArg:
  """A TypeArgs entry of none: the client runs the problem with a null pointer for that tensor."""
  value = "none"

  def toName(self):
    return "None"

  def __str__(self):
    return self.value

  __repr__ = __str__

def isNullTypeArg(value):
  return isinstance(value, NullTypeArg) or (isinstance(value, str) and value.lower() == "none")

class BiasTypeArgs:

  ########################################
  def __init__(self, problemType, config):
    self.biasTypes = []
    self.totalProblemSizes = 0
    if problemType["UseBias"]:
      for btype in config:
        if isNullTypeArg(btype):
          self.biasTypes.append(NullTypeArg())
          continue
        datatype = DataType(btype)
        if datatype not in problemType["BiasDataTypeList"]:
          printWarning("Datatype: %s not support in this kernel (%s)"%(datatype, str(problemType["BiasDataTypeList"])))
        self.biasTypes.append(datatype)

      if not self.biasTypes:
        printExit("Must provide a bias type in benchmark parameters if UseBias is set to True.")

      self.totalProblemSizes = len(self.biasTypes)

  def __str__(self):
    s = "BiasTypesArgs\n"
    return s

class ScaleAlphaVecTypeArgs:

  ########################################
  def __init__(self, problemType, config):
    self.scaleAlphaVecTypes = []
    self.totalProblemSizes = 0
    if problemType["UseScaleAlphaVec"]:
      for stype in config:
        if isNullTypeArg(stype):
          self.scaleAlphaVecTypes.append(NullTypeArg())
          continue
        datatype = DataType(stype)
        if datatype != problemType["ComputeDataType"]:
          printExit("ScaleAlphaVecTypeArgs: %s is not the compute data type %s; use it or none."
                    % (datatype, problemType["ComputeDataType"]))
        self.scaleAlphaVecTypes.append(datatype)

      self.totalProblemSizes = len(self.scaleAlphaVecTypes)

  def __str__(self):
    s = "ScaleAlphaVecTypeArgs\n"
    return s

class GateTypeArgs:

  ########################################
  def __init__(self, problemType, config):
    self.gateTypes = []
    self.totalProblemSizes = 0
    if problemType["UseGateResidual"]:
      for btype in config:
        datatype = DataType(btype)
        if datatype not in problemType["GateResidualDataTypeList"]:
          printWarning("Datatype: %s not support in this kernel (%s)"%(datatype, str(problemType["GateResidualDataTypeList"])))
        self.gateTypes.append(datatype)

      if not self.gateTypes:
        printExit("Must provide a gate type in benchmark parameters if UseGateResidual is set to True.")

      self.totalProblemSizes = len(self.gateTypes)

  def __str__(self):
    s = "GateTypesArgs\n"
    return s
################################################################################
# Activation
################################################################################

class activationSetting:
  def __init__(self):
    self.activationEnum = ""
class ActivationArgs:

  ########################################
  def __init__(self, problemType, config):
    self.settingList = []
    self.totalProblemSizes = 0
    if problemType["ActivationType"] == 'none':
      return
    if config:
      for settings in config:
        actSetting = activationSetting()
        for dictionary in settings:
          for sizeTypeKey in dictionary:
            if sizeTypeKey == "Enum":
              actSetting.activationEnum = ActivationType(dictionary[sizeTypeKey])
        if problemType["ActivationType"] in ['all', 'hipblaslt_all']:
          if (not actSetting.activationEnum):
            printExit("Must provide an activation enum if Activation is set to True.")
        else:
          actSetting.activationEnum = problemType["ActivationType"]
        self.settingList.append(actSetting)
        self.totalProblemSizes += 1
    if (problemType["ActivationType"] == 'all') and (not self.settingList):
        printExit("Must provide an activation enum in benchmark parameters if Activation is set to True.")
  def __str__(self):
    s = "ActivationArgs\n"
    return s

# kds is class Solution or class Kernel
# All free dims are packed
def isPackedIndex(ks, index):
  problemType = ks["ProblemType"]
  return index in problemType["IndicesFree"]

def isExtractableIndex(ks, index, tc='x'):
  xA = index in ks['PackedC0IndicesX'][:-1]
  xB = index in ks['PackedC1IndicesX'][:-1]
  if tc=='A':
    return xA
  elif tc=='B':
    return xB
  else:
    return xA or xB

################################################################################
# Solution
################################################################################
_stinkyTuneAnnounced = set()  # print the StinkyTofuParameters notice once per distinct value

def _usesFp8LdsConfig(dtype, state):
    """True when the LDS pad / block config of an 8-bit tensor follows the fp8 rules.

    Sparse int8 kernels read LDS through the same LDS-transpose and TDM path as
    fp8, so they share its pad and block sizes. Dense int8 keeps its existing
    path: this module is shared with hipBLASLt, whose int8 kernels must not move.
    """
    return dtype.is8bitFloat() or (bool(state["ProblemType"]["Sparse"]) and dtype.isInt8())


def subtileNumSubIterK(state, dualPeriodMXFP8: bool) -> int:
    """MFMA-K steps one subtile K unit spans, for the geometry the kernel picks.

    DepthU is shared between the operands, so the unit is whichever of them
    asks for more. NN and TT mix layouts, so answering for A alone under-sizes
    it on NN, where A is TLU=1 and asks for 1 while the row-major B needs 2.

    ``dualPeriodMXFP8`` is passed rather than read from the state because it is
    resolved twice: provisionally before MXScaleFormat is known, then again in
    depthUIteration. Callers pass whichever value is authoritative for them.
    """
    def forTensor(tc):
        if state["ProblemType"][f"MXBlock{tc}"] and not dualPeriodMXFP8:
            return 2  # a scale local read covers 2 scale MMA tiles in K
        if state["ProblemType"][f"TLU{tc}"]:
            return 1  # one MFMA-K per DU iteration
        return 1 if state["ProblemType"][f"DataType{tc}"].is8bitFloat() else 2
    return max(forTensor('A'), forTensor('B'))


def _defaultVectorWidth(regPerElem):
  """Starting auto VectorWidth: elements per dword, halved to a power of two.

  F6/BF6 pack 21 elements per dword (4 // 0.1875), and halving from 21 gives
  10 and 5, which are not powers of two. Skipping those keeps every
  power-of-two width the old search could reach (F6 still lands on 2), so only
  the other choices change.
  """
  vw = max(1, int(4 // regPerElem))
  while vw & (vw - 1):
    vw //= 2
  return vw


def _resolveStoreRemapVectorWidth(state):
  """Resolve the requested width without changing the solution state."""
  width = state["StoreRemapVectorWidth"]
  if width != -1:
    return width

  pt = state["ProblemType"]
  destBytes = pt["DestDataType"].numBytes()
  # Default to ds_read_b64 in store remap to avoid bank conflicts.
  defaultRemap = max(8 // int(destBytes), state["MacroTile0"] // state["WavefrontSize"])
  if state["EnableMatrixInstruction"]:
    ldsRemapPad = max(defaultRemap, state["MIOutputVectorWidth"])
    ldsNumElementsRemapC = (state["MacroTile0"] + ldsRemapPad) * state["MatrixInstN"] * state["MIWaveGroup"][1]
    computeBytes = int(pt["ComputeDataType"].numBytes())
    # Account for both the GlobalAccumulation and non-GlobalAccumulation cases.
    ldsSize = max(ldsNumElementsRemapC, ldsNumElementsRemapC * (computeBytes / destBytes)) * destBytes
    if (not math.log(state["MacroTile0"], 2).is_integer()
        or ldsSize > state["MaxLDS"]
        or state["SourceSwap"]
        or ((state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1)
            and state["_GlobalAccumulation"] != "MultipleBuffer")
        or (state["MatrixInstBN"] > 1 and state["MatrixInstN"] == 4)):
      return 0
  return defaultRemap


def tailFoldMixedSets(state):
  """TDMFuse 1-3 with MX scales seat a scale on a data tensor's descriptor set. Each wave carries one member,
  so tail folding shrinks that member's own K field by its own step (KernelWriterAssembly.tailFoldMixedSet)."""
  pt = state["ProblemType"]
  return bool(pt["MXBlockA"] or pt["MXBlockB"]) and tdmWaveSeparated(state) \
    and (tdmSharedScaleSetActive(state) or tdmFusePaired(state))


def snllBoundsLastTrip(state):
  """The body kills its own past-K load on the last trip: HalfPLR's shape, or the loop model's
  carrying ring -- the same ring that forced SuppressNoLoadLoop."""
  if state.get("UseLoopModel", False):
    return state.get("_LoopModelRingCopies", 1) > 1
  return bool(state["_HalfPLR"])


def tailFoldable(state):
  """Tail folding (fixed at codegen) is possible for this kernel; see Solution's tail folding block."""
  du = state["DepthU"]
  pt = state["ProblemType"]
  isMX = bool(pt["MXBlockA"] or pt["MXBlockB"])
  mixedSets = tailFoldMixedSets(state)
  elemBytes = {pt["DataType%s" % tc].numBytes() for tc in ("A", "B")}
  unsupported = (
    state["NoTailLoop"]                                        # no K tail to fold
    or not (state["enableTDMA"] and state["enableTDMB"])       # the K dim lives in the TDM descriptor
    or state["PrefetchGlobalRead"] not in (1, 2)
    # PGR1 without a NoLoadLoop and without a last-trip TDM disable loads one k-tile past K (its TDM
    # kernel does not assemble on develop either: the last-iteration SrdA/SrdB limit write)
    or (state["SuppressNoLoadLoop"] and not snllBoundsLastTrip(state))
    or du & (du - 1) != 0
    # one wave holds one descriptor per tensor (MX scales fold on the wave-separated sets only)
    or (not tdmWaveSeparated(state) and (state.get("NumWaves", 1) != 1 or isMX))
    # separate A/B sets step by their own increments: every-wave pairs (TDMFuse 1-3 without MX), mixed sets
    or (tdmSeparateABDescriptors(state) and not mixedSets and not tdmPairOnEveryWave(state, "A", "B"))
    # every live member keeps K in one descriptor field (a dim1 K is not tracked in TDMIterateMode)
    or any(tdmTailFoldKDimField(state, tc) is None for tc in ("A", "B") + tdmLiveScales(state))
    or (isMX and (state.get("MXLoadInst") != "TDM"             # the scale K dim lives in its TDM descriptor
                  or (tdmScaleSharesDataSet(state) and not mixedSets)))
    or state["ProblemType"]["Sparse"]
    or state.get("TDMSplit", 0)
    or state["DirectToVgprA"] or state["DirectToVgprB"]
    or state.get("UseSubtileImpl", False)
    or not state["BufferLoad"]                                 # global read increments in VGPRs
    or pt["SwizzleTensorA"] or pt["SwizzleTensorB"]
    or pt["UseInitialStridesAB"]                               # runtime (non-unit) K stride
    # K in dim0 (K-contiguous) or dim1 (NN / NT / TT), unmirrored
    or any(pt["IndexAssignments%s" % tc][1 if pt["TLU%s" % tc] else 0] != pt["IndexUnroll"]
           or pt["IndexUnroll"] in pt["MirrorDims%s" % tc] for tc in ("A", "B"))
    # K dim units of a power-of-2 size: bytes for <= 1-byte types (F8/F6/F4), elements otherwise
    or any(b > 1 and b not in (2, 4, 8, 16) for b in elemBytes))
  return not unsupported


def loopModelCarriesFoldedKRegionWalk(state):
  """The loop model can move the folded K extent with its TDM region walk, so folding is emittable.

  `tailFoldable` already excludes the scalar `TDMSplit`, but a per-operand `TDMSplitA/B` on the
  reduction axis still walks storage regions ALONG K, and the walk moves the extent by the
  region's step in BYTES (`Components/LoopModel/TdmRegion._tailFoldRegionKDim`).  A K dim counted
  in dim1 rows (NN / NT / TT) has no byte step, and nothing else measures that walk, so such a
  kernel keeps its tail loop rather than read a full region past K on the last k-tile.  Only the
  loop model walks the regions itself; the scaffold's own walk is inside `globalReadDo`.

  The walk belongs to the descriptor SET, not to the operand: one member's DU split steps the one
  shared base, so a row-counted member of that set is unservable even when it is not the member
  the walk is issued through.  An MT split walks the free axis and moves no K at all.

  The walk also needs a step it can name.  `KernelWriterAssembly.tailFoldStepShift` turns ONE
  per-wave address increment into the K step of whichever tensor that wave carries, which asks the
  pair to be wave-separated; an every-wave pair (TDMFuse 1-3 without MX) advances each tensor on
  its own set, and there is no single increment to shift.  Folding is a derived capability, so a
  kernel that cannot carry the walk keeps its tail loop instead of failing to emit.
  """
  if not state.get("UseLoopModel", False):
    return True
  duSplit = False
  for tc in ("A", "B"):
    members = tdmSetGroup(state, tc) or (tc,)
    walks = any(TDMSplit.split_of(state, m)[1] == TDMSplit.AXIS_DU for m in members)
    duSplit = duSplit or walks
    if walks and tdmTailFoldKDimInRows(state, tc):
      return False
  return not (duSplit and tdmPairOnEveryWave(state, "A", "B"))


def deriveLoopModelParameters(state, printRejectionReason, isaInfoMap, dcpAutoSkip):
  """HalfPLR dials, the PGR pair, the loop order, and the stated VG/VA gate.

  Returns True when derivation must stop. The UseLoopModel gates that read
  problem-independent fields run later, from assignProblemIndependentDerivedParameters,
  because those fields do not exist yet here.
  """
  # Below the dispatcher above, so this runs once per attempt, on pristine input.
  # Legacy HalfPLR is hand-emitted: the read split, the three register groups, its own tail
  # fixup. UseLoopModel derives the same shape from the dials, so `_HalfPLR` -- what the
  # emitter branches on -- is 0 there. `HalfPLR` keeps the request, and so does the name.
  if Solution.halfPlrLoopModelDials(state, printRejectionReason):
    return True
  state["_HalfPLR"] = 0 if state.get("UseLoopModel", False) else int(state["HalfPLR"])

  isa = tuple(state["ISA"])

  if state["WavefrontSize"] == -1:
    state["WavefrontSize"] = 32 if isaInfoMap[isa].archCaps["HasWave32"] else 64

  if state["MaxLDS"] == -1:
    state["MaxLDS"] = isaInfoMap[isa].archCaps["DeviceLDS"]

  lowpComplexReject = _lowPrecisionComplexUnsupportedReason(state)
  if lowpComplexReject:
    reject(state, printRejectionReason, lowpComplexReject)
    return True
  if state["ProblemType"]["DataType"].isLowPrecisionComplex():
    # Otherwise a nominal GSU=1 solution can still accept a larger runtime
    # user GSU and enter an untested reduction/conversion path.
    state["InternalSupportParams"]["SupportUserGSU"] = False

  # NOTE: This entry should instead should already be set on the solution within the logic
  # files. This code will be removed once all logic files are updated to contain both
  # the keys "EnableF32XdlMathOp" and "F32XdlMathOp".
  state["EnableF32XdlMathOp"] = False
  state["UseF32XEmulation"] = False # enable emulation for missing hardware support
  #ignore the F32 xDL MathOp by default.
  #enable F32 xDL MathOp only when the input type is f32.
  if "F32XdlMathOp" in state["ProblemType"] \
     and (not state["ProblemType"]["F32XdlMathOp"].isSingle()) \
     and (state["ProblemType"]["DataType"].isSingle()):
    state["EnableF32XdlMathOp"] = True
    if isaInfoMap[isa].archCaps["HasF32XEmulation"]:
      state["UseF32XEmulation"] = True


  # initial info to be exported for solution prediction
  state["CUOccupancy"]            = Solution._declaredCustomKernelOccupancy(state)
  state["MathClocksUnrolledLoop"] = 0

  # Pin PrefetchGlobalReadA/B before later rules read the scalar loop depth.
  dcpSpecialReject = resolvePrefetchGlobalReadSpecialValues(state, dcpAutoSkip)
  if dcpSpecialReject:
    reject(state, printRejectionReason, dcpSpecialReject)
    return True
  dcpSetPerTensor, dcpPgrA, dcpPgrB = pgrLevelsForTensors(state)
  # Equal (k,k) degenerates to scalar PrefetchGlobalRead=k.
  if equalPairDegeneratesToScalar(state):
    printWarning(
      "PrefetchGlobalReadA/B: equal pair (%u, %u) is legacy PrefetchGlobalRead=%u; "
      "dropping both keys%s."
      % (dcpPgrA, dcpPgrB, dcpPgrA,
         "" if state["PrefetchGlobalRead"] == dcpPgrA else
         " (ignoring PrefetchGlobalRead=%u)" % state["PrefetchGlobalRead"]))
    for dcpKey in ("PrefetchGlobalReadA", "PrefetchGlobalReadB"):
      if dcpKey in state:
        del state[dcpKey]
    state["PrefetchGlobalRead"] = dcpPgrA
    dcpSetPerTensor = False
    if dcpPgrA == 1:
      # Do not warn for every bare PrefetchGlobalRead=1 solution.
      printWarning(
        "PrefetchGlobalReadA/B: PrefetchGlobalRead=1 may overwrite LDS data still "
        "being read from K >= 2*DepthU.")
  if dcpSetPerTensor:
    dcpPinned = min(max(dcpPgrA, dcpPgrB),
                    min(ldsBlocksForPgrLevel(dcpPgrA), ldsBlocksForPgrLevel(dcpPgrB)))
    if state["PrefetchGlobalRead"] != dcpPinned:
      printWarning(
        "PrefetchGlobalReadA/B: ignoring PrefetchGlobalRead=%u; pair (%u, %u) pins scalar %u."
        % (state["PrefetchGlobalRead"], dcpPgrA, dcpPgrB, dcpPinned))
    state["PrefetchGlobalRead"] = dcpPinned

  try:
    Solution.assignLoopModelOrder(state, Order.calculate(state))
  except (RuntimeError, ValueError) as error:
    reject(state, printRejectionReason, str(error))
    return True

  # HalfPLR says "half a prefetch unit per buffer", which counts buffers against the unit the
  # OUTERMOST tile axis cuts. An all-inner operand has no axis outside that one, so it reloads
  # every trip and its ring is `U + P/2` -- a count HalfPLR cannot spell. Say so instead of
  # writing VgprAlloc = PLR + 1, which is the wrong ring for it.
  allInner = Order.allInnerOperand(state["WmmaInnerOrder"])
  spelled = int(state.get("_HalfPLRSpelled", state["HalfPLR"]))
  if allInner and spelled & (0x01 if allInner == "A" else 0x02):
    reject(state, printRejectionReason,
           "HalfPLR halves %s, but WmmaInnerOrder=%s (%s) leaves %s all-inner, whose ring is "
           "not PrefetchLocalRead%s + 1; state VgprAlloc%s directly"
           % (allInner, state["WmmaInnerOrder"], Order.innerWord(state["WmmaInnerOrder"]),
              allInner, allInner, allInner))
    return True

  # ALL FOUR PER-SIDE DIALS ARE ONE CLASS: `Registers.calculate` returns None off the loop
  # model, so none of them reaches codegen there.  Left accepted, two differently named kernels
  # would carry identical code.
  statedLoopModelRegisters = [
      name
      for side in ("A", "B")
      for name in ("VgprGroup" + side, "VgprAlloc" + side,
                   "PrefetchLocalRead" + side, "ClusterLocalRead" + side)
      if state.get(name) is not None and int(state[name]) != -1
  ]
  if statedLoopModelRegisters and not state.get("UseLoopModel"):
    reject(state, printRejectionReason,
           "%s is UseLoopModel-only: leave it at -1"
           % ", ".join(statedLoopModelRegisters))
    return True
  return False


def setPerOperandUnderLoopModel(state, name, value) -> None:
  """Carry a scalar decision onto its per-operand pair, ON THE LOOP MODEL PATH ONLY.

  The pair is read only there, and `statedLoopModelRegisters` rejects a solution that carries
  one off it. A forcing rule that writes the pair unconditionally therefore manufactures a
  value the solution never stated, which a later re-derivation reads back as if it had been
  stated -- so the write has to follow the same path as the reader.
  """
  if not state.get("UseLoopModel", False):
    return
  for side in ("A", "B"):
    if name + side in state:
      state[name + side] = value


def halfPlrRingCutByTheOtherOperand(state, printRejectionReason) -> bool:
  """Reject HalfPLR when the halved operand walks entirely inside the other operand's axis.

  HalfPLR spells the ring `VgprAlloc = PrefetchLocalRead + 1`: the ring of an operand whose
  OWN outermost axis cuts the prefetch unit. When every axis this operand varies over is inner
  to an axis only the other operand varies over, that foreign axis is what rotates the buffer,
  and the ring it needs is not PLR + 1 -- so the count has to be stated rather than spelled.
  """
  # `_HalfPLR` is the LEGACY request and is 0 under the loop model. Only a ring HalfPLR spelled
  # is judged: a VgprAlloc that was stated is already the count this asks for.
  half = int(state.get("_HalfPLRSpelled", 0) or 0)
  if not half or not state.get("LoopOrder"):
    return False
  walked = Order.axes(state)["axes"]
  for side, bit, own, other in (("A", 0x1, "M", "N"), ("B", 0x2, "N", "M")):
    if not half & bit:
      continue
    mine = [index for index, (name, extent) in enumerate(walked)
            if name[0] in (own, "K") and extent > 1]
    theirs = [index for index, (name, extent) in enumerate(walked)
              if name[0] == other and extent > 1]
    if mine and theirs and min(theirs) < min(mine):
      reject(state, printRejectionReason,
             "HalfPLR halves %s, but LoopOrder=%s walks %s outside every axis %s varies over "
             "(%s), so %s rotates %s's buffer and its ring is not PrefetchLocalRead%s + 1; "
             "drop HalfPLR for %s and state VgprGroup%s with the VgprAlloc%s this ring needs"
             % (side, state["LoopOrder"], walked[min(theirs)][0], side,
                ".".join(walked[index][0] for index in mine),
                walked[min(theirs)][0], side, side, side, side, side))
      return True
  return False


def clampStatedPlrToWalk(state) -> None:
  halved = int(state.get("HalfPLR", 0) or 0)
  stated = {}
  for side, bit in (("A", 0x1), ("B", 0x2)):
    value = state.get("PrefetchLocalRead" + side)
    if value is not None and int(value) != -1 and not halved & bit:
      stated[side] = int(value)
  if not stated:
    return
  probe = dict(state)
  probe["PrefetchLocalRead"] = 1 << 20
  probe["PrefetchLocalReadA"] = probe["PrefetchLocalReadB"] = -1
  try:
    bound = Registers.calculate(probe)
  except (RuntimeError, ValueError):
    return  # the real call below reports whatever is wrong with the walk
  if not bound:
    return
  for side, value in stated.items():
    cap = bound["operands"][side][0]
    if value > cap:
      state["PrefetchLocalRead" + side] = cap


def deriveLoopModelDepthUParameters(state, printRejectionReason, asmCaps):
  """Apply Registers once LoopIters is known, then restore the scalar prefetch.

  Returns True when derivation must stop. The read-leaf gates and the LDS-ring
  check stay where their inputs are computed; this is the register step.
  """
  if not state.get("UseLoopModel", False):
    return False
  # Snapshot before calculate overwrites an unstated -1 with a derived count.
  # The half spelling derives that count from the scalar it is about to halve.
  stated_plr = {}
  for side in ("A", "B"):
    value = state.get("PrefetchLocalRead" + side)
    stated_plr[side] = value is not None and int(value) != -1
  try:
    # LoopIters is known only here, so this is also where WmmaFactorK is checked to
    # divide it -- Order.axes factors every axis and raises ValueError when one does not.
    # It is also the first point where both LoopOrder and LoopIters exist, so the walk the
    # HalfPLR ring is spelled against can finally be read.
    if halfPlrRingCutByTheOtherOperand(state, printRejectionReason):
      return True
    clampStatedPlrToWalk(state)
    Solution.assignLoopModelRegisters(state, Registers.calculate(state))
  except (RuntimeError, ValueError) as error:
    reject(state, printRejectionReason, str(error))
    return True
  # HalfPLR was decided before the nest derived from it; this only undoes the raise.
  Solution.halfPlrRestoreGlobalPlr(state, stated_plr)
  # A register ring one trip does not close gives one steady copy per phase, and the single
  # no-load loop continues only one of them, so the last trips stay in the steady copies.
  if (state["BufferLoad"] and state["KernelLanguage"] == "Assembly"
      and state["PrefetchGlobalRead"] > 0):
    from ..Components.LocalRead import LocalReadMFMA
    from ..Components.LoopModel.Theta import thetaFromState
    from ..LoopModel.quantities import ring_trip_copies
    spans = {
        tc: LocalReadMFMA.getMxsTileSpanInfo(state, tc, tile01, asmCaps)
        for tc, tile01 in (("MXSA", 0), ("MXSB", 1))
        if state["ProblemType"]["MXBlock" + tc[-1]]
    }
    try:
      theta, depths = thetaFromState(state, {"asmCaps": asmCaps}, mxsSpans=spans)
    except (RuntimeError, ValueError) as error:
      reject(state, printRejectionReason, str(error))
      return True
    state["_LoopModelRingCopies"] = ring_trip_copies(theta, depths)
    if state["_LoopModelRingCopies"] > 1:
      state["SuppressNoLoadLoop"] = True
  return False


class Solution(collections.abc.Mapping):
  MAX_NUM_DS_LOAD_VGPRS: int = 4
  MAX_NUM_DS_LOAD_BYTES: int = 4 * MAX_NUM_DS_LOAD_VGPRS

  # Written only by the LDS-capacity rejection, cleared before every DepthU
  # attempt, and popped before the state is handed back, so no other rejection
  # can be read as that one and it never reaches a serialized solution.
  DCP_LDS_CAPACITY_REFUSED: str = "_DcpLdsCapacityRefused"

  ########################################   # need to be sure PSRR is passing to all fxns
  def __init__(
    self,
    config,
    splitGSU: bool,
    printSolutionRejectionReason: bool,
    printIndexAssignmentInfo: bool,
    assembler: Assembler,
    isaInfoMap: Dict[IsaVersion, IsaInfo],
    srcName: str = "",
    *,
    raiseProblemTypeOnTypeMismatch: bool = True,
  ):
    """Construct a Solution."""

    self._name = None
    self.assembler = assembler
    self.isaInfoMap = isaInfoMap
    self.srcName = srcName
    self.splitGSU = splitGSU
    config = normalize_execution_policy(config, config.get("_ExplicitExecutionPolicyKeys"))
    if isCustomKernelConfig(config):
      validateCustomPersistentArgs(config)
    config.pop("_ExplicitExecutionPolicyKeys", None)
    targetIsas = list(isaInfoMap.keys())

    self._state = {}
    # problem type
    if "ProblemType" in config:
      self["ProblemType"] = ProblemType(
          config["ProblemType"],
          printIndexAssignmentInfo,
          srcFile=srcName,
          raiseOnTypeMismatch=raiseProblemTypeOnTypeMismatch,
      )
    else:
      self["ProblemType"] = ProblemType.FromDefaultConfig(printIndexAssignmentInfo)

    if "InternalSupportParams" in config:
      self["InternalSupportParams"] = {}
      for key in defaultInternalSupportParams:
        assignParameterWithDefault(self["InternalSupportParams"], key, config["InternalSupportParams"], defaultInternalSupportParams)
    else:
      self["InternalSupportParams"] = dict(defaultInternalSupportParams)

    # Assign solution state from config, filling missing from the defaultSolution
    for key in defaultSolution:
      assignParameterWithDefault(self._state, key, config, defaultSolution)

    if 'ISA' not in self._state:
      if 'ISA' in config:
        # The ISA is expected to be defined when calling from TensileCreateLibrary
        isa = config['ISA']
        isa = IsaVersion(isa[0], isa[1], isa[2])
        assert self.isaInfoMap[isa].asmCaps["SupportedISA"]
        self._state['ISA'] = IsaVersion(isa[0], isa[1], isa[2])
      else:
        # When calling from TensileLite, the ISA is typically not defined.
        printWarning(f"ISA not set on config using {targetIsas[0]}.")
        self._state['ISA'] = targetIsas[0]

    # The runtime takes the code object version from the amdhsa.version metadata,
    # not the ELF header, so the metadata must follow the version the kernel is
    # assembled with; a per-solution value from logic files only stands in when
    # the caller passes no assembler (LibraryLogic hands over the C++ compiler).
    requested = getattr(self.assembler, "code_object_version", None)
    if requested is None:
      requested = str(config.get("CodeObjectVersion", globalParameters["CodeObjectVersion"]))
    self._state["CodeObjectVersion"] = codeObjectVersionFor(requested, self._state["ISA"])
    # assign parameters without defaults
    for key in config:
      if (key != "ProblemType" or key != "InternalSupportParams") and key not in self._state:
        self._state[key] = config[key]
    # StinkyTofuRegisterAllocation is a mode or a StinkyTofu config string. Keep its
    # shortest spelling, so two spellings of one configuration compare equal and the
    # logic files record one; a configuration that is only a mode stays an int.
    if "StinkyTofuRegisterAllocation" in self._state:
      self._state["StinkyTofuRegisterAllocation"] = parseStinkyTofuRegisterAllocation(
          self._state["StinkyTofuRegisterAllocation"])[0]
    # User-facing StinkyTofuParameters -> internal _StinkyTofuParameters. The public key is
    # removed; the internal copy tags the kernel name when set and is dropped before the logic yaml.
    self._state.pop("StinkyTofuParameters", None)
    stinkyTune = config.get("StinkyTofuParameters") or config.get("_StinkyTofuParameters")
    if stinkyTune:
      self._state["_StinkyTofuParameters"] = dict(stinkyTune)
    userTune = config.get("StinkyTofuParameters")
    if userTune:
      tuneKey = tuple(sorted(userTune.items()))
      if tuneKey not in _stinkyTuneAnnounced:
        _stinkyTuneAnnounced.add(tuneKey)
        print1(f"# INFO: StinkyTofuParameters {dict(userTune)} is tuning-only and will NOT appear "
               "in the generated logic yaml.")
    self["Valid"] = True
    # this could prevent OriginalSolution from re-assigning the parameters, save lots of time
    if "AssignedProblemIndependentDerivedParameters" not in self._state:
      self["AssignedProblemIndependentDerivedParameters"] = False
    if "AssignedDerivedParameters" not in self._state:
      self["AssignedDerivedParameters"] = False

    # Validate parameter types against the validParameters registry.
    # Catches bool-vs-int mismatches (YAML false vs 0) that would cause
    # std::bad_cast at C++ msgpack deserialization time. The mismatch
    # records are folded into the module-level warn-only collector here;
    # the library-logic path snapshots that collector across the joblib
    # worker boundary for the end-of-run summary. On the input-YAML path
    # the state was already type-checked strictly upstream
    # (checkParametersAreValid in BenchmarkStructs, ProblemType's
    # raise-mode validator), so validateParameterTypes returns [] and
    # nothing is merged -- no duplicate collector noise.
    #
    # Validate the complete pre-derived state. We still run derivation to preserve
    # existing Solution construction behavior, but if this state is already bad we
    # skip post-derived validation to avoid cascading/noisy type mismatch records.
    pre_records = validateParameterTypes(self._state, srcFile=srcName)
    mergeMismatchRecords(pre_records)

    # Check before either derivation path, including pre-derived/custom kernels.
    if (scaleAlphaSupportsDeviceScalar(self["ProblemType"]["UseScaleAlphaVec"])
        and tuple(self["ISA"]) != (12, 5, 0)):
      reject(self._state, printSolutionRejectionReason,
             "UseScaleAlphaVec device scalar alpha (5/6/7) is only supported on gfx1250")
      self["Valid"] = False
      return

    isHandwrittenCustomKernel = ("CustomKernel" in self._state
        and self._state["CustomKernel"].get("name", "")
        and not self._state["CustomKernel"].get("generated", False))
    if isHandwrittenCustomKernel:
      Solution._assignCustomKernelParameters(self._state)
      self._name = self._state["CustomKernel"]["name"]
      validateHostPreSwizzle128x4(self._state, True, printSolutionRejectionReason)
    else:
      # Pre-derived states skip assignDerivedParameters' own check.
      if not validateHostPreSwizzle128x4(self._state, False, printSolutionRejectionReason):
        return
      savedCustomKernel = self._state.pop("CustomKernel", None) if "CustomKernel" in self._state else None
      Solution.assignDerivedParameters(
        self._state,
        splitGSU,
        printSolutionRejectionReason,
        printIndexAssignmentInfo,
        isaInfoMap,
        assembler.rocm_version
      )
      if savedCustomKernel:
        self._state["CustomKernel"] = savedCustomKernel
      self._name = None

    # Only merge and report mismatches if there were no pre-existing mismatches
    # To avoid duplicates and noise from cascading issues.
    if not pre_records:
      mergeMismatchRecords(validateParameterTypes(self._state, srcFile=srcName))

    if (globalParameters["PrintLDSLayout"] and self["Valid"]
        and not isHandwrittenCustomKernel and "LdsNumBytes" in self._state):
      print(format_lds_layout(self._state, str(self)), flush=True)

  # these keys are copied from ProblemType to internal that may be overridden
  InternalKeys = ["UseSgprForGRO","VectorStore"]


  ########################################
  # get a list of kernel parameters for this solution
  def getKernels(self):
    kernel = self
    kernel._state.update({"Kernel": True})
    kernels = []
    kernels.append(kernel)
    return kernels


  ########################################
  # get Helper Kernels
  def getKernelBetaOlnyObjects(self):
    return self.betaOnlyKernelObjects


  ########################################
  # get Helper Kernels
  def getKernelConversionObjects(self):
    return self.conversionKernelObjects

  @staticmethod
  def getMIOutputInfo(state, isaInfoMap: Dict[str, IsaInfo]):
    outputVectorWidth = 4
    RegsPerOut = 1

    isa = tuple(state["ISA"])
    if isaInfoMap[isa].asmCaps['HasMFMA']:
      if state["ProblemType"]["DataType"].MIOutputTypeNameAbbrev() == 'f64':
        outputVectorWidth, RegsPerOut = 1, 2
      else:
        outputVectorWidth, RegsPerOut = 4, 1
    elif isaInfoMap[isa].asmCaps['HasWMMA_V1']:
        outputVectorWidth, RegsPerOut = 1, 1
    elif isaInfoMap[isa].asmCaps['HasWMMA_V2'] or isaInfoMap[isa].asmCaps['HasWMMA_V3']:
      if isaInfoMap[isa].asmCaps['HasWMMA_V3_f64'] and state["ProblemType"]["DataType"].MIOutputTypeNameAbbrev() == 'f64':
        outputVectorWidth, RegsPerOut = 1, 2
      else:
        outputVectorWidth, RegsPerOut = 8, 1
    else:
      print("WARNING: unexpect code flow")

    return outputVectorWidth, RegsPerOut

  ########################################
  # assign tile sizes
  @staticmethod
  def assignProblemIndependentDerivedParameters(state, printRejectionReason: bool, isaInfoMap: Dict[str, IsaInfo]):

    if "AssignedProblemIndependentDerivedParameters" in state:
      if state["AssignedProblemIndependentDerivedParameters"]:
        return
    state["AssignedProblemIndependentDerivedParameters"] = False
    if "Valid" not in state:
      state["Valid"] = True

    # SIA=4 means "use StinkyTofu with full optimization". Remap to SIA=0 so all
    # existing scheduling logic is unaffected, and record the opt level separately.
    if state["ScheduleIterAlg"] == 4:
      import rocisa
      if not rocisa.hasStinkyTofuBackend():
        reject(state, printRejectionReason,
               "ScheduleIterAlg=4 requires the StinkyTofu backend, but rocisa was built without it")
        return
      if not rocisa.isSupportedByStinkyTofu(state["ISA"]):
        supported = rocisa.getRegisteredArchKeys()
        reject(state, printRejectionReason,
               f"ScheduleIterAlg=4 is not supported for {state['ISA']}: no StinkyTofu backend for this architecture. "
               f"Supported: {supported}")
        return
      state["_ScheduleIterAlg"] = 0
      state["_StinkyTofuOptLevel"] = 3
    else:
      state["_ScheduleIterAlg"] = state["ScheduleIterAlg"]
      state["_StinkyTofuOptLevel"] = 0

    # -1 leaves a split to LoopModelAutoSelect, which states it before deriving; alone it is 0.
    for _side in ("A", "B"):
      if int(state.get("TDMSplit" + _side, 0) or 0) == -1:
        state["TDMSplit" + _side] = 0

    # Read, do not consume: the scalar stays in the state so an equal 0/1 pair keeps spelling
    # itself the way every kernel always has. It is normalized against the pair below.
    if state.get("TDMSplit", 0):
      if int(state.get("TDMSplitA", 0) or 0) or int(state.get("TDMSplitB", 0) or 0):
        reject(state, printRejectionReason,
               "TDMSplit is shorthand for TDMSplitA=1 and TDMSplitB=1, so it cannot be combined "
               "with an explicit TDMSplitA=%s/TDMSplitB=%s -- set one spelling or the other."
               % (state.get("TDMSplitA"), state.get("TDMSplitB")))
        return
      state["TDMSplitA"] = 1
      state["TDMSplitB"] = 1

    # The traversal order is only meaningful on the LoopModel path.  Naming a non-default one off
    # that path is a no-op that would spawn redundant, mis-deduped baseline kernels, so reject it.
    # -1 is "derive", not a stated order, and off this path it derives to the only value that
    # was ever reachable here.
    if (int(state.get("WmmaInnerOrder", -1) or -1) not in (-1, 1)
        or int(state.get("WmmaOuterOrder", 0) or 0) != 0) \
        and not state.get("UseLoopModel", False):
      reject(state, printRejectionReason,
             "WmmaInnerOrder/WmmaOuterOrder require UseLoopModel (the traversal order is a "
             "LoopModel-only knob)")
      return

    # THE OUTER ORDER PROMOTES THE WmmaFactor AXIS.  With no factor anywhere there is no `o` axis
    # to promote, so the word hoists the `i` copy instead -- the tile axis itself -- and nothing
    # downstream was derived for that nest.  Any one factor is enough; they are not paired to the
    # promoted role.  -1 is "derive", and the derivation only picks an outer where a factor is set.
    if int(state.get("WmmaOuterOrder", 0) or 0) > 0 \
        and state.get("UseLoopModel", False) \
        and max(Order.factors(state).values()) <= 1:
      reject(state, printRejectionReason,
             "WmmaOuterOrder=%s needs one of WmmaFactorM/N/K above 1: the outer order promotes "
             "the factor's axis, and with no factor there is no such axis to promote"
             % state.get("WmmaOuterOrder"))
      return

    # Same for the extra axis: only the LoopModel nest has one to add.  Measured against what
    # TDMSplit FORCES, not against 1: a split operand pins its own factor, `Order.calculate`
    # writes that back over the -1, and this function re-runs from the top after a rejected
    # pass -- so a plain comparison reads the derived extent as if the solution had named it.
    _forcedFactors = Order.forcedFactors(state)
    _statedFactors = [_name for _role, _name in Order.FACTOR_PARAM.items()
                      if int(state.get(_name, 1) or 1) > max(1, _forcedFactors[_role])]
    if _statedFactors and not state.get("UseLoopModel", False):
      reject(state, printRejectionReason,
             "%s require UseLoopModel (the extra wmma axis is a LoopModel-only knob)"
             % "/".join(_statedFactors))
      return

    if "LoopOrder" not in state:
      try:
        Solution.assignLoopModelOrder(state, Order.calculate(state))
      except (RuntimeError, ValueError) as error:
        reject(state, printRejectionReason, str(error))
        return

    # UseLoopModel routes the inner-loop body through the LoopModel
    if state.get("UseLoopModel", False):
      if state["ISA"] != (12, 5, 0):
        reject(state, printRejectionReason, "UseLoopModel is only supported on gfx1250")
        return

      def _ulm_reject(state, p):
        reject(state, printRejectionReason, f"UseLoopModel not supported with {p}")
        return None

      _macA = state["ProblemType"]["MacDataTypeA"]
      _macB = state["ProblemType"]["MacDataTypeB"]
      if not all((t.isBFloat16() or t.is8bitFloat()) for t in (_macA, _macB)):
        reject(state, printRejectionReason,
               "UseLoopModel supports only bf16 and 8-bit-float inputs (got %s/%s)"
               % (_macA.toChar(), _macB.toChar()))
        return
      _mxA = int(state["ProblemType"]["MXBlockA"] or 0)
      _mxB = int(state["ProblemType"]["MXBlockB"] or 0)
      if _mxA and _mxB and _mxA != _mxB:
        reject(state, printRejectionReason,
               "UseLoopModel: MXBlockA=%d != MXBlockB=%d — the WMMA carries one block modifier "
               "for both scale operands" % (_mxA, _mxB))
        return
      # One-sided MX rides the scaffold's ValuMXSDummy on the absent side (Lowering/leaves.py),
      # which defineVgprs and openLoop already provide on exactly that XOR.

      if state["_ScheduleIterAlg"] != 0:
        reject(state, printRejectionReason,
               "UseLoopModel supports only ScheduleIterAlg 0 or 4 (Stinkytofu)")
        return

      # SPARSE: the metadata is a COMPANION operand, modelled exactly as an MX scale is -- it
      # rides the compressed tensor's walk, is never region-split, and is consumed by the same
      # instruction as a third source.  What basic support does not cover is named here rather
      # than left to a generation failure in the leaf emitters.
      if state["ProblemType"]["Sparse"]:
        if not isaInfoMap[tuple(state["ISA"])].asmCaps["HasSWMMAC_gfx1250"]:
          reject(state, printRejectionReason,
                 "UseLoopModel sparse needs the gfx1250 SWMMAC instruction")
          return
        if state["DirectToVgprSparseMetadata"]:
          reject(state, printRejectionReason,
                 "UseLoopModel does not support DirectToVgprSparseMetadata: the metadata never "
                 "reaches LDS, so there is no read for theta's ring to rotate")
          return
        if _mxA or _mxB:
          reject(state, printRejectionReason,
                 "UseLoopModel: no instruction carries both a sparsity index and a scale -- "
                 "`v_swmmac` takes the metadata where `v_wmma` takes `matrix_*_scale`")
          return
        if state["LDSSegmentInterleave"]:
          reject(state, printRejectionReason,
                 "UseLoopModel sparse: LDSSegmentInterleave names no metadata segment")
          return
        # The metadata LAYOUT gates (enableTDMMetadata, the unroll-major image) are derived
        # later; they are checked beside UseLoopModel's other read-path gate.

      # HalfPLR is not rejected: `halfPlrLoopModelDials` already spent it on the halved
      # operand's PrefetchLocalRead/VgprGroup/VgprAlloc, so it reads 0 from here on.

      if state.get("UseSubtileImpl", False):
        return _ulm_reject(state, "UseSubtileImpl")
      if state["InnerUnroll"] != 1:
        return _ulm_reject(state, "InnerUnroll=%s" % state["InnerUnroll"])
      if (state.get("TDMInst", 0) & 0x3) != 0x3:
        return _ulm_reject(state, "TDMInst=%s (load and store bits are required)" % state.get("TDMInst", 0))
      if not state.get("EnableMatrixInstruction", False):
        return _ulm_reject(state, "EnableMatrixInstruction=False")
      if state.get("StreamK", 0) != 0:
        return _ulm_reject(state, "StreamK")

      _splitReason = waveTileSplitRejection(state)
      if _splitReason is not None:
        reject(state, printRejectionReason, _splitReason)
        return

    # SwInstructionPrefetch (single-integer bitmask): explicit Absolute(2) is only supported on
    # gfx1250 non-Stream-K. Auto(-1) already resolves to Relative on Stream-K / non-gfx1250, so it
    # is never rejected; legacy bool aliases (True->Relative, False->Off) never request Absolute.
    # Only an explicit Absolute request on an unsupported target is rejected here (users should
    # pick Auto(-1) or Relative(1) instead).
    swpMode = normalizeSwInstructionPrefetch(
        state.get("SwInstructionPrefetch", SW_INSTRUCTION_PREFETCH_AUTO))
    if swpMode == SW_INSTRUCTION_PREFETCH_ABSOLUTE:
      if isPersistent(state):
        reject(state, printRejectionReason,
               "SwInstructionPrefetch=2 (Absolute) is not supported on Stream-K kernels; "
               "use Auto(-1) or Relative(1)")
        return
      if tuple(state["ISA"]) != (12, 5, 0):
        reject(state, printRejectionReason,
               f"SwInstructionPrefetch=2 (Absolute) is only supported on gfx1250, not {state['ISA']}; "
               "use Auto(-1) or Off(0)")
        return
      if state["ProblemType"]["DataType"].isDouble():
        # f64: OptNLL epilogue routinely exceeds the 64 KiB I-cache (bucket-c fleet-wide) so the
        # abs cover/ladder yields no reliable benefit, and sgprAlpha is a 2-dword pair (the
        # OptNLL-aware Case-B fp32 predicate does not apply). See design doc §16.8/§16.13.
        reject(state, printRejectionReason,
               "SwInstructionPrefetch=2 (Absolute) is not supported for f64 (double) kernels; "
               "use Auto(-1) or Relative(1)")
        return

    if (not state["ProblemType"]["StridedBatched"]) and (not state["ProblemType"]['Batched']):
      reject(state, printRejectionReason, "General Batched GEMM only support Batched Problem")

    if (not state["ProblemType"]["StridedBatched"]) and (state["ProblemType"]["OperationType"] != 'GEMM'):
      reject(state, printRejectionReason, "General Batched GEMM only support GEMM OperationType")

    # The four configurations below fail codegen on every arch; they are rejected
    # on gfx1250 only.
    #
    # StridedBatched=False duplicates the loadBatchedAddress labels (moduleWg is
    # emitted twice), which StinkyTofu's CFG builder aborts on, and the
    # KernelWriterConversion helper emits invalid HIP for Batch{C,D}. Runtime
    # general-batch is still available via ArgType==3 on StridedBatched
    # SupportUserArgs kernels. See AIHPBLAS-4369.
    if (not state["ProblemType"]["StridedBatched"]) and not isaInfoMap[tuple(state["ISA"])].archCaps["SupportsNonStridedBatched"]:
      reject(state, printRejectionReason, "StridedBatched=False is not supported on gfx1250")

    # Batched=False has no batch index, but computeLoadSrd still branches to the
    # StridedBatchedGemmLoad labels that are only created for a batch index, and
    # KernelWriterConversion still emits batchIdx = id2.
    if (not state["ProblemType"].get("Batched", True)) and not isaInfoMap[tuple(state["ISA"])].archCaps["SupportsNonBatched"]:
      reject(state, printRejectionReason, "Batched=False is not supported on gfx1250")

    # The KernelWriterConversion / KernelWriterBetaOnly helpers hard-code
    # stride0 == 1 and assert on UseInitialStridesCD. See AIHPBLAS-4390.
    if state["ProblemType"].get("UseInitialStridesCD", False) and not isaInfoMap[tuple(state["ISA"])].archCaps["SupportsInitialStridesCD"]:
      reject(state, printRejectionReason, "UseInitialStridesCD=True is not supported on gfx1250")

    # UseInitialStridesAB needs len(IndexAssignments) strides (e.g. 3) per A/B,
    # but rocisa's kernarg loader has no 3-dword form and DeviceUserArguments
    # holds only two strides per tensor.
    if state["ProblemType"].get("UseInitialStridesAB", False) and not isaInfoMap[tuple(state["ISA"])].archCaps["SupportsInitialStridesAB"]:
      reject(state, printRejectionReason, "UseInitialStridesAB=True is not supported on gfx1250")

    ### ---> This is where we previously called matrixInstructionToMIParameters

    EnableMatrixInstruction = state["EnableMatrixInstruction"] if "EnableMatrixInstruction" in state else None
    if EnableMatrixInstruction == None:
      if  ("MIBlock" in state and len(state["MIBlock"]) == 6) \
          and ("MIWaveGroup" in state and len(state["MIWaveGroup"]) == 2) \
          and ("MIWaveTile" in state and len(state["MIWaveTile"]) == 2):
        EnableMatrixInstruction = True
      elif ("WorkGroup" in state and len(state["WorkGroup"]) == 3) \
          and ("ThreadTile" in state and len(state["ThreadTile"]) == 2) :
        EnableMatrixInstruction = False
      else:
        reject(state, printRejectionReason, "EnableMatrixInstruction undetermined")

    if EnableMatrixInstruction == True:
      # MatrixInstM/N hold the *effective* per-instruction extents: SourceSwap on a
      # non-square MI transposes the accumulator, so M/N swap. The *physical* opcode
      # dims stay in MIBlock[0]/[1] (used for the WMMA opcode + hardware lane layout).
      state["MatrixInstM"], state["MatrixInstN"] = \
          effectiveMatrixInstMN(state["MIBlock"][0], state["MIBlock"][1], state.get("SourceSwap", False))
      state["MatrixInstK"]         = state["MIBlock"][2]
      state["MatrixInstB"]         = state["MIBlock"][3]
      state["MatrixInstBM"]        = state["MIBlock"][4]
      state["MatrixInstBN"]        = state["MIBlock"][5]

      state["LocalSplitU"] = state["WorkGroup"][2]
      state["NumWaveSplitK"] = 1

      state["MIOutputVectorWidth"], state["MIRegPerOut"] = Solution.getMIOutputInfo(state, isaInfoMap)

      if state["MIBlock"][0] == 4:
        state["ThreadTile0"] = state["MIWaveTile"][0] * state["MIOutputVectorWidth"]
        state["ThreadTile1"] = state["MIWaveTile"][1]
        state["SubGroup0"]   = state["MIWaveGroup"][0] * state["MatrixInstM"] * state["MatrixInstBM"] // state["MIOutputVectorWidth"]
        state["SubGroup1"]   = state["MIWaveGroup"][1] * state["MatrixInstN"] * state["MatrixInstBN"]
      else:
        state["ThreadTile0"] = state["MatrixInstBM"] * state["MIWaveTile"][0] * (state["MatrixInstM"] * state["MatrixInstN"] // state["WavefrontSize"])
        state["ThreadTile1"] = state["MatrixInstBN"] * state["MIWaveTile"][1]
        state["SubGroup0"]   = state["MIWaveGroup"][0] * (state["WavefrontSize"] // state["MatrixInstN"])
        state["SubGroup1"]   = state["MIWaveGroup"][1] * state["MatrixInstN"]

      #for the old Logic yaml file which does not contain keys: MIInputPerThreadA/B
      if not "MIInputPerThreadA" in state:
        state["MIInputPerThreadA"] = state["MIInputPerThread"]
        state["MIInputPerThreadB"] = state["MIInputPerThread"]
      # The MXF4 subtile scale path reads one scale per thread per MFMA. Pinning
      # this for every MX kernel instead collapses LocalReadVectorWidthMXS to 1,
      # which leaves gfx1250 MX-fp8 below one tile per scale read and makes those
      # kernels fail to generate at all, so keep it on the path that wants it.
      # UseSubtileImpl is still the requested value here (the ISA restriction runs
      # further down), hence the gfx950 gate -- now the PinsMxScaleInputPerThread archCap.
      if isMxf4SubtilePath(state) and isaInfoMap[tuple(state["ISA"])].archCaps["PinsMxScaleInputPerThread"]:
        if state["ProblemType"]["MXBlockA"]:
          state['MIInputPerThreadMXSA'] = 1
        if state["ProblemType"]["MXBlockB"]:
          state['MIInputPerThreadMXSB'] = 1

      # SS1 non-square: SourceSwap feeds B into wide src0 / A into narrow src1, so swap
      # per-thread input counts (A sized for N-side, B for M-side) to match mfmaIter;
      # else B has too few VGPRs for src0 -> "invalid operand for instruction".
      if state.get("SourceSwap", False) and state["MatrixInstM"] != state["MatrixInstN"]:
        state["MIInputPerThreadA"], state["MIInputPerThreadB"] = \
            state["MIInputPerThreadB"], state["MIInputPerThreadA"]

    elif EnableMatrixInstruction == False:
      state["ThreadTile0"] = state["ThreadTile"][0]
      state["ThreadTile1"] = state["ThreadTile"][1]

      state["SubGroup0"]   = state["WorkGroup"][0]
      state["SubGroup1"]   = state["WorkGroup"][1]
      # choose between 2 split modes
      state["LocalSplitU"] = 1 if state["WaveSplitK"] else state["WorkGroup"][2]
      state["NumWaveSplitK"]  = state["WorkGroup"][2] if state["WaveSplitK"] else 1

      state["MIWaveGroup"] = [state["SubGroup0"] // state["WavefrontSize"],  state["SubGroup1"]]


    if "SubGroup0" in state and "SubGroup1" in state and "LocalSplitU" in state and "NumWaveSplitK" in state:
      state["NumThreads"] = state["SubGroup0"] * state["SubGroup1"] * state["LocalSplitU"] * state["NumWaveSplitK"]
      if (state["NumThreads"] % state['WavefrontSize']) != 0:
        reject(state, printRejectionReason, f"size of WorkGroup {state['NumThreads']} should be multiple of WavefrontSize {state['WavefrontSize']}")

      state["NumWaves"] = state["NumThreads"] // state['WavefrontSize']
      numWaves = state["NumWaves"]
      if state["ProblemType"].get("OutputAmaxD", False) and numWaves & (numWaves - 1):
        reject(state, printRejectionReason, f"OutputAmaxD needs a power-of-two NumWaves ({numWaves}): the inter-wave amax reduction halves it each step")

    # macro tile sizes
    if "SubGroup0" in state and "ThreadTile0" in state:
      state["MacroTile0"] = state["SubGroup0"]*state["ThreadTile0"]
    if "SubGroup1" in state and "ThreadTile1" in state:
      state["MacroTile1"] = state["SubGroup1"]*state["ThreadTile1"]
    if "MacroTile" in state:
      if state["MacroTile0"] != state["MacroTile"][0] \
          or state["MacroTile1"] != state["MacroTile"][1]:
        reject(state, printRejectionReason, "MacroTile mismatch")

    # dot2: currently only support fp16 with HPA on gfx942 or fp16 &bf16 on gfx950/gfx11.
    # The per-dtype arch sets live in archCaps (HasDotInstructionHalf / HasDotInstructionBF16).
    _dotArchCaps = isaInfoMap[tuple(state["ISA"])].archCaps
    _dotDataType = state["ProblemType"]["DataType"]
    state["UseDotInstruction"] = (not state["EnableMatrixInstruction"]) \
      and state["ProblemType"]["HighPrecisionAccumulate"] \
      and ((_dotDataType.isHalf() and bool(_dotArchCaps["HasDotInstructionHalf"])) \
      or (_dotDataType.isBFloat16() and bool(_dotArchCaps["HasDotInstructionBF16"])))
    if state["UseDotInstruction"]:
      # need modification for dot4 or dot8
      state["NumDotElements"] = 2
    if not state["UseDotInstruction"] and state["WaveSplitK"]:
      reject(state, "WaveSplitK currently only support dot2 kernel.")
      return

    # workaround for MX
    # set ASEM=minASEMforMX for not TLUA or not TLUB
    # so far, kernel code can support 16, but host code cannot hanlde it
    # TODO: enable 16 (or less)
    minASEMforMX = 32
    if (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]) and \
       ((not state["ProblemType"]["TLUA"]) or (not state["ProblemType"]["TLUB"])):
      if state["AssertSummationElementMultiple"] % minASEMforMX != 0:
        state["AssertSummationElementMultiple"] = minASEMforMX

    # tail loop optimization
    state["tailLoopOptA"] = True
    state["tailLoopOptB"] = True
    if state["ProblemType"]["MXBlockA"]:
      state["tailLoopOptMXSA"] = True
    if state["ProblemType"]["MXBlockB"]:
      state["tailLoopOptMXSB"] = True

    # Use nonDTL loads in DTL tail loop
    state["NonDTLTailLoopA"] = False
    state["NonDTLTailLoopB"] = False
    state["NonDTLTailLoopMetadata"] = False
    if state["ProblemType"]["MXBlockA"]:
      state["NonDTLTailLoopMXSA"] = False
    if state["ProblemType"]["MXBlockB"]:
      state["NonDTLTailLoopMXSB"] = False

    # Initialize DTLA, DTLB for tailLoopOpt/NonDTLTailLoop and initial calcLdsBlockSizePerPad() call
    state["DirectToLdsA"] = state["DirectToLds"] == 1 or state["DirectToLds"] == 2
    state["DirectToLdsB"] = state["DirectToLds"] == 1 or state["DirectToLds"] == 3

    bpeA = state["ProblemType"]["DataTypeA"].numBytes()
    bpeB = state["ProblemType"]["DataTypeB"].numBytes()
    aemA = state["AssertSummationElementMultiple"] if not state["ProblemType"]["TLUA"] else state["AssertFree0ElementMultiple"]
    aemB = state["AssertSummationElementMultiple"] if not state["ProblemType"]["TLUB"] else state["AssertFree1ElementMultiple"]
    # For DTL, we use nonDTL loads in tail loop only if
    # a partial 32b read is required to read the last few elements of a row/col of A/B
    # i.e. ASEM * BPE % 4 != 0. In this case dword/dwordx4 DTL load will
    # zero out the entire partial 32b read and cause accuracy issues.
    # TLU case, we check AF{0,1}EM instead of ASEM.
    # TLU + ShiftPtr case, we can use wider global read for TailLoop. Enable Tailloop opt for DTL
    # (ShiftPtr is default and not set to state["EdgeType"] yet here)
    # MX case, force enable NonDTLTailLoopA/B
    if ((aemA * bpeA) % 4 != 0 or not state["BufferLoad"]) or state["ProblemType"]["MXBlockA"]:
      if (not state["ProblemType"]["TLUA"]) and state["DirectToLdsA"] and not state["DirectToVgprA"]:
        state["NonDTLTailLoopA"] = True
        state["tailLoopOptA"] = False
        if state["ProblemType"]["MXBlockA"]:
          state["NonDTLTailLoopMXSA"] = True
          state["tailLoopOptMXSA"] = False
    if ((aemB * bpeB) % 4 != 0 or not state["BufferLoad"]) or state["ProblemType"]["MXBlockB"]:
      if (not state["ProblemType"]["TLUB"]) and state["DirectToLdsB"] and not state["DirectToVgprB"]:
        state["NonDTLTailLoopB"] = True
        state["tailLoopOptB"] = False
        if state["ProblemType"]["MXBlockB"]:
          state["NonDTLTailLoopMXSB"] = True
          state["tailLoopOptMXSB"] = False
    if state["ProblemType"]["Sparse"] and state["DirectToLdsMetadata"]:
      state["NonDTLTailLoopMetadata"] = True

    # tailLoopOpt (mode 3) uses wide unguarded loads that rely on buffer
    # load SRD limits for K-edge protection.  Flat loads lack an SRD, so
    # force mode 2 (globalReadGuardK with per-element exec-mask checks).
    if not state["BufferLoad"]:
      state["tailLoopOptA"] = False
      state["tailLoopOptB"] = False
    if (state["ISA"] != (9, 4, 2) and state["ISA"] != (9, 5, 0)) or \
       (state["ProblemType"]["Sparse"]) or \
       (state["UseDotInstruction"]):
      state["tailLoopOptA"] = False
      state["tailLoopOptB"] = False
      if state["ProblemType"]["MXBlockA"]:
        state["tailLoopOptMXSA"] = False
      if state["ProblemType"]["MXBlockB"]:
        state["tailLoopOptMXSB"] = False
    if (not state["ProblemType"]["TLUA"]) and (state["DirectToVgprA"]):
      state["tailLoopOptA"] = False
    if (not state["ProblemType"]["TLUB"]) and (state["DirectToVgprB"]):
      state["tailLoopOptB"] = False
    if state["ProblemType"]["MXBlockA"] and state["DirectToVgprMXSA"]:
      state["tailLoopOptMXSA"] = False
    if state["ProblemType"]["MXBlockB"] and state["DirectToVgprMXSB"]:
      state["tailLoopOptMXSB"] = False

    # so far, disable tailLoopOpt in MX case
    # TODO: enable tailLoopOpt for MX
    if state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]:
      state["tailLoopOptA"] = False
      state["tailLoopOptB"] = False
      state["tailLoopOptMXSA"] = False
      state["tailLoopOptMXSB"] = False

    # reorder globalread instructions if dtv and TN cases. (along coalesced dim)
    if state["_ScheduleIterAlg"] == 3:
      state["reorderGRInstForDTVA"] = True if state["ProblemType"]["TransposeA"] and \
                                              state["DirectToVgprA"] and \
                                              not state["ProblemType"]["SwizzleTensorA"] else False
      state["reorderGRInstForDTVB"] = True if not state["ProblemType"]["TransposeB"] and \
                                              state["DirectToVgprB"] and \
                                              not state["ProblemType"]["SwizzleTensorB"] else False
    else:
      state["reorderGRInstForDTVA"] = False
      state["reorderGRInstForDTVB"] = False

    # F32XEmulation related initialization
    state["UseDot2F32XEmulation"] = False
    state["UseMFMAF32XEmulation"] = False
    state["UseDirect32XEmulation"] = False # directly local read into temporary vgpr
    #ignore the F32 xDL MathOp by default.
    #enable F32 xDL MathOp only when the input type is f32.
    if state["UseF32XEmulation"]:
      state["UseF32XEmulation"] = True
      state["UseDirect32XEmulation"] = True
      state["UseDirect32XEmulationInterleaveTreg"] = False # True: enable conventional T reg allocation
      # select conversion logic for X3
      # (1) UseMFMAF32XEmulation = True
      # (2) UseDot2F32XEmulation = True (set (1) to False)
      # (3) cvt + sub  (set both (1) and (2) False)
      isa = state["ISA"]
      if isaInfoMap[isa].asmCaps.get("HasMFMA", False):
        state["UseMFMAF32XEmulation"] = True # MFMA version for gfx950 etc.
      # F32X emulation Inf handling (v_cmp_class inf guard so inf*inf -> inf, not
      # nan) is driven by the F32XEmulationInfSupport hardware capability
      # (on for gfx1250+, off for gfx950), not a kernel parameter -- it changes
      # the numerical result, so it must be consistent per platform.

    state["MfmaInitCVgprs"] = False

    # UseDualFMAC (VOPD v_dual_fmac_f32) applies only to plain f32 source/MAC (non-MFMA) kernels
    # on archs whose assembler accepts the dual-issue form (gfx11/gfx12). The 2x2 block-diagonal
    # pairing requires an even x even ThreadTile for full coverage. Auto-disable elsewhere so a
    # config may enable it broadly without rejecting unrelated solutions.
    # Exclude xf32: DataType=f32 but F32XdlMathOp selects xf32 rounding; v_dual_fmac_f32 is plain-f32 only.
    _isXF32 = ("F32XdlMathOp" in state["ProblemType"]
                and not state["ProblemType"]["F32XdlMathOp"].isSingle()
                and state["ProblemType"]["DataType"].isSingle())
    if state.get("UseDualFMAC", False) and (
        state["KernelLanguage"] != "Assembly"
        or EnableMatrixInstruction
        or not state["ProblemType"]["DataType"].isSingle()
        or _isXF32
        or (state["ThreadTile0"] % 2) or (state["ThreadTile1"] % 2)
        or not isaInfoMap[state["ISA"]].asmCaps.get("v_dual_fmac_f32", False)):
      state["UseDualFMAC"] = False

    # Enable UseSubtileImpl on gfx950 and gfx1250; ignore user request on other ISAs.
    isa = tuple(state["ISA"])
    isgfx950 = isa[:2] == (9, 5)
    # bool(): archCaps values are ints (0/1); the old (isgfx950 or isgfx1250)
    # literal was a Python bool, so keep the derived flag a bool for identity
    # checks and byte-identical naming/serialization.
    state["UseSubtileImpl"] = bool(state["UseSubtileImpl"] and isaInfoMap[isa].archCaps["SupportsSubtileImpl"])

    if isaInfoMap[isa].archCaps["RequiresSubtileImplForMxScale"] \
        and (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]) and not state["UseSubtileImpl"]:
        reject(state, printRejectionReason, "gfx950 MX requires UseSubtileImpl")

    # The subtile swizzle (K stride = the pre-shuffled block stride, swizzleGeometry layoutK) is validated on
    # gfx950 only; gfx1250 swizzles go through the swizzled-TDM path (UseSubtileImpl=0, K stride 64 B). The
    # client pads the K of a swizzled F4 by UseSubtileImpl alone, so do not leave this combination open.
    if state["UseSubtileImpl"] \
        and (state["ProblemType"]["SwizzleTensorA"] or state["ProblemType"]["SwizzleTensorB"]) \
        and not isaInfoMap[isa].archCaps["SupportsSubtileSwizzleTensor"]:
        reject(state, printRejectionReason, "SwizzleTensor with UseSubtileImpl is validated on gfx950 only")

    if state["UseSubtileImpl"]:
      state["VectorWidthA"] = 1
      state["VectorWidthB"] = 1
      state["SourceSwap"] = False
      # Force BufferStore=True: UseSubtileImpl optimized storeD path is only implemented
      # for buffer stores for now.
      state["BufferStore"] = True
      # Not currently implemented in subtile implementation
      state["Use64bShadowLimit"] = False
      state["Use64bShadowLimitMX"] = False

      # Dual-period MXFP8 (gfx950, HostPreSwizzle, PGR2): the data loop runs
      # single-DU at DepthU (128) K per iteration, while the pre-shuffled scale
      # epoch spans 2*DepthU (256) K and is reused by two data iterations.
      # Breaking the MX K=2 coupling here lets numSubIterK (and therefore the DU
      # unit) be derived from the data operands alone, so DepthU=128 is legal and
      # the kernel stays single-DU (isSubtileMultiDU False) → PGR2 remains legal.
      # PGR2 is the opt-in: the existing multi-DU AB_B8 path always rejects PGR2,
      # so this gate cannot change any previously accepted solution.
      #
      # NOTE: MXScaleFormat is still "Auto" here (it is resolved later, inside
      # assignDerivedParameters, before depthUIteration runs).  On gfx950 an MX
      # (MXBlock) subtile solution always resolves to the HostPreSwizzle
      # BufferLoad pipeline, so the format term is deferred to depthUIteration,
      # which re-confirms MXScaleFormat == "HostPreSwizzle" before applying the
      # dual-period data/scale split.
      # The dual-period path prefetches by partition, in a cycle 2-coloured by
      # partition-index parity, so the loop's tiles have to split into more than
      # one partition.  A dimension splits when it has at least 3 tiles per
      # wave: an even count from 4 (the forced split rounds the half up to the
      # scale local-read granularity of 2 tiles), an odd count from 3 (its scale
      # schemes read a lone tile).  A tile with no such dimension ([1, 1],
      # [1, 2], [2, 2]) is not a dual-period kernel and needs a DepthU of 256;
      # it is rejected with that reason at the DepthU check below.
      def _dualPeriodDimCanPartition(t):
        return t >= 3
      dualPeriodCandidate = (
          isgfx950
          and state["PrefetchGlobalRead"] == 2
          and (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"])
          and state["ProblemType"]["DataTypeA"].is8bitFloat()
          and state["ProblemType"]["DataTypeB"].is8bitFloat()
          and not state["ProblemType"]["TLUA"]
          and not state["ProblemType"]["TLUB"]
          and state["MatrixInstM"] == 16 and state["MatrixInstN"] == 16)
      dualPeriodMXFP8 = (
          dualPeriodCandidate
          and (_dualPeriodDimCanPartition(state["MIWaveTile"][0])
               or _dualPeriodDimCanPartition(state["MIWaveTile"][1])))
      state["_DualPeriodMXFP8"] = dualPeriodMXFP8

      # DepthU must be a multiple of numSubIterK * MIK * LSU, where numSubIterK is
      # the subtileShape K of the geometry picked below.
      #
      # DepthU is shared, so it has to satisfy whichever operand asks for more.
      numSubIterK = subtileNumSubIterK(state, dualPeriodMXFP8)
      duUnit = numSubIterK * state["MatrixInstK"] * state["LocalSplitU"]
      if state["DepthU"] == -1:
        state["DepthU"] = duUnit
      if state["DepthU"] % duUnit != 0:
        if dualPeriodCandidate and not dualPeriodMXFP8 \
            and state["DepthU"] % (state["MatrixInstK"] * state["LocalSplitU"]) == 0:
          reject(state, printRejectionReason,
                 "UseSubtileImpl=1 mxfp8 at DepthU=%d needs a dimension of at least 3 MFMA tiles per wave to partition "
                 "(dual-period path), got MIWaveTile=[%d, %d]; use a DepthU multiple of %d"
                 % (state["DepthU"], state["MIWaveTile"][0], state["MIWaveTile"][1], duUnit))
        else:
          reject(state, printRejectionReason, f"UseSubtileImpl=1 support only DepthU multiple of {numSubIterK} * MatrixInstK * LocalSplitU")

      # The scale GR thread split (_graTileAssignmentScaleSwizzledCommon) divides
      # Serial by numThreadsPerGroup with a shift and a mask, so that count has to
      # be a power of two.  Its other factors are powers of two only when an
      # operand is free-dim contiguous, which is where a non-power-of-two DepthU
      # carries through to the count; TN keeps a power-of-two count at DepthU 768.
      isTLU1 = state["ProblemType"]["TLUA"] or state["ProblemType"]["TLUB"]
      if (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]) \
          and isTLU1 and state["DepthU"] & (state["DepthU"] - 1) != 0:
        reject(state, printRejectionReason,
               "UseSubtileImpl=1 MX TLU=1 requires a power-of-two DepthU")

      for tc in ('A', 'B'):
        dtype = state["ProblemType"][f"DataType{tc}"]
        tlu = state["ProblemType"][f"TLU{tc}"]
        if tlu:
          if dtype.isBFloat16() or dtype.isHalf():
            # AB_B16_TLU1 exists but nothing gives the free dim the element
            # multiple its 16B chunk needs, the way the fp4 branch below does.
            # Without a reject here these solutions clear validation and then
            # assert in kernelBodySubtile instead of failing cleanly.
            reject(state, printRejectionReason,
                   f"UseSubtileImpl=1 TLU=1 is not implemented for dtype {dtype}")
            return
          elif dtype.isFloat4():
            # Two fp4 share a byte, so an odd free-dim extent leaves the K
            # stride on a half byte and the elements-to-bytes shift truncates
            # it; every K step then drifts, silently.  Only the contiguous
            # operand is affected, so this must not become unconditional.
            #
            # 32 rather than the 2 that stride correctness alone needs: it is one
            # 16B load, so the last workgroup's numToEnd is already load-aligned
            # and computeLoadSrd can drop the round-up that guards DTL against a
            # partial load (see the unit-stride K-window branch there).
            key = "AssertFree0ElementMultiple" if tc == 'A' else "AssertFree1ElementMultiple"
            state[key] = max(state[key], 32)
            # fp4 only: 6-bit shares this geometry's 0.5 bpe but neither
            # bank-conflict layout covers it, so it falls to the reject below.
            mtFree = state["MacroTile0"] if tc == 'A' else state["MacroTile1"]
            mtTiles = mtFree // state["MatrixInstM"]
            stack = subtileStackForTLU1(state, tc, mtTiles)
            stackReason = subtileTLU1StackReason(state, tc, mtTiles, stack)
            if stackReason:
              reject(state, printRejectionReason, stackReason)
              return
            # Lazy import for the same reason as validateSubtileGRKPartition:
            # Components/Subtile at module scope deadlocks the package load.
            from ..Components.Subtile.Kernel import abB4Tlu1Name
            state[f"_ABTilePair{tc}"] = abB4Tlu1Name(stack)
          else:
            reject(state, printRejectionReason, f"No TLU=1 subtile geometry for dtype {dtype}")
            return
        elif dtype.isBFloat16() or dtype.isHalf():
          if state["WavefrontSize"] == 32:
            state[f"_ABTilePair{tc}"] = "AB_B16_W32"
          else:
            state[f"_ABTilePair{tc}"] = "AB_B16"
        elif dtype.is8bitFloat():
          state[f"_ABTilePair{tc}"] = "AB_B8"
        elif dtype.is6bitFloat() and isgfx950:
          if not (state["ProblemType"]["DataTypeA"].is6bitFloat()
                  and state["ProblemType"]["DataTypeB"].is6bitFloat()):
            reject(state, printRejectionReason,
                   "UseSubtileImpl=1 fp6 requires both operands 6-bit")
            return
          if state["ProblemType"][f"SwizzleTensor{tc}"]:
            reject(state, printRejectionReason,
                   "UseSubtileImpl=1 fp6 does not support SwizzleTensor")
            return
          # No fp6 tail loop yet: only take K that is a whole number of DepthU.
          if state["AssertSummationElementMultiple"] % state["DepthU"] != 0:
            state["AssertSummationElementMultiple"] = state["DepthU"]
          state[f"_ABTilePair{tc}"] = "AB_B6"
        elif dtype.is6bitFloat() or dtype.isFloat4():
          state[f"_ABTilePair{tc}"] = "AB_B4"
        else:
          reject(state, printRejectionReason, f"No subtile geometry for dtype {dtype}")
          return

      # One scale GR epoch covers the scale period: the fixed 256-K HostPreSwizzle
      # scale swizzle tile in the dual-period path, else the loop DepthU.
      # dualPeriodMXFP8 is still the candidate flag here: it does not know the
      # DepthU, and the dual-period path is only taken when the DepthU divides
      # the swizzle tile at least twice (depthUIteration).  A candidate with a
      # larger DepthU loads DepthU K of scales per epoch like every other
      # kernel; sizing it at 256 K let through kernels whose scale read reaches
      # past what the one load brought in (wrong results, no error).
      depthUForLoad = state["DepthU"]
      dualPeriodForLoad = dualPeriodMXFP8 and mxDepthUFinerThanScaleSwizzleTile(depthUForLoad)
      overTc = mxScaleOverOneLoad(state, MX_SCALE_SWIZZLE_K if dualPeriodForLoad else depthUForLoad)
      if overTc:
        reject(state, printRejectionReason, "Unable to load %s scales using one load per wave" % overTc)

      for tc in ("MXSA", "MXSB"):
        if state["ProblemType"]["MXBlock" + tc[-1]]:
          for field in ("LSC", "LSP", "NumLoadsCoalesced", "NumLoadsPerpendicular", "NumTotalPackedLoads"):
            state["%s%s" % (field, tc)] = 0

      if state["PrefetchGlobalRead"] not in [0, 1, 2]:
        reject(state, printRejectionReason,
               "UseSubtileImpl=1 requires PrefetchGlobalRead 0, 1 or 2, got %d" % state["PrefetchGlobalRead"])
      if not (state["MatrixInstM"] == 16 and state["MatrixInstN"] == 16):
        reject(state, printRejectionReason, "UseSubtileImpl=1 requires MatrixInst 16x16")
      if state["_ScheduleIterAlg"] == 1 or state["_ScheduleIterAlg"] == 2:
        reject(state, printRejectionReason, "UseSubtileImpl=1 does not support ScheduleIterAlg")
      if not isPersistent(state):
        if state["GlobalSplitU"] != 1:
          reject(state, printRejectionReason, "UseSubtileImpl=1 without persistence requires GlobalSplitU=1 (no GSU reduction support)")
        state["InternalSupportParams"]["SupportUserGSU"] = False
      if state["DebugStreamK"] != 0:
        reject(state, printRejectionReason, "UseSubtileImpl=1 does not support DebugStreamK (must be 0)")
      if state["PrefetchAcrossPersistent"]:
        if state["ISA"] != (9, 5, 0):
          reject(state, printRejectionReason, "UseSubtileImpl=1 PrefetchAcrossPersistent is currently audited only for gfx950")
        if state["PrefetchGlobalRead"] != 2:
          reject(state, printRejectionReason, "UseSubtileImpl=1 PrefetchAcrossPersistent requires PrefetchGlobalRead=2")
        if state["DirectToVgprMXSA"] or state["DirectToVgprMXSB"]:
          reject(state, printRejectionReason, "UseSubtileImpl=1 PrefetchAcrossPersistent not supported with DirectToVgpr MX scale tensors")

    if state["ClusterDim"] in ([16, 1], [1, 16]):
      reject(state, printRejectionReason,
              "Currently ClusterDim = 16x1 and 1x16 are not supported")

    # PGR0 has no prefetch prologue, so every tensor load sits inside the main
    # loop and the cluster handshake that the run-up normally pairs (Rule 1
    # arrival / Rule 2 first-load wait in InsertClusterBarrierPass) has no run-up
    # to land in: the loop ends up waiting on a signal nobody posts and hangs from
    # the second iteration. PGR0 already forgoes the load/compute overlap that
    # clustering is meant to amortise, so the combination is not worth supporting.
    # Subtile builds its own cluster barrier and handles PGR0 separately.
    if clusterEnabled(state["ClusterDim"]) and state["PrefetchGlobalRead"] == 0 \
        and not state.get("UseSubtileImpl", False):
      reject(state, printRejectionReason,
             "ClusterDim != [1, 1] requires PrefetchGlobalRead >= 1 "
             "(PrefetchGlobalRead=0 is not supported with workgroup clusters)")

    # Persistent spatial clusters keep their peers on neighbouring Cs x Ck tiles.
    # DataParallel processes whole blocks and StreamK shares a K interval within
    # each block, so both preserve the physical peers used by multicast masks.
    clusterPeersShareTiles = bool(state["ClusterDim"] != [1, 1]
                                  and (not isPersistent(state) or streamKCluster(state)))
    # Broadcasting additionally needs hardware TDM-multicast (an arch fact, in archCaps);
    # clustering and ClusterBarrier are separate features kept even where it is absent.
    state["Multicast"] = bool(clusterPeersShareTiles
                              and isaInfoMap[state["ISA"]].archCaps.get("HasTDMMulticast", True))
    # ClusterBarrier emits SCmp/branch on sgpr("WaveIdx"), which is only allocated when TDM is enabled.
    state["ClusterBarrier"] = bool(clusterPeersShareTiles and state["TDMInst"] != 0
                                   and isaInfoMap[state["ISA"]].asmCaps.get("HasClusterBarrier", False))

    # done
    state["AssignedProblemIndependentDerivedParameters"] = True

  ########################################
  # This is the "classic" algorithm which requires that each threads load the same number of bytes
  # Called with tc=A and then with tc=B
  # totalVectors is totalElements/GRVW, this is #vectors loaded by the LoadTile
  # Reduces the GlobalReadVectorWidth if necessary if each thread has a small amount of work to do.
  # Output from this function:
  #  state[GlobalReadVectorWidth*]
  #  state[NumLoads*] # only used in SolutionStructs, with classic alg
  @staticmethod
  def setGlobalReadVectorWidth(state, tc, totalVectors, grvw, printRejectionReason: bool):
    validDepthU = True
    # Skip GRVW range check for subtile impl: scale uses serial*loadWidth DTL addressing, not standard GRVW chunks
    if grvw not in [1,2,4,8,16,32] and not state["UseSubtileImpl"]:
      validDepthU = False
    # TDM uses tensor_load_to_lds (not per-thread buffer_load), so the
    # per-thread NumLoads* tile-split params are meaningless — normalize them
    # to 1 so the later setGlobalLoadTileDimClassic nlc/nlp checks stay
    # consistent. GRVW is kept as small as possible so small-size solution
    # rejection still fires, but the global-read width (GRVW*bpe/bpr) must map
    # to a real load instruction: the smallest is b8 = 0.25 dwords (1 byte),
    # and the matcher requires width to be a whole multiple of it. That means
    # GRVW*bpe must be a whole number of bytes. For sub-byte types GRVW=1 is
    # too small (FP4: 0.5B -> 0.125 dw; FP6: 0.75B -> 0.1875 dw), so bump GRVW
    # to the minimum that yields an integer byte count: FP4 -> 2 (1 byte),
    # FP6 -> 4 (3 bytes = exactly 4 packed 6-bit elements).
    usesTDM = tc in ("A", "B", "MXSA", "MXSB") and state.get("TDMInst", 0) == 3
    if usesTDM:
      tdmGrvw = 1
      if tc in ("A", "B"):
        if state["ProblemType"]["DataType%s"%tc].isFloat4():
          tdmGrvw = 2
        elif state["ProblemType"]["DataType%s"%tc].is6bitFloat():
          tdmGrvw = 4
        # The sparse tensor (Sparse==1 -> A, Sparse==2 -> B) loads 2:4 metadata
        # that requires GRVW % 4 == 0, so it cannot be forced down to 1.
        elif (state["ProblemType"]["Sparse"] == 1 and tc == "A") or (state["ProblemType"]["Sparse"] == 2 and tc == "B"):
          tdmGrvw = 4
      state["GlobalReadVectorWidth%s"%tc] = tdmGrvw
      state["NumLoads%s"%tc] = 1
      state["NumLoadsCoalesced%s"%tc] = 1
      state["NumLoadsPerpendicular%s"%tc] = 1
      return validDepthU

    if totalVectors % state["NumThreads"] != 0:
      reject(state, printRejectionReason, "totalVectors%s %u %% NumThreads %u != 0" \
          % (tc, totalVectors, state["NumThreads"]))
      validDepthU = False

    state["GlobalReadVectorWidth%s"%tc] = grvw

    # NumLoads is NOT used on the fractional path
    # NumLoads is number of vector loads per-thread
    state["NumLoads%s"%tc] = totalVectors // state["NumThreads"]

    # Replicated lanes re-read the same addresses, so a load moves dupFactor times fewer
    # distinct elements than totalVectors assumes.
    # .get() because unit tests drive this staticmethod with a partial state.
    if tc in ("A", "B") and state.get("ProblemType", {}).get("SwizzleTensor%s"%tc, False):
      state["NumLoads%s"%tc] *= swizzleGeometry(state, tc)["dupFactor"]
    #print "result: ", pvar(state, "GlobalReadVectorWidth%s"%tc), \
    #        pvar(state, "NumLoads%s"%tc)

    return validDepthU

  ########################################
  # Sets the Global Read Tile dims (para, perp)
  # This information controls which threads read which addresses from global mem)
  # Output from this function:
  #   state[NumLoadsCoalescedA]
  #   state[NumLoadsPerpendicularA]
  #   state[LSCA]
  #   state[LSPA]
  @staticmethod
  def setGlobalLoadTileDimClassic(state, tc, numLoads, totalVectorsCoalesced, totalElementsPerp, depthU, printRejectionReason: bool):

    if state["WaveSeparateGlobalRead%s"%tc]:
      totalElementsPerp = roundupRatio(totalElementsPerp, state["NumThreads"] // state["WavefrontSize"])

    if (tc == "A" or tc == "B") and state["enableGLTr%s"%tc]:
      totalVectorsCoalesced, totalElementsPerp = totalElementsPerp, totalVectorsCoalesced

    # nlc = 1
    if state["NumLoadsCoalesced%s"%tc] == 1:
      foundValid = False
      nlcStart = 1
      if (tc == "A" or tc == "B") and state["DirectToVgpr%s"%tc]:
        # adjust nlc for DirectToVgprA/B
        if state["ProblemType"]["TLU%s"%tc] and not state["enableGLTr%s"%tc]:
          nlcStart = roundupRatio(state["MIWaveTile%s"%tc], state["GlobalReadVectorWidth%s"%tc])
        else:
          nlcStart = roundupRatio(depthU, state["MatrixInstK"] * state["GlobalReadVectorWidth%s"%tc] * state["LocalSplitU"] // state["MIInputPerThread"])
      for nlc in range(nlcStart, int(state["NumLoads%s"%tc]+1)):
        nlp = state["NumLoads%s"%tc] // nlc
        if state["NumLoads%s"%tc] % nlc == 0 \
            and totalVectorsCoalesced % nlc == 0 \
            and totalElementsPerp % nlp == 0:
          state["NumLoadsCoalesced%s"%tc] = nlc
          state["NumLoadsPerpendicular%s"%tc] = nlp
          # print("NumLoads%s:"%tc,state["NumLoads%s"%tc])
          # print("NumLoadsCoalesced%s:"%tc,state["NumLoadsCoalesced%s"%tc])
          # print("NumLoadsPerpendicular%s:"%tc,state["NumLoadsPerpendicular%s"%tc])
          # print("\n")
          foundValid = True
          break
      if not foundValid:
        reject(state, printRejectionReason, "%s: No NumLoadsCoalesced=1 found"%tc)
        return False

    # nlc = -1
    elif state["NumLoadsCoalesced%s"%tc] == -1:
      foundValid = False
      for nlc in range(state["NumLoads%s"%tc], 0, -1):
        nlp = state["NumLoads%s"%tc] // nlc
        if state["NumLoads%s"%tc] % nlc == 0 \
            and totalVectorsCoalesced % nlc == 0 \
            and totalElementsPerp % nlp == 0:
          state["NumLoadsCoalesced%s"%tc] = nlc
          state["NumLoadsPerpendicular%s"%tc] = nlp
          foundValid = True
          break
      if not foundValid:
        reject(state, printRejectionReason, "%s: No NumLoadsCoalesced=-1 found"%tc)
        return False

    # nlc = other
    else:
      if state["NumLoadsCoalesced%s"%tc] > state["NumLoads%s"%tc]:
        reject(state, printRejectionReason, "%s nlc > numLoads"%tc)
        return False

      state["NumLoadsPerpendicular%s"%tc] = state["NumLoads%s"%tc] \
          // state["NumLoadsCoalesced%s"%tc]

      if state["NumLoads%s"%tc] % state["NumLoadsCoalesced%s"%tc] != 0:
        reject(state, printRejectionReason, "%s: numLoads %u %% numLoadsCoalesced %u != 0" \
            % (tc, state["NumLoads%s"%tc], state["NumLoadsCoalesced%s"%tc]))
        return False

      if totalVectorsCoalesced % state["NumLoadsCoalesced%s"%tc] != 0 :
        reject(state, printRejectionReason, "%s: totalVectorsCoalesced %u %% numLoadsPara %u != 0" \
              % (tc, totalVectorsCoalesced, state["NumLoadsCoalesced%s"%tc]))
        return False
      if totalElementsPerp % state["NumLoadsPerpendicular%s"%tc] != 0:
        reject(state, printRejectionReason, "%s: totalElementsPerp %u %% numLoadsPerp %u != 0" \
              % (tc, totalElementsPerp, state["NumLoadsPerpendicular%s"%tc]))
        return False

    if (tc == "A" or tc == "B") and state["enableGLTr%s"%tc]:
      state["NumLoadsCoalesced%s"%tc], state["NumLoadsPerpendicular%s"%tc] = state["NumLoadsPerpendicular%s"%tc], state["NumLoadsCoalesced%s"%tc]

    # Generalized nlc = 1 case
    idxWG = 0 if tc == 'A' else 1
    totalLoadsNeeded = (state["MacroTile%s"%tc] * depthU) // (state["GlobalReadVectorWidth%s"%tc] * state["WavefrontSize"])
    MT = state["MacroTile%s"%tc]
    numWaves = state["NumThreads"] // state["WavefrontSize"]
    if state["UseGeneralizedNLCOne%s"%tc]:
      if (totalLoadsNeeded % numWaves) != 0:
        reject(state, printRejectionReason, "GNLC%s: totalLoadsNeeded (%u) %% numWaves (%u) != 0"%(tc, totalLoadsNeeded, numWaves))
      state["NumTotalPackedLoads%s"%tc] = totalLoadsNeeded // numWaves
      state["NumLoadsPerpendicular%s"%tc] = state["NumTotalPackedLoads%s"%tc]
      state["NumLoadsCoalesced%s"%tc] = 1
    else:
      state["NumTotalPackedLoads%s"%tc] = -1

    if state["ProblemType"]["TLU%s"%tc]:
      state["LSC%s"%tc] = state["MacroTile%s"%tc] // state["NumLoadsCoalesced%s"%tc]
      state["LSP%s"%tc] = int(math.ceil(float(depthU) / state["NumLoadsPerpendicular%s"%tc]))
    else:
      state["LSC%s"%tc] = int(math.ceil(float(depthU) / state["NumLoadsCoalesced%s"%tc]))
      state["LSP%s"%tc] = state["MacroTile%s"%tc] // state["NumLoadsPerpendicular%s"%tc]

    if state["WaveSeparateGlobalRead%s"%tc] == 1:
      state["LSP%s"%tc] = roundupRatio(state["LSP%s"%tc], state["NumThreads"] // state["WavefrontSize"])
    elif state["WaveSeparateGlobalRead%s"%tc] == 2:
      state["LSP%s"%tc] = state["NumThreads"] // state["WavefrontSize"]

    return True


  ##############################################
  # check and calculate Wave Separate Global Read
  @staticmethod
  def checkAndAssignWaveSeparateGlobalRead(state, tc, printRejectionReason: bool):
    # check can we use WaveSeparateGlobalRead
    numOfWaves = state["NumThreads"] // state["WavefrontSize"]
    if state["WaveSeparateGlobalRead%s"%tc]:
      if state["ProblemType"]["TLU%s"%tc] and (state["_DepthU%s"%tc] > 0) and (state["_DepthU%s"%tc] % numOfWaves != 0):
        reject(state, printRejectionReason, "didn't support WaveSeparateGlobalRead when DepthU is not multiple of wave %u in TLU%s" % (state["_DepthU%s"%tc], tc))
      if not state["ProblemType"]["TLU%s"%tc] and (state["MacroTile%s" % tc] % numOfWaves != 0):
        reject(state, printRejectionReason, "didn't support WaveSeparateGlobalRead when MacroTile is not multiple of wave %u in TLU%s" % (state["MacroTile%s"%tc], tc))


  ########################################
  # determine can we use VgprForLocalReadPacking
  @staticmethod
  def isVgprForLocalReadPackingDoable(state, isaInfoMap: Dict[str, IsaInfo]):
    isa = tuple(state["ISA"])
    doable = True
    # MatrixInstruction only
    if not state["EnableMatrixInstruction"]:
      doable = False
    # only for HasEccHalf
    if not isaInfoMap[isa].archCaps["HasEccHalf"]:
      doable = False
    # only for PLR>=1 (except for DTVA+B)
    if state["PrefetchLocalRead"] < 1 and not (state["DirectToVgprA"] and state["DirectToVgprB"]):
      doable = False
    # only for 1 or 2 byte input (numRegister < 1)
    if state["ProblemType"]["DataType"].numRegisters() >= 1:
      doable = False
    return doable

  ########################################
  # determine if current datatype can support DirectToVgpr
  @staticmethod
  def isDirectToVgprSupportDataType(state):
    return (state["ProblemType"]["DataType"].isSingle() or state["ProblemType"]["DataType"].isDouble() or state["ProblemType"]["DataType"].isComplex() or \
            state["ProblemType"]["DataType"].isHalf() or state["ProblemType"]["DataType"].isBFloat16() or state["ProblemType"]["DataType"].isInt8()) or \
            state["ProblemType"]["DataType"].is8bitFloat()

  ########################################
  # determine can we use DirectToVgpr
  @staticmethod
  def isDirectToVgprDoable(state, tc, printRejectionReason: bool, isaInfoMap: Dict[str, IsaInfo]):
    numBytes = state["ProblemType"]["MacDataType%s"%tc].numBytes()
    numBytesGR = state["ProblemType"]["DataType%s"%tc].numBytes()
    isSwizzle = state["ProblemType"]["SwizzleTensor%s"%tc]

    # With MatrixInstruction only
    if not state["EnableMatrixInstruction"] :
      reject(state, printRejectionReason, "DirectToVgpr is for MatrixInstruction only")
      return False

    if state["LocalReadVectorWidth%s" % tc] < state["MIInputPerThread"]:
      reject(state, "LocalReadVectorWidth < MIInputPerThread %d" % state["MIInputPerThread"])
      return False

    # disable the following combinations for initial implementation
    # TODO: enable them (for pure DTV)
    if (state["LocalSplitU"] != 1) and (not state["ProblemType"]["TLU%c"%tc]) and (not isSwizzle):
      reject(state, printRejectionReason, "Non-Swizzled DirectToVgpr + LSU + TLU=False has not been enabled yet(tentative)")
      return False

    if state["DirectToVgprA"] and state["DirectToVgprB"]:
      # change the following parameter values
      state["PrefetchGlobalRead"] = 1
      state["ExpandPointerSwap"] = False
      state["1LDSBuffer"] = 0
      state["PrefetchLocalRead"] = 0
      # So far, DTVA + DTVB does not perform well (waitcnt is not ideal).
      # Disable it for now (TODO: improve waitcnt and re-enable)
      # Exception: allow if enableGLTrA or enableGLTrB are set; this still provides better performance than enabling only one side
      if not (state["enableGLTrA"] or state["enableGLTrB"]):
        reject(state, printRejectionReason, "DirectToVgprA + DirectToVgprB disabled")
        return False

    # DTV + input type conversion
    if state["ProblemType"]["DataType%s"%tc] != state["ProblemType"]["MacDataType%s"%tc]:
      if not state["ConvertAfterDS"]:
        reject(state, printRejectionReason, "DirectToVgpr%s + input conversion + ConvertAfterDS=False not supported"%(tc))
        return False

    # check if the DataType can support DirectToVgpr
    if not Solution.isDirectToVgprSupportDataType(state):
      reject(state, printRejectionReason, "no DirectToVgpr support for this input data type")
      return False

    # Does not work with TLU = False and PrefetchLocalRead = 0
    if (not state["ProblemType"]["TLU%c"%tc]) and state["PrefetchLocalRead"] == 0 and not (state["DirectToVgprA"] and state["DirectToVgprB"]):
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports TLU%c = False and PrefetchLocalRead = 0"%(tc, tc))
      return False

    # Does not work with TLU = False and CGEMM/DGEMM/DGEMM (not supported)
    if (not state["ProblemType"]["TLU%c"%tc]) and (state["ProblemType"]["MacDataType%s"%tc].isDouble() or \
        state["ProblemType"]["MacDataType%s"%tc].isComplex()):
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports TLU%c = False + S/C/D/ZGEMM"%(tc, tc))
      return False

    if numBytesGR * state["GlobalReadVectorWidth%c"%tc] < 4:
      # no support for DTV + numBytesGR * GlobalReadVectorWidth< 4
      reject(state, printRejectionReason, "DirectToVgpr%c does not support TLU%c + numByte * GlobalReadVectorWidth%c < 4"%(tc, tc, tc))
      return False

    if numBytes < 4:
      # numBytes < 4 case
      if state["ProblemType"]["TLU%c"%tc] and not state["enableGLTr%c"%tc]:
        # use pack logic (with v_perm) same as local read (only if VgprForLocalReadPacking is doable)
        if not Solution.isVgprForLocalReadPackingDoable(state, isaInfoMap):
          reject(state, printRejectionReason, "Does not meet the requirement for DirectToVgpr%c + TLU%c + numByte < 4"%(tc, tc))
          return False
        # force ClusterLocalRead=1 for DTV + pack -- the pair follows, so one answer stands
        state["ClusterLocalRead"] = 1
        setPerOperandUnderLoopModel(state, "ClusterLocalRead", 1)
    else:
      # numBytes >= 4 case
      if state["ProblemType"]["TLU%c"%tc] and state["MIInputPerThread"] > 1:
        # no support for numBytes >= 4 + MIInputPerThread > 1
        reject(state, printRejectionReason, "DirectToVgpr%c does not support TLU%c+ numByte >= 4 + MIInputPerThread > 1"%(tc, tc))
        return False

    # MatrixInstBM,BN check
    #  for A, MatrixInstBN should be 1
    #  for B, MatrixInstBM should be 1
    # This is to limit the number of Vgpr
    if tc == 'A' and not (state['MatrixInstBN'] == 1):
      reject(state, printRejectionReason, "MatrixInstBN should be 1 for DirectToVgprA. Current value is %d"%(state['MatrixInstBN']))
      return False
    if tc == 'B' and not (state['MatrixInstBM'] == 1):
      reject(state, printRejectionReason, "MatrixInstBM should be 1 for DirectToVgprB. Current value is %d"%(state['MatrixInstBM']))
      return False

    # Does not work with WaveSeparateGlobalRead
    if state["WaveSeparateGlobalRead%c"%tc]:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports WaveSeparateGlobalRead%c"%(tc, tc))
      return False

    # Does not work with TLU + VectorWidth != GlobalReadVectorWidth (VW = 2 + GRVW = 1 or VW = 1 + GRVW = 2 does not work)
    if state["ProblemType"]["TLU%c"%tc] and (state["VectorWidth%s"%tc] != state["GlobalReadVectorWidth%c"%tc]) and (not state["enableGLTr%s"%tc]):
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports TLU + VectorWidth%s(=%u) != GlobalReadVectorWidth%c(%u)"%(tc, tc, state["VectorWidth%s"%tc], tc, state["GlobalReadVectorWidth%c"%tc]))
      return False

    # Does not work with TLU=False and NumLoadsCoalesced != DepthU//(MatrixInstK*GRVW*LSU//MIInputPerThread)
    if (not state["ProblemType"]["TLU%c"%tc]) and \
        state["NumLoadsCoalesced%c"%tc] != state["DepthU"] // (state["MatrixInstK"] * state["GlobalReadVectorWidth%c"%tc] * state["LocalSplitU"] // state["MIInputPerThread"]):
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports TLU=False and NumLoadsCoalesced%c != DepthU//(MatrixInstK*GlobalReadVectorWidth*LocalSplitU//MIInputPerThread(=%u))"%(tc, tc, state["MIInputPerThread"]))
      return False

    # Does not work with enableGLTr and GRVW != 8
    if state["enableGLTr%c"%tc] and state["GlobalReadVectorWidth%c"%tc] != 8:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports enableGLTr%c and GlobalReadVectorWidth != 8"%(tc, tc))
      return False

    # TLU=False or enableGLTr case, need GlobalReadVectorWidth == LocalReadVectorWidth.
    # A swizzled tensor is exempt: it never goes through LDS, so LocalReadVectorWidth
    # describes reads that do not happen. Its operand comes from LRVW/GRVW consecutive
    # swizzle blocks instead.
    if ((not state["ProblemType"]["TLU%c"%tc]) or state["enableGLTr%c"%tc]) and \
       state["GlobalReadVectorWidth%c"%tc] != state["LocalReadVectorWidth%s"%tc] and \
       not (state["ProblemType"]["SwizzleTensor%c"%tc] and \
            state["LocalReadVectorWidth%s"%tc] % state["GlobalReadVectorWidth%c"%tc] == 0):
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports TLU=False GlobalReadVectorWidth%c(%u) != LocalReadVectorWidth(%u)"%(tc, tc, state["GlobalReadVectorWidth%c"%tc], state["LocalReadVectorWidth%s"%tc]))
      return False

    # Does not work with SIA<3
    if state["_ScheduleIterAlg"] < 3:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports ScheduleIterAlg < 3"%(tc))
      return False

    # Does not work with InnerUnroll>1
    if state["InnerUnroll"]>1:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports InnerUnroll>1"%(tc))
      return False

    # Reject TLU = UnrollMajorLDS
    if state["ProblemType"]["TLU%c"%tc] == state["UnrollMajorLDS%c"%tc]:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports TLU%c = UnrollMajorLDS%c"%(tc, tc, tc))
      return False

    # does not work with UnrollLoopSwapGlobalReadOrder
    if state["UnrollLoopSwapGlobalReadOrder"]:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports UnrollLoopSwapGlobalReadOrder"%(tc))
      return False

    # does not work with PGR>=2 + EPS
    if state["PrefetchGlobalRead"] >= 2 and state["ExpandPointerSwap"]:
      # force EPS=0 and continue
      state["ExpandPointerSwap"] = False

    # does not work with Sparse
    if state["ProblemType"]["Sparse"]:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports Sparse"%(tc))
      return False

    # for DTVA/DTVB, does not work with PGR0
    if state["PrefetchGlobalRead"] == 0:
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports PrefetchGlobalRead == 0."%(tc))
      return False

    # for DTVA, does not work with NN and TLDS0
    if tc == 'A' and state["TransposeLDS"] == 0 and (not state["ProblemType"]["TransposeA"] and not state["ProblemType"]["TransposeB"]):
      reject(state, printRejectionReason, "DirectToVgpr%c does not supports NN case with TransposeLDS == 0."%(tc))
      return False

    # for DTVA, does not work with TT and Tail-loop
    if tc == 'A' and (state["ProblemType"]["TransposeA"] and state["ProblemType"]["TransposeB"]):
        # Use AssertSummationElementMultiple (BoundSizeMultiple in predicates) to exclude failed tail-loop cases
        state["AssertSummationElementMultiple"] = max(state["AssertSummationElementMultiple"], state["DepthU"])

    # for DTVB, does not work with NN and Tail-loop
    if tc == 'B' and (not state["ProblemType"]["TransposeA"] and not state["ProblemType"]["TransposeB"]):
        # Use AssertSummationElementMultiple (BoundSizeMultiple in predicates) to exclude failed tail-loop cases
        state["AssertSummationElementMultiple"] = max(state["AssertSummationElementMultiple"], state["DepthU"])

    # Does not work with DirectToLDS
    # -> this will be checked after DirectToLDS doable check is done

    return True

  ########################################
  # determine can we use DirectToLds
  @staticmethod
  def isDirectToLdsDoable(state, tc, isaInfoMap, printRejectionReason: bool):
    isa = state["ISA"]

    if state["UseSubtileImpl"]:
      return True

    if not isaInfoMap[isa].asmCaps["HasDirectToLds"]:
      reject(state, printRejectionReason, "DirectToLds not supported on ISA %s" % (isa,))
      return False

    # x4 support for directToLds
    canDTLx4 = isaInfoMap[isa].asmCaps["HasDirectToLdsx4"]

    # numelements_perlane = 4/numBytes
    # TN with transposeLDS feature should work as long as state["AssertSummationElementMultiple"] % (numelements_perlane*2) = 0
    #                                                     state["AssertSummationElementMultiple"] % (numelements_perlane*4) = 0

    #NT
    # use only for f32 & DGEMM and TLU = 1
    #TN
    # use for all precisions with TransposeLDS=1

    if tc in ["MXSA", "MXSB"]:
      numBytesAB = 1
    else:
      numBytesAB = state["ProblemType"]["DataType%s"%tc].numBytes()
    numBytesPerLoad = state["GlobalReadVectorWidth%s"%tc] * numBytesAB

    # x2 DTL is not supported
    if numBytesPerLoad == 8:
      printWarning("can't use DirectToLds with b64 buffer load, using non DirectToLds version instead")
      return False

    if numBytesPerLoad == 16 and not canDTLx4:
      reject(state, printRejectionReason, "b128 DirectToLds not supported")
      return False

    if numBytesPerLoad < 4:
      reject(state, printRejectionReason, "DirectToLds not supported for loads less than 32bits")
      return False

    if tc in ["MXSA", "MXSB"]:
      # MXSA/B case, check numBytesPerLoad only
      return True

    MT = state["MacroTile0"] if tc == 'A' else state["MacroTile1"]

    if (MT & (MT-1)) != 0 and not state["UseGeneralizedNLCOne%s"%tc]: # Check of MT not power of 2
      # so far, numBytesAB<=4 case, TLU=False only (continue with False)
      if (numBytesAB <= 4) and state["ProblemType"]["TLU%c"%tc]:
        return False

    # so far MFMA only (TODO: enable non MFMA case)
    if not state["EnableMatrixInstruction"]:
      reject(state, printRejectionReason, "DirectToLds is for MatrixInstruction only for now (tentative)")
      return False

    # ToDo: Review def of lrvw and this check
    # DTL + LocalReadVectorWidth > MIInputPerThread does not work
    # Need support for TailLoop
    if not state["ProblemType"]["Sparse"] and not(state["ProblemType"]["MacDataType%s"%tc].is8bitFloat() and (state["MatrixInstK"] == 64 or state["MatrixInstK"] == 128)):
      if state["LocalReadVectorWidth%s"%tc] > state["MIInputPerThread"]:
        reject(state, printRejectionReason, "DirectToLds does not work with LocalReadVectorWidth > MIInputPerThread")
        return False

    if state["NumThreads"] % state["WavefrontSize"] != 0:
      reject(state, printRejectionReason, "can't use DirectToLds for NumThreads % WavefrontSize != 0")
      return False

    if state["ProblemType"]["TLU%c"%tc] == state["UnrollMajorLDS%c" % tc]:
      printWarning("can't use DirectToLds for TLU%c == UnrollMajorLDS%c, using nonDirectToLds version instead"%(tc, tc))
      return False

    # avoid picking x2&x4 for precisions < f32/f64 in [ProblemType][TLU] == TRUE
    if not state["EnableMatrixInstruction"]:
      if state["GlobalReadVectorWidth%c"%tc] * numBytesAB * state["WavefrontSize"] > 256:
        reject(state, printRejectionReason, "can't use DirectToLds for not EnableMatrixInstruction and GlobalReadVectorWidth%c * bpe%c * WavefrontSize > 256"%(tc,tc))
        return False

    if state["WaveSeparateGlobalRead%c" % tc]:
      if state["LSC%c"%tc] * state["LSP%c"%tc] * numBytesAB != state["WavefrontSize"] * state["GlobalReadVectorWidth%c"%tc] * numBytesAB:
        reject(state, printRejectionReason, "can't use DirectToLds for LSC%c and LSP%c * bpe!= WavefrontSize * GlobalReadVectorWidth%c * bpe%c > 4"%(tc, tc, tc, tc))
        return False
      if state["WaveSeparateGlobalRead%c" % tc] == 2:
        reject(state, printRejectionReason, "can't use DirectToLds for WSGR%s = 2"%(tc))
        return False
    elif not state["UseGeneralizedNLCOne%s"%tc]:
      if state["LSC%c"%tc] * state["LSP%c"%tc] * numBytesAB != state["NumThreads"] * state["GlobalReadVectorWidth%c"%tc] * numBytesAB:
        reject(state, printRejectionReason, "can't use DirectToLds for LSC%c and LSP%c * bpe != NumThreads * GlobalReadVectorWidth%c * bpe%c > 4"%(tc, tc, tc, tc))
        return False

    # so far, DirectToLds does not work with LRVW=2
    if state["LocalReadVectorWidth%s"%tc] == 2:
      reject(state, printRejectionReason, "can't use DirectToLds for LocalReadVectorWidth == 2")
      return False

    # Does not work with (NumLoadsCoalesced>1 and UseInstOffsetForGRO) + DGEMM
    if state["ProblemType"]["MacDataType%s"%tc].isDouble() and \
      (state["NumLoadsCoalesced%c"%tc] > 1 and state["UseInstOffsetForGRO"]):
      reject(state, printRejectionReason, "DirectToLds%c does not supports NumLoadsCoalesced%c > 1 and UseInstOffsetForGRO for dgemm"%(tc, tc))
      return False

    # Does not work with NumLoadsCoalesced>1 + ZGEMM
    if state["ProblemType"]["MacDataType%s"%tc].isDoubleComplex() and state["NumLoadsCoalesced%c"%tc] > 1:
      reject(state, printRejectionReason, "DirectToLds%c does not supports NumLoadsCoalesced%c > 1 for zgemm"%(tc, tc))
      return False

    # DirectToLds does not work with TLU=False and bpe > bpr and DepthU//NumLoadsCoalesced < 8
    # bpe > bpr case, Lower and upper 4 bytes elements are stored separately.
    # if TLU=False and DepthU//NumLoadsCoalesced is smaller than lower block size (8 elements),
    # current offset swap logic does not work
    if (not state["ProblemType"]["TLU%c"%tc]) and state["ProblemType"]["MacDataType%s"%tc].numRegisters() > 1 and \
       state["_DepthU%s"%tc] // state["NumLoadsCoalesced%c"%tc] < 8:
      reject(state, printRejectionReason, "DirectToLds%c does not work with TLU=False and bpe > bpr and DepthU//NumLoadsCoalesced%c < 8"%(tc, tc))
      return False

    # TODO: Currently DTL with input types of different size is not support. There are functional issues
    # This needs to be fixed.
    if state["ProblemType"]["DataType%s"%tc].numBytes() != state["ProblemType"]["MacDataType%s"%tc].numBytes():
      reject(state, printRejectionReason, "DirectToLds%s with conversion to different sized data types is not supported"%tc)
      return False

    # DTL + input type conversion
    if state["ProblemType"]["DataType%s"%tc] != state["ProblemType"]["MacDataType%s"%tc]:
      if not state["ConvertAfterDS"]:
        reject(state, printRejectionReason, "DirectToLds%s + input conversion + ConvertAfterDS=False not supported"%(tc))
        return False

    return True

  @staticmethod
  def getDivisorName(state, tC):
    if state["GlobalReadCoalesceGroup{}".format(tC)]:
      if state["GlobalReadCoalesceVector{}".format(tC)]:
        divisorName = "LVC{}".format(tC)
      else:
        # Fractional load use the more accurate lsc, multiply by VW later
        divisorName = "LSC{}".format(tC)
    else:
      if state["GlobalReadCoalesceVector{}".format(tC)]:
        divisorName = "LSP{}".format(tC)
      else:
        divisorName = "LVP{}".format(tC)
    return divisorName

  @staticmethod
  def _declaredCustomKernelOccupancy(state: dict) -> int:
    """The CUOccupancy a custom kernel's logic entry declares, else -1.

    Custom kernels skip code generation, so their occupancy comes from the logic
    file (or, for gfx9, from the resources of their .s; see
    KernelWriterAssembly.getSourceFileString). Generated kernels always derive
    theirs: -1 here, set by the kernel writer.
    """
    occ = state.get("CUOccupancy", -1)
    if isCustomKernelConfig(state) and isinstance(occ, int) and not isinstance(occ, bool) and occ > 0:
      return occ
    return -1

  @staticmethod
  def _assignCustomKernelParameters(state: dict) -> None:
    """Minimal parameter setup for handwritten custom kernels.

    These kernels carry their own argument layout and don't go through the
    full assignDerivedParameters validation (which would reject them for
    missing MatrixInstruction, etc.).

    Args:
      state: Solution state carrying a "CustomKernel" block. Mutated in place.

    Returns:
      None.

    Raises:
      RuntimeError: If a macrotile component is supplied by neither the
        CustomKernel block nor the consuming logic file, or if the solution
        can split K (GlobalSplitU other than 0 or 1) but its grid launches one
        GSU slice per tile.
    """
    customKernelState = state["CustomKernel"]

    # CustomKernels.py derives the macrotile from MatrixInstruction / MIWaveTile
    # in custom.config, then from an MTxxx token in the kernel name. Any kernel
    # that has neither infers 0 and must not overwrite
    # the tile the consuming logic file already states. MacroTile0 == 0 reaches
    # ContractionProblemGemm::getNumTiles() as an integer divide by zero, so
    # dense enumeration (--algo_method 1) dies with SIGFPE as soon as that
    # solution is costed. Kernels that already encode MT in the name
    # or declare MI in custom.config are unchanged.
    macrotile = list(customKernelState.get("macrotile") or [])
    macrotile += [0] * (3 - len(macrotile))
    for i, key in enumerate(("MacroTile0", "MacroTile1", "DepthU")):
      value = macrotile[i] if macrotile[i] > 0 else state.get(key, 0)
      if not isinstance(value, int) or value <= 0:
        raise RuntimeError(
          f"Custom kernel '{customKernelState.get('name', '?')}' has no usable {key}: it is absent "
          f"from the kernel's custom.config, the kernel name encodes no MTxxx token, "
          f"and the consuming logic file does not supply one.")
      macrotile[i] = value
      state[key]   = value
    # Keep the block the C++ runtime deserializes in step with the solution:
    # ContractionSolution reads customKernel.macrotile directly for custom-kernel
    # tile and workspace sizing.
    customKernelState["macrotile"] = macrotile

    # A split-K kernel reduces into D only once every GSU slice of a tile has
    # arrived, so a grid sized from tile counts alone would return success with D
    # unwritten. GSU and persistent grids account for the split themselves.
    # GlobalSplitU -1 lets the runtime pick a split above 1.
    gsu = state.get("GlobalSplitU", 1)
    grid = customKernelState.get("grid", [])
    oneSlicePerTile = all(
      g in ("One", "TilesX", "TilesY", "Batch", "TilesXY", "TilesXYBatch",
            "RocRollerStreamK") for g in grid)
    if gsu not in (0, 1) and oneSlicePerTile:
      raise RuntimeError(
        f"Custom kernel '{customKernelState.get('name', '?')}' runs with GlobalSplitU "
        f"{gsu}, but its CustomKernel grid {grid} launches one GSU slice per tile; use TilesYGSU "
        f"or TilesXYBatchGSU.")
    # The same grid cannot honor a runtime GSU override either; clearing the flag
    # rejects one during solution selection instead of failing at launch.
    if oneSlicePerTile:
      state.setdefault("InternalSupportParams", {})["SupportUserGSU"] = False

    # The three rocRoller Stream-K pieces have to travel together. A kernarg
    # without the grid and workspace, or a grid without the kernargs, makes
    # the host size a flag region the kernel does not own.
    skArgs = [a.get("semantic") for a in (customKernelState.get("args") or [])
              if str(a.get("semantic", "")).startswith("RR_SK")]
    skGrid = any(g == "RocRollerStreamK" for g in grid)
    skWorkspace = customKernelState.get("workspaceType") == "RocRollerStreamK"
    if skArgs or skGrid or skWorkspace:
      if not (skArgs and skGrid and skWorkspace):
        raise RuntimeError(
          f"Custom kernel '{customKernelState.get('name', '?')}' mixes rocRoller Stream-K "
          f"pieces: grid {grid}, workspaceType {customKernelState.get('workspaceType')!r}, "
          f"RR_SK arguments {skArgs}. The RocRollerStreamK grid, the "
          f"RocRollerStreamK workspace and the RR_SK kernargs are one kernel.")

    # Derive _GlobalAccumulation from GlobalSplitUAlgorithm so the C++
    # runtime sees a non-zero sizeMapping.globalAccumulation for GSU>1
    # solutions.  Without this the legacy beta-only kernel
    # (`Cijk_<dT>_BiasS`) was launched and not found in the library.
    state["_GlobalAccumulation"]    = None
    if requiresPartialReduction(state):
      state["_GlobalAccumulation"] = 'PartialsBuffer'
    elif state.get("GlobalSplitUAlgorithm", "") == 'SingleBuffer':
      computeName = state["ProblemType"]["ComputeDataType"].toName()
      if computeName != state["ProblemType"]["DestDataType"].toName():
        state["_GlobalAccumulation"] = 'SingleBuffer'
    elif state.get("GlobalSplitUAlgorithm", "") == 'MultipleBuffer':
      state["_GlobalAccumulation"] = 'MultipleBuffer'
    elif state.get("GlobalSplitUAlgorithm", "") == 'MultipleBufferSingleKernel':
      state["_GlobalAccumulation"] = 'MultipleBufferSingleKernel'
    state["CUOccupancy"]            = Solution._declaredCustomKernelOccupancy(state)
    state["MathClocksUnrolledLoop"] = 0
    state["PackedC0IndicesX"] = []
    state["ThreadTile0"] = 0
    state["ThreadTile1"] = 0
    state["NumThreads"] = (customKernelState["threads"][0] * customKernelState["threads"][1]
                           * customKernelState["threads"][2])

    numElementsPerWorkGroup = state["MacroTile0"] * state["MacroTile1"]
    state["NumElementsPerThread"] = numElementsPerWorkGroup // state["NumThreads"]

    state["DirectToLdsA"] = state["DirectToLds"] == 1 or state["DirectToLds"] == 2
    state["DirectToLdsB"] = state["DirectToLds"] == 1 or state["DirectToLds"] == 3

    # Nothing else computes a handwritten kernel's workspace, and the host reads
    # the decision off the CustomKernel block alone (requiredWorkspaceSize only
    # consults sizeMapping for generated kernels).  A non-atomic Stream-K kernel
    # that declares none would launch against a zero-byte buffer and fault on its
    # first partial-tile store.  Derive it from the accumulation mode chosen
    # above, sized like assignDerivedParameters' computeBytes.  custom.config's
    # own ProblemType is advisory -- LibraryIO overwrites it with the logic
    # file's -- so read the type from state.  An explicit declaration wins.
    if customKernelState.get("workspaceType", "None") == "None" \
       and state["_GlobalAccumulation"] == 'PartialsBuffer':
      customKernelState["workspaceType"]          = "StreamKWithReduction"
      customKernelState["workspaceSizePerElemC"]  = int(
        state["ProblemType"]["ComputeDataType"].numBytes())

    state["_WorkspaceSizePerElemC"] = customKernelState.get("workspaceSizePerElemC", 0)
    state["_WorkspaceSizePerElemBias"] = 0
    if state["ProblemType"]["UseBias"] and state["ProblemType"]["Gradient"]:
      state["_WorkspaceSizePerElemBias"] = customKernelState.get("workspaceSizePerElemBias", 0)

    mi = state.get("MatrixInstruction", [])
    state.setdefault("EnableMatrixInstruction", isinstance(mi, list) and len(mi) >= 4)

    if state["EnableMatrixInstruction"]:
      wavefrontSize = state.get("WavefrontSize", 64)
      macrotile = [state["MacroTile0"], state["MacroTile1"]]
      waveGroup, waveTile = deriveWaveParams(mi, state["NumThreads"], macrotile, wavefrontSize)
      if "MIWaveTile" not in state:
        state["MIWaveTile"] = waveTile
      if "MIWaveGroup" not in state or state["MIWaveGroup"] == [0, 0]:
        state["MIWaveGroup"] = waveGroup
    else:
      state.setdefault("MIWaveTile", [0, 0])
      state["MIWaveGroup"] = [0, 0]

    state["LocalSplitU"] = 1
    state["GlobalReadVectorWidthA"] = 1
    state["GlobalReadVectorWidthB"] = 1
    state["StoreVectorWidth"] = 1

  ########################################
  # Separate from assignDerivedParameters so it can run even when that returns
  # early, which it does for solutions loaded from pre-tuned logic files
  # carrying AssignedDerivedParameters=True. Those predate PLSIN and lack the
  # key, so an inline gate never ran for them and the fused store never reached
  # the shipped library. Called from both paths, PLSIN eligibility becomes a
  # function of the solution alone rather than of how it was loaded.
  @staticmethod
  def assignPostLoopStoreInNll(state):
    # Absent on solutions tuned before PLSIN existed. Defaulting True is safe
    # because the gate only ever auto-disables: anything ineligible is turned
    # back off below.
    if "PostLoopStoreInNll" not in state:
      state["PostLoopStoreInNll"] = True

    # The fused post-loop store has no peer D store (OutputPeerD adds it to the regular epilogue).
    if state["ProblemType"].get("OutputPeerD", False):
      state["PostLoopStoreInNll"] = False
      return

    isa = tuple(state["ISA"])

    if state["PostLoopStoreInNll"]:
      # fp8 joins fp4 here: the fused store is built for both (see
      # plsinStoreDataTypes). Block scheduling does not follow -- it hangs off
      # isMxf4SubtilePath, which stays fp4-only.
      isMxIn = plsinStoreDataTypes(state)
      import rocisa
      supportsPairedStore = rocisa.archCapsForIsa(isa)["SupportsSubtilePairedStore"]
      # _emit16bitSubtilePairedStore needs HPA on wave64 and cannot run on the
      # StreamK workspace accumulation paths. The dest type goes through
      # plsinDataTypes rather than being spelled out, so this cannot drift from
      # the gate that decides whether the emit side builds anything: a half dest
      # satisfies the paired store but not the gate, and resolving True for it
      # would allocate sgprPostLoopFusedStore -- renumbering every later SGPR --
      # for a store that is then never built.
      pairedStoreAvailable = (
        plsinStoreDataTypes(state) and
        state["ProblemType"]["HighPrecisionAccumulate"] and
        state["WavefrontSize"] != 32 and
        state["_GlobalAccumulation"] not in ("MultipleBufferSingleKernel", "MultipleBuffer")
      )
      # Barrier-free-store precondition: only StoreRemapVectorWidth>0 puts an
      # s_barrier *inside* the ds_bpermute paired store (LDS remap + barriers) and
      # uses an entirely different store mechanism, so it stays excluded.
      barrierFreeStore = (
        state["StoreRemapVectorWidth"] == 0
      )
      # StreamK support: only the non-atomic reduction (SK3/4/5) is eligible.
      streamKAtomicFree = not (isStreamK(state) and state["StreamKAtomic"])
      # Spill tiles: MIWaveTile product > 64 parks extra accumulators in arch
      # VGPRs. Full Weave-without-lend cannot coexist with those spills (live
      # A/B tiles + store temps + spilled accs exceed the occ-1 256 arch-VGPR
      # budget). Large-MT Weave instead lends K=0 A/B after the last K=0 MFMA
      # and weaves last-K MFMAs into the store using those holes. Lend keeps
      # every terminal MFMA in-loop. Enable PLSIN Weave for macrotiles larger
      # than 256x256 (MT256x320 / MIWT [8,10] and MT320x256 / MIWT [10,8]).
      # MIWaveTile is only present for EnableMatrixInstruction solutions.
      miwt = state.get("MIWaveTile")
      largeTileLend = (int(state.get("MacroTile0", 0)) > 256
                       or int(state.get("MacroTile1", 0)) > 256)
      spillFree = bool(miwt) and len(miwt) == 2 and (
          (miwt[0] * miwt[1] <= 64) or largeTileLend)
      # Store-footprint fit: large asymmetric tiles (min>=4 and max>=14) overflow
      # the arch-VGPR budget and emit out-of-range v>=256.
      storeFitsVgpr = not (bool(miwt) and len(miwt) == 2 and
                           min(miwt[0], miwt[1]) >= 4 and max(miwt[0], miwt[1]) >= 14)
      # MX-block-scaled fp4 extreme skews ([2,16]/[16,2]) overflow the 102-SGPR
      # gfx9 ceiling; auto-disable just those.
      mxBlockScaled = bool(state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"])
      mxBlockScaleSgprFits = not (mxBlockScaled and bool(miwt) and len(miwt) == 2 and
                                  min(miwt[0], miwt[1]) <= 2 and max(miwt[0], miwt[1]) >= 16)
      # Hard structural: the fused store literally cannot be emitted. ALWAYS enforced.
      # LocalSplitU: the fused store writes D from inside the No-Load Loop, but
      # under LocalSplitU what a wave holds there is a partial sum over its own
      # K slice -- the value only becomes D after the cross-group reduction,
      # which is strictly post-loop. So the store cannot be hoisted into the
      # loop at all, and the post-loop arm handles it.
      # Read defensively, like the PostLoopStoreInNll key above: this gate also
      # runs for pre-tuned solutions loaded from logic files, where the state is
      # whatever the file carried. An absent key means no split.
      structuralFail = ((not isMxIn)
                        or (state.get("LocalSplitU", 1) > 1)
                        or (not state["UseSubtileImpl"])
                        or (not supportsPairedStore)
                        or (not state["EnableMatrixInstruction"])
                        or (state["PrefetchGlobalRead"] < 1)
                        or (not state["BufferStore"])
                        or (not pairedStoreAvailable)
                        or (not streamKAtomicFree)
                        or (not barrierFreeStore))
      # The fused store is held off MX-scaled fp8 at PrefetchGlobalRead 1. What
      # it is really held off is the multi-DU unroll, and PGR is how that is
      # asked: a multi-DU kernel is rejected outright at PGR2
      # (assignProblemIndependentDerivedParameters: "Multi-DU ... is
      # incompatible with PrefetchGlobalRead=2"), so PGR2 is single-DU by
      # construction and PGR1 is where multi-DU lives.
      #
      # Multi-DU splits the unroll: a data tensor's per-uid depth (_DepthUA/B)
      # is half the loop DepthU, so one loop iteration stages its operands in
      # two chunks. 48 of the 56 shipped DepthU-256 geometries are multi-DU,
      # and with this hold removed 16 of the 91 fused DepthU-256 solutions
      # offered for an MXFP8 problem failed verification, while every fused
      # DepthU-128 solution and every unfused DepthU-256 solution was clean.
      # Four of the multi-DU geometries also need 264 VGPRs against the 256 cap,
      # which judgeRegisterBudget refuses outright rather than emitting as a
      # dropped shell, so fusing them fails the library build.
      #
      # Held on PGR rather than on DepthU because depth is not what breaks.
      # Rebuilding the eight shipped DepthU-256 geometries that are single-DU at
      # PGR2 -- the only way past the multi-DU rejection -- gives 16 fused
      # DepthU-256 kernels that verify clean across four MXFP8 shapes, 900
      # solution checks with no failure and the same norm error as every
      # unfused solution beside them. So a DepthU-256 fp8 kernel tuned at PGR2
      # may fuse, while a DepthU-128 one is never held by this: DepthU 128
      # cannot be PGR1 for MX-scaled fp8 at all, because without the PGR2
      # dual-period scale split a scale local read covers two K-tiles and
      # derivation then demands DepthU % (2 * MatrixInstK) == 0.
      #
      # Every shipped MXFP8 entry answers as it did to the depth hold this
      # replaces -- DepthU 128 at PGR2 fuses, DepthU 256 at PGR1 does not -- so
      # the library's fused set does not move.
      #
      # Read with a default, as DepthU was: the gate also runs on sparse states,
      # and an unknown PGR is not a reason to hold.
      fp8In = plsinFp8Operand(state)
      fp8PgrFits = (not fp8In) or state.get("PrefetchGlobalRead", 2) >= 2
      # gfx950 holds one 131072-register unified VGPR file per CU, so an
      # N-thread workgroup is allowed 131072/N registers per thread: 512 at four
      # waves, which is above the 256 architectural cap and so never binds, and
      # exactly 256 at eight. An MT256x256 MIWaveTile [8,4] kernel already
      # spends 128 of those on accumulators, which leaves the fused store's arch
      # registers (152 measured) over the budget -- judgeRegisterBudget then
      # returns its occupancy verdict, the kernel is emitted as a shell, and a
      # problem whose only solution is that kernel has none left.
      #
      # Held on the thread count rather than the register peak because the peak
      # is not known until the store is emitted, and the budget is. Every MXFP8
      # entry in the shipped logic is two or four waves, so no library kernel
      # loses the store to this. fp4 is not asked, and an unknown thread count
      # is not a reason to hold, as with DepthU above.
      fp8WaveFits = (not fp8In) or state.get("NumThreads", 0) <= 256
      registerFail = ((not spillFree)
                      or (not storeFitsVgpr)
                      or (not mxBlockScaleSgprFits)
                      or (not fp8WaveFits))
      # Every MX-block-scaled fp8 solution in the shipped logic is TN (A
      # transposed, B not): the three MXFP8 output types contribute 669 entries
      # and not one is NN, NT or TT, so no library kernel loses the fused store
      # to this hold and no non-TN fp8 kernel exists to have run it. fp4 is a
      # different matter -- it ships at all four layouts and 534 of its non-TN
      # solutions fuse today -- so the hold is fp8-only, and fp4's answer does
      # not move at any layout.
      #
      # The emit side already treats the layouts differently: non-TN reaches the
      # subtile path through a separate strided-K pointer update, and
      # isPlsinSubtilePath keeps the permlane16 paired store TN-only for both
      # types. So a non-TN fp8 kernel would take the fused store through a
      # combination that nothing has exercised, which is not worth opening for
      # a kernel nobody tunes.
      #
      # Layout is read tolerantly, as DepthU is above: a state that does not say
      # which layout it is is not held. Only a layout that is known and is not
      # TN holds.
      try:
        pt = state["ProblemType"]
        layoutIsNonTn = not (bool(pt["TransposeA"]) and not bool(pt["TransposeB"]))
      except (KeyError, TypeError):
        layoutIsNonTn = False
      fp8TnOnly = (not fp8In) or (not layoutIsNonTn)
      # Neither of the two groups above: for both of these the store can be
      # emitted and it fits. At PGR1 it is wrong; off TN it has never been run.
      resultFail = (not fp8PgrFits) or (not fp8TnOnly)
      # Schedule feasibility is not decided here: LogicalScheduler works from exact
      # producer/consumer ranges, and a schedule with no safe group falls back
      # without extracting terminal MFMAs.
      if structuralFail or registerFail or resultFail:
        state["PostLoopStoreInNll"] = False

    # PLSIN fuses the D store into the No-Load Loop, so it needs a structural NLL
    # (PGR >= 1). Defensive re-check.
    if state["PostLoopStoreInNll"] and state["PrefetchGlobalRead"] < 1:
      state["PostLoopStoreInNll"] = False

  ########################################
  # Called from both assignDerivedParameters paths, like assignPostLoopStoreInNll:
  # StreamK codegen asserts these, so already-derived solutions need them too.
  @staticmethod
  def assignStreamKDynamicSupportParams(state, isaInfoMap):
    """Fully derived like SupportStreamKPerTileExtraIters: only the generator knows
    what it emits (StreamK.usesArrivalFixup, StreamK.dynamicPartRange,
    StreamKHybrid.usesDynamicParallel)."""
    isa = tuple(state["ISA"])
    support = state["InternalSupportParams"]
    support["SupportStreamKArrivalFixup"] = \
        _supportStreamKArrivalFixup(state, isaInfoMap[isa].asmCaps["HasSAtomic"])
    support["SupportStreamKDynamicUnevenParts"] = _supportStreamKDynamicUnevenParts(state)
    support["SupportStreamKDynamicParallel"] = _supportStreamKDynamicParallel(state)

  ########################################
  # OutputPeerD feasibility: what a solution with a second D store must not use
  @staticmethod
  def outputPeerDUnmet(state):
    """The limits of OutputPeerD that `state` does not meet (empty when it is allowed).

    The second D store is added to the plain buffer-store epilogue only (addStore, tc 'D'),
    and it is a system-scope store, which only gfx1250 is validated for.
    """
    import rocisa
    problemType = state["ProblemType"]
    limits = (
      (rocisa.archCapsForIsa(tuple(state.get("ISA", (0, 0, 0))))["SupportsOutputPeerD"], "gfx1250"),
      (state.get("BufferStore", 1) == 1, "BufferStore=1"),
      # SCOPE_SYS with the LU/WB hint is not accepted by the assembler.
      (state.get("TemporalHintD", 0) != 3, "TemporalHintD != 3"),
      (state.get("GlobalSplitU", 1) == 1, "GlobalSplitU=1"),
      (not isPersistent(state), "no StreamK / persistent kernel"),
      (not state.get("StoreRemapVectorWidth", 0), "StoreRemapVectorWidth=0"),
      (not state.get("UseSubtileImpl", False), "UseSubtileImpl=False"),
      (state.get("WorkGroup", [0, 0, 1])[2] == 1, "no LocalSplitU"),
      (not problemType.get("GroupedGemm", False), "no GroupedGemm"),
      (not problemType.get("OutputAmaxD", False), "no OutputAmaxD"),
      (not problemType.get("UseE", False), "no UseE"),
      (problemType.get("FusedA2A", "Disabled") == "Disabled", "FusedA2A=Disabled"),
    )
    return [what for ok, what in limits if not ok]

  ########################################
  # assign all derived parameters
  @staticmethod
  def assignDerivedParameters(
    state,
    splitGSU: bool,
    printRejectionReason: bool,
    printIndexAssignmentInfo: bool,
    isaInfoMap,
    rocmVersion: SemanticVersion,
    dcpAutoSkip=None
  ):
    """Derive, stepping auto's pair ranking past a pair the LDS check refuses."""
    if state["ProblemType"].get("OutputPeerD", False):
      unmet = Solution.outputPeerDUnmet(state)
      if unmet:
        reject(state, printRejectionReason, "OutputPeerD needs: " + ", ".join(unmet))
        return
    if isPersistent(state) and state["ProblemType"].get("OutputAmaxD", False):
      reject(state, printRejectionReason,
             "StreamK with OutputAmaxD is unsupported: amax reduction requires one "
             "final-output tile per workgroup, not persistent or partial StreamK tiles")
      return
    if state["ProblemType"].get("OutputAmaxD", False):
      if state.get("GlobalSplitU", 1) != 1:
        reject(state, printRejectionReason,
               "OutputAmaxD requires GlobalSplitU=1: split-reduction helpers do not reduce amax")
        return
      # The amax workspace/counter indexes dense output tiles within one batch.
      # Publish the corresponding runtime predicate, including for explicit YAML.
      state["BatchSizeEqual"] = 1
    # The limit that needs derived state (the decoupled pair) is checked where it exists.
    if _oneSidedMX(state):
      # archCapsForIsa (a pure function of the ISA version) rather than the
      # isaInfoMap registry: this reject is version-specific (gfx1250 12.5.x
      # only), so a hypothetical arch that borrows gfx1250's IsaInfo entry must
      # still be rejected. Mirrors the old tuple(state["ISA"])[:2] != (12,5).
      import rocisa
      if not rocisa.archCapsForIsa(tuple(state["ISA"]))["SupportsOneSidedMxScale"]:
        reject(state, printRejectionReason,
               "%s are implemented only for gfx1250 (ISA 12.5.x) TDM kernels; got ISA %s, whose MX "
               "scale path (UseSubtileImpl or buffer scale loads) has no one-sided support. Put MX "
               "scales on both tensors or on neither, or target gfx1250"
               % (_oneSidedMXHead(state), ".".join(str(v) for v in state["ISA"])))
        return
      if state.get("UseSubtileImpl"):
        reject(state, printRejectionReason,
               "%s are not implemented with UseSubtileImpl: the subtile scale loads always set up "
               "both MXSA and MXSB. Use UseSubtileImpl=0 (the gfx1250 TDM path)"
               % _oneSidedMXHead(state))
        return
      # A non-persistent kernel has PrefetchAcrossPersistent and ReuseAcrossPersistent cleared
      # later, so only a persistent one keeps them.
      for key in ("PrefetchAcrossPersistent", "ReuseAcrossPersistent"):
        if state.get(key) and isPersistent(state):
          reject(state, printRejectionReason,
                 "%s are not implemented with %s=%s on a persistent kernel: the persistent "
                 "descriptor refresh, the PAP tail reset and the RAP null handle MX scales only as "
                 "a pair. Put MX scales on both tensors or on neither, or use %s=0"
                 % (_oneSidedMXHead(state), key, state[key], key))
          return
    if int(state.get("LoopModelAutoSelect", 0) or 0):
      reject(state, printRejectionReason,
             "LoopModelAutoSelect=%s is resolved only when BenchmarkProblems expands the forks, "
             "before their Solutions are built; this Solution was built without that step (the "
             "Ductile backend does). State the LoopModel parameters instead, or set "
             "LoopModelAutoSelect=0" % state["LoopModelAutoSelect"])
      return
    if dcpAutoSkip is None:
      # Re-derive pair-dependent scalar state from pristine input on each retry.
      pristine = copy.deepcopy(state) if pgrAutoPairRequested(state) else None
      attempt = 0
      while True:
        # A retried attempt stays quiet: its LDS refusal is not the verdict.
        Solution.assignDerivedParameters(
          state, splitGSU, printRejectionReason and pristine is None,
          printIndexAssignmentInfo, isaInfoMap, rocmVersion, dcpAutoSkip=attempt)
        refused = state.pop(Solution.DCP_LDS_CAPACITY_REFUSED, None)
        if refused is None or pristine is None:
          break
        attempt += 1
        state.clear()
        state.update(copy.deepcopy(pristine))
      if pristine is not None and printRejectionReason and state.get("Valid") is False:
        state.clear()
        state.update(copy.deepcopy(pristine))
        Solution.assignDerivedParameters(
          state, splitGSU, True, printIndexAssignmentInfo, isaInfoMap,
          rocmVersion, dcpAutoSkip=attempt)
        state.pop(Solution.DCP_LDS_CAPACITY_REFUSED, None)
      return

    if deriveLoopModelParameters(state, printRejectionReason, isaInfoMap, dcpAutoSkip):
      return

    isa = tuple(state["ISA"])


    Solution.assignProblemIndependentDerivedParameters(state, printRejectionReason, isaInfoMap)
    # A REJECTION IN THE CALL ABOVE MUST STOP US HERE.  It signals one by returning early, and 49
    # of its reject sites sit above the `UseDotInstruction` assignment -- falling through then
    # reads a key that was never written and raises `KeyError: 'UseDotInstruction'`, which
    # BenchmarkProblems swallows into a one-line "Error processing permutation", losing the reason.
    # GUARD ON THE CALLEE'S COMPLETION FLAG, not on `Valid`: `Valid` is False for a solution any
    # earlier stage refused, and those have finished assigning.
    if not state["AssignedProblemIndependentDerivedParameters"]:
      return

    if "AssignedDerivedParameters" in state:
      if state["AssignedDerivedParameters"]:
        # Pre-tuned solutions loaded from logic files short-circuit here before
        # the PLSIN gate would normally run. Evaluate it explicitly so the fused
        # store is enabled for eligible fp4 subtile kernels even though the rest
        # of the derivation is (correctly) skipped for already-derived solutions.
        Solution.assignPostLoopStoreInNll(state)
        Solution.assignStreamKDynamicSupportParams(state, isaInfoMap)
        return
    state["AssignedDerivedParameters"] = False
    state["_WaveTileContiguousA"] = False
    state["_WaveTileContiguousB"] = False

    for s in Solution.InternalKeys:
      if '_'+s not in state:
        state['_'+s] = state[s]
        #del state[s]

    # Force update _GlobalAccumulation
    state["_GlobalAccumulation"] = None
    computeName = state["ProblemType"]["ComputeDataType"].toName()
    if state["UseDotInstruction"] and state["GlobalSplitUAlgorithm"] == 'MultipleBufferSingleKernel':
      # dot2 kernel does not support MBSK
      state["GlobalSplitUAlgorithm"] = 'MultipleBuffer'
      state["MbskPrefetchMethod"] = 0
    if requiresPartialReduction(state):
      # StreamK Workspace size
      state["_GlobalAccumulation"] = 'PartialsBuffer'
    elif isPersistentDataParallel(state):
      state["_GlobalAccumulation"] = None
    elif state["GlobalSplitUAlgorithm"] == 'SingleBuffer':
      if computeName != state["ProblemType"]["DestDataType"].toName():
        state["_GlobalAccumulation"] = 'SingleBuffer'
    elif state["GlobalSplitUAlgorithm"] == 'AtomicDest':
      # Stays None: this field names the accumulation *buffer*, and AtomicDest has
      # none. 'SingleBuffer' means one shared fp32 staging buffer that the slices
      # atomically accumulate into, which is a different thing from accumulating
      # into D itself. Consumers that ask "is there a staging buffer" therefore
      # answer correctly without an AtomicDest exception bolted on.
      pass
    elif state["GlobalSplitUAlgorithm"] == 'MultipleBuffer':
      state["_GlobalAccumulation"] = 'MultipleBuffer'
    elif state["GlobalSplitUAlgorithm"] == 'MultipleBufferSingleKernel':
      if (not splitGSU):
        state["_GlobalAccumulation"] = 'MultipleBufferSingleKernel'
      else:
        if state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1:
          state["_GlobalAccumulation"] = 'MultipleBufferSingleKernel'

    if state["_GlobalAccumulation"] == 'MultipleBufferSingleKernel':
      state["SynchronizerSizeCheck"] = 1
    #   state["BatchSizeEqual"] = 1

    # AtomicDest: every GSU slice atomically accumulates into the real output
    # tensor, so neither the fp32 staging workspace nor its post-GSU conversion
    # kernel exists. Only a BF16 D is implemented so far, via
    # buffer_atomic_pk_add_bf16. The hardware performs the add in BF16, so this is
    # deliberately less accurate than accumulating in fp32 and converting once.
    #
    # The mode is declared rather than derived on purpose. SupportUserGSU makes
    # GSU a runtime argument, so one kernel serves every GSU value and the nominal
    # GlobalSplitU does not bound what it will run at; deriving the mode from that
    # left a GSU==1 solution generating the kernel GSU>1 solutions then dispatched,
    # with host and device disagreeing on whether D or an fp32 workspace was the
    # atomic target.
    #
    # Everything downstream tests GlobalSplitUAlgorithm directly, so the mode needs
    # no derived state key of its own; what follows is purely validation. Reaching
    # the end of the block means the solution is committed to packed atomics.
    if state["GlobalSplitUAlgorithm"] == 'AtomicDest':
      # Asking for AtomicDest commits the solution to packed atomics: it must not
      # silently demote to the fp32-workspace reduction, so anything that cannot
      # carry the packed atomic is rejected outright.
      if isPersistent(state):
        # StreamK sizes its partials buffer from _WorkspaceSizePerElemC, which
        # this mode zeroes out.
        reject(state, printRejectionReason,
               "AtomicDest does not support persistent execution (its partials buffer is sized from _WorkspaceSizePerElemC)")
        return
      if not state["ProblemType"]["DestDataType"].isBFloat16():
        reject(state, printRejectionReason,
               "AtomicDest currently only supports a BF16 D (the only packed atomic wired up is buffer_atomic_pk_add_bf16)")
        return
      if not state["ProblemType"]["ComputeDataType"].isSingle():
        reject(state, printRejectionReason,
               "AtomicDest to a BF16 D requires fp32 compute (the accumulators are packed with v_cvt_pk_f32_to_bf16)")
        return
      if not isaInfoMap[isa].asmCaps["HasAtomicPkAddBF16"]:
        reject(state, printRejectionReason,
               "AtomicDest to a BF16 D requires buffer_atomic_pk_add_bf16 (gfx950 / gfx1250+)")
        return
      if not isaInfoMap[isa].asmCaps["HasBF16CVT"]:
        # The software pack fallback needs conversion constants that only the
        # non-atomic store path initializes.
        reject(state, printRejectionReason,
               "AtomicDest to a BF16 D requires v_cvt_pk_f32_to_bf16 (HasBF16CVT)")
        return
      if state["AssertFree0ElementMultiple"] % 2 != 0:
        # One packed atomic covers two neighbouring free0 elements, so an
        # unpaired trailing element would clobber the start of the next column.
        # What is needed is a guarantee that free0 is even, not merely that the
        # asserted multiple is >= 2, which an odd multiple above 1 would satisfy
        # without ruling out a trailing element.
        reject(state, printRejectionReason,
               "AtomicDest to a BF16 D requires an even AF0EM (packed atomics write element pairs)")
        return
      if state["ProblemType"]["ActivationType"] != 'none':
        reject(state, printRejectionReason,
               "AtomicDest does not support a fused activation (the epilogue would run per GSU slice)")
        return
      if state["ProblemType"]["UseBias"]:
        reject(state, printRejectionReason,
               "AtomicDest does not support bias (the epilogue would run per GSU slice)")
        return
      if state["ProblemType"]["UseE"]:
        reject(state, printRejectionReason,
               "AtomicDest does not support UseE (E would be written once per GSU slice)")
        return
      if not state["BufferStore"]:
        # buffer_atomic_pk_add_bf16 is a buffer op; the flat path in
        # _emitAtomicPkAddBF16 is unimplemented.
        reject(state, printRejectionReason,
               "AtomicDest requires BufferStore (buffer_atomic_pk_add_bf16 addresses D through an SRD)")
        return

    if not isPersistent(state) and state["GlobalSplitU"] == 0:
      reject(state, printRejectionReason, "Either GlobalSplitU or a persistent TileProcessingStrategy must be enabled")
      return

    fusedA2A = state["ProblemType"]["FusedA2A"]
    if fusedA2A != "Disabled":
      if fusedA2A == "GemmA2A" and not isaInfoMap[isa].archCaps["SupportsGemmA2A"]:
        reject(state, printRejectionReason,
               "FusedA2A=GemmA2A requires a gfx94x/gfx95x/gfx1250 ISA")
        return
      if fusedA2A != "GemmA2A" and not isaInfoMap[isa].archCaps["SupportsFusedA2A"]:
        reject(state, printRejectionReason,
               "FusedA2A=%s requires a gfx94x/gfx95x/gfx1250 ISA" % fusedA2A)
        return
      if fusedA2A == "GemmRS" and isa[:2] != (12, 5):
        reject(state, printRejectionReason, "FusedA2A=GemmRS requires a gfx1250 ISA")
        return
      if isPersistent(state):
        reject(state, printRejectionReason,
               "FusedA2A=%s requires TileProcessingStrategy=None" % fusedA2A)
        return
      if state["GlobalSplitU"] != 1:
        reject(state, printRejectionReason,
               "FusedA2A=%s requires GlobalSplitU=1 (the last work-group is elected "
               "against NumWorkGroups0*NumWorkGroups1; any other GSU can multiply "
               "the arriving work-group count -- GSU=-1 resolves at runtime -- so "
               "the election may fire early)" % fusedA2A)
        return
      mt0, mt1 = state["MacroTile0"], state["MacroTile1"]
      if mt0 not in (128, 256) or mt1 not in (128, 256):
        reject(state, printRejectionReason,
               "FusedA2A=%s requires MacroTile0/1 in {128, 256}" % fusedA2A)
        return
      state["InternalSupportParams"]["SupportUserGSU"] = False # Disable UserGSU for the last-WG election

    if fusedA2A in ("GemmA2A", "GemmRS"):
      if not state["ProblemType"]["DestDataType"].isBFloat16():
        reject(state, printRejectionReason, "FusedA2A=%s requires a bf16 D" % fusedA2A)
        return
      if fusedA2A == "GemmA2A" and isa[:2] == (12, 5):
        if state["StoreRemapVectorWidth"] == -1:
          state["StoreRemapVectorWidth"] = 0
        unsupported = [name for name in ("UseSubtileImpl", "CompactLoopStore", "StoreRemapVectorWidth")
                       if state[name]]
        if unsupported:
          reject(state, printRejectionReason,
                 "FusedA2A=GemmA2A on gfx1250 does not support %s" % ", ".join(unsupported))
          return

    if fusedA2A == "GemmRS":
      cs, ck = state["ClusterDim"]
      for bad, need in ((not state["ProblemType"]["HighPrecisionAccumulate"], "HighPrecisionAccumulate"),
                        (cs & (cs - 1) or ck & (ck - 1), "a power-of-two ClusterDim"),
                        (state["ClusterAIDMapping"] != -1, "ClusterAIDMapping=-1"),
                        (state["WorkGroupMapping"] != 1, "WorkGroupMapping=1"),
                        (state["WorkGroupMappingXCC"] != 1, "WorkGroupMappingXCC=1"),
                        (state["SpaceFillingAlgo"], "SpaceFillingAlgo=[]"),
                        (state["UseSubtileImpl"], "UseSubtileImpl=0"),
                        (state["InterleaveAlpha"] == 2, "InterleaveAlpha != 2"),
                        (state["CompactLoopStore"], "CompactLoopStore=False"),
                        (state["StoreRemapVectorWidth"] != 0, "StoreRemapVectorWidth=0")):
        if bad:
          reject(state, printRejectionReason, "FusedA2A=GemmRS requires " + need)
          return

    if state["A2ASubRounds"] != 1 and fusedA2A != "A2AGemm":
      reject(state, printRejectionReason, "A2ASubRounds > 1 requires FusedA2A=A2AGemm")
      return

    if state["A2APeerGroups"] != 0 and fusedA2A != "A2AGemm":
      reject(state, printRejectionReason, "A2APeerGroups > 0 requires FusedA2A=A2AGemm")
      return

    if fusedA2A == "A2AGemm":
      _disableRuntimeStaggerU(state)
      if isa[:2] == (12, 5):
        if not state["TDMInst"]:
          reject(state, printRejectionReason, "FusedA2A=A2AGemm on gfx1250 requires TDMInst")
          return
        if state["A2ASubRounds"] != 1:
          reject(state, printRejectionReason, "A2ASubRounds > 1 is not implemented on gfx1250")
          return
        if state["UseSubtileImpl"]:
          reject(state, printRejectionReason,
                 "UseSubtileImpl with FusedA2A=A2AGemm is not implemented on gfx1250")
          return
        if state["TDMSplit"]:
          reject(state, printRejectionReason,
                 "TDMSplit with FusedA2A=A2AGemm is not implemented on gfx1250")
          return
        if state["HalfPLR"] and state["PrefetchGlobalRead"] != 2:
          reject(state, printRejectionReason,
                 "HalfPLR with FusedA2A=A2AGemm requires PrefetchGlobalRead=2 on gfx1250")
          return
        if state["ScheduleIterAlg"] == 2 or state["UnrollLoopSwapGlobalReadOrder"]:
          reject(state, printRejectionReason,
                 "ScheduleIterAlg 2 and UnrollLoopSwapGlobalReadOrder with FusedA2A=A2AGemm "
                 "are not implemented on gfx1250")
          return
        if state["ClusterDim"] != [1, 1] and state["ClusterAIDMapping"] != -1:
          reject(state, printRejectionReason,
                 "ClusterAIDMapping with ClusterDim and FusedA2A=A2AGemm is not implemented on gfx1250")
          return
        if state["PrefetchGL2"]:
          state["PrefetchGL2SAddr"] = True
      if not state["ProblemType"]["DataTypeB"].isBFloat16():
        reject(state, printRejectionReason, "FusedA2A=A2AGemm requires a bf16 B")
        return
      if state["ProblemType"]["SwizzleTensorA"] or state["ProblemType"]["SwizzleTensorB"]:
        reject(state, printRejectionReason,
               "FusedA2A=A2AGemm requires SwizzleTensorA=SwizzleTensorB=False")
        return
      if state["DirectToVgprA"] or state["DirectToVgprB"]:
        reject(state, printRejectionReason,
               "FusedA2A=A2AGemm requires DirectToVgprA=DirectToVgprB=0")
        return
      if not state["BufferLoad"]:
        reject(state, printRejectionReason, "FusedA2A=A2AGemm requires BufferLoad=1")
        return
      if state["WorkGroupMapping"] < 0:
        reject(state, printRejectionReason, "FusedA2A=A2AGemm requires WorkGroupMapping >= 0")
        return
      if state["WorkGroupMappingXCC"] != 1:
        reject(state, printRejectionReason, "FusedA2A=A2AGemm requires WorkGroupMappingXCC=1")
        return
      if state["SpaceFillingAlgo"]:
        reject(state, printRejectionReason, "FusedA2A=A2AGemm requires SpaceFillingAlgo=[]")
        return
      if state["UnrollLoopSwapGlobalReadOrder"] and state.get("AdaptiveGemmNTAB", 0):
        reject(state, printRejectionReason,
               "FusedA2A=A2AGemm requires AdaptiveGemmNTAB=0 with UnrollLoopSwapGlobalReadOrder")
        return
      state["OptNoLoadLoop"] = 0
      state["SuppressNoLoadLoop"] = False

    if state["GlobalSplitU"] == 0 and state["AdaptiveGemmGSUA"] == 1:
      reject(state, printRejectionReason, "AdaptiveGemmGSUA requires GSU enablement")
      return

    if state.get("AdaptiveGemmNTAB", 0) != 0:
      # KernArgsVersion >= 3 is required so internalArg0
      # reserves bits 12/13 for the NTA/NTB selector.
      if state["InternalSupportParams"]["KernArgsVersion"] < 3:
        state["InternalSupportParams"]["KernArgsVersion"] = 3

    # SupportStreamKPerTileExtraIters is a pure CAPABILITY flag (see
    # defaultInternalSupportParams): "this kernel's asm carries BOTH Stream-K
    # K-split mappings and honors bit 29 of MagicShiftItersPerTile as the
    # runtime selector". It is fully derived here, overriding whatever the
    # solution YAML said, because only the generator knows what it just emitted.
    state["InternalSupportParams"]["SupportStreamKPerTileExtraIters"] = \
        (_supportStreamKPerTileExtraIters(state)
         and (not isStreamKSpatialCluster(state)
              or (hasStaticAssignment(state) and not state["ProblemType"]["Gradient"]
                  and not state["ProblemType"]["Sparse"] and not state.get("UseSubtileImpl", False))))
    state["InternalSupportParams"]["SupportOccupancyProbe"] = _supportOccupancyProbe(state)
    state["InternalSupportParams"]["SupportGroupedNativeArgs"] = _supportGroupedNativeArgs(state)

    if (scaleAlphaSupportsDeviceScalar(state["ProblemType"]["UseScaleAlphaVec"])
          and not isCustomKernelConfig(state)
          and not (state["ProblemType"]["ComputeDataType"].isSingle()
                   and state["KernelLanguage"] == "Assembly")):
      reject(state, printRejectionReason,
             "UseScaleAlphaVec scalar support requires an Assembly kernel with FP32 compute")
      return

    if isPersistent(state):
      #state["AssertSummationElementMultiple"] = 1 # Cannot keep ASEM with Stream-K
      state["GlobalSplitU"] = 0 # Cannot enable both Stream-K and GSU
      state["InternalSupportParams"]["SupportUserGSU"] = False # Disable UserGSU for Stream-K
      state["GlobalSplitUAlgorithm"] = "MultipleBuffer" if isStreamK(state) else "SingleBuffer"
      state["AdaptiveGemmGSUA"] = 0 # Disable AdaptiveGemmGSUA for Stream-K
      if state["ClusterDim"] != [1, 1]:
        # WG-cluster support is StreamK==3-only: the cluster cooperative load is
        # derived from the SK3 tile schedule, and the dynamic (SK4) / hybrid (SK5)
        # work-queue modes have no cluster-load implementation, so a ClusterDim
        # there would only decode a cluster WG-id that no feature consumes. Reject
        # outright rather than emit an unusable cluster kernel.
        if (hasDynamicAssignment(state) or hasHybridAssignment(state)):
          reject(state, printRejectionReason,
                 "StreamK dynamic/hybrid (SK4/SK5) do not support ClusterDim "
                 "(cluster support is SK3-only)")
        # A Y-extent > 1 means the Ck peers share A on N-adjacent tiles, which only
        # works when the launch spans the real M x N tile space and the Y rank is
        # folded back into a unique tile index (StreamK.preLoop). That is the
        # persistent spatial cluster multicast; anywhere else a Y-extent > 1 would collide
        # WorkGroup0 across work-groups that differ only in Y. [1, Ck] shares A only.
        if state["ClusterDim"][1] != 1 and not streamKCluster(state):
          reject(state, printRejectionReason,
                 "Persistent ClusterDim Y-extent > 1 requires DataParallel or StreamK/StaticGrid "
                 "with a spatial cluster; got %s"
                 % state["ClusterDim"])
        # StreamKXCCMapping remaps WorkGroup0 with no cluster awareness; disable it.
        state["PersistentXCCMapping"] = 0
        # WorkGroupMappingXCC is the second WorkGroup0 remap (the wgmXCC CU-count
        # remap, as opposed to the StreamKXCCMapping chiplet remap) and carries the
        # same hazard: a cluster's peers are only adjacent in the unremapped id
        # space, so any reshuffle breaks the tile adjacency the cooperative load
        # and the cluster reduction both rely on. Force it to identity here rather
        # than reject, and do it before the auto-WGMXCC check below so a clustered
        # kernel never reaches that check still holding -1.
        state["WorkGroupMappingXCC"] = 1
      if not state["EnableMatrixInstruction"]:
        # Source/MAC (non-MI) Stream-K: partial-write + fixup are datapath-agnostic,
        # so allow it for Assembly source kernels (other SK constraints still apply).
        if state["KernelLanguage"] != "Assembly":
          reject(state, printRejectionReason, "Stream-K (non-MatrixInstruction) requires Assembly source kernels")
      # if state["PersistentKernel"]:
      #   reject(state, printRejectionReason, "Cannot enable both Stream-K and PersistentKernel")
      if not state["ProblemType"]["StridedBatched"]:
        reject(state, printRejectionReason, "General batch is not supported with persistent execution")
      if state["ProblemType"]["GroupedGemm"]:
        reject(state, printRejectionReason, "Grouped GEMM is not supported with persistent execution")
      if state["ScheduleGlobalRead"] != 1:
        reject(state, printRejectionReason, "ScheduleGlobalRead not supported with Stream-K")
      if state["ScheduleLocalWrite"] != 1:
        reject(state, printRejectionReason, "ScheduleLocalWrite not supported with Stream-K")
      # SIA 4 is remapped to _ScheduleIterAlg 0 upstream, so it is covered here too.
      if state["_ScheduleIterAlg"] not in (0, 1, 2, 3):
        reject(state, printRejectionReason, "ScheduleIterAlg not supported with Stream-K")
      if state["TDMInst"] == 3 and state["PrefetchGlobalRead"] not in (1, 2) \
          and not state["UseSubtileImpl"]:
        reject(state, printRejectionReason,
               "Stream-K + TDMInst=3 requires PrefetchGlobalRead in (1, 2)")
      if not state["BufferStore"]:
        reject(state, printRejectionReason, "Persistent execution requires BufferStore")
      _validateStreamKMulticast(state, printRejectionReason, isaInfoMap)
      if state["StreamKAtomic"] == 1:
        if hasDynamicAssignment(state):
          reject(state, printRejectionReason, "Atomic Stream-K is not supported with dynamic work queue mode")
        if hasHybridAssignment(state):
          reject(state, printRejectionReason, "Atomic Stream-K is not supported with hybrid mode (StreamK=5)")
        if not state["ProblemType"]["DataType"].isSingle():
          reject(state, printRejectionReason, "Atomic Stream-K currently only tested for SGEMM")
        if state["LocalSplitU"] > 1:
          reject(state, printRejectionReason, "Atomic Stream-K not working with LocalSplitU")
      if state.get("PrefetchAcrossPersistent", 0):
        # StreamK PAP emits a next-tile first-PGR handoff inside the NLL
        # window, then restores borrowed tile identity, buffer descriptors/shadow
        # limits, stagger state, and LDS bank state before current-tile code
        # resumes. TDM descriptors stay on the next tile: tail entry rebuilds
        # the current tile's before reading them. Keep rejecting axes whose
        # borrowed-state contract is not audited below.
        # HalfPLR + PAP is decided in the HalfPLR block (HalfPLR forces
        # SuppressNoLoadLoop after this guard). Accepted only for
        # StreamK==3 and StreamKForceDPOnly==1.
        if not isPersistent(state):
          reject(state, printRejectionReason, "PrefetchAcrossPersistent requires a persistent TileProcessingStrategy")
        if not state["BufferLoad"]:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent requires BufferLoad")
        if state["PrefetchGlobalRead"] < 1:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent requires PGR >= 1")
        if state["PrefetchGlobalRead"] > 2:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent requires PrefetchGlobalRead in [1, 2]")
        if state["1LDSBuffer"] == 1:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent requires 1LDSBuffer != 1 (double LDS buffer)")
        if state["DirectToVgprA"] or state["DirectToVgprB"]:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent not supported with DirectToVgpr")
        if state["ProblemType"]["NumIndicesSummation"] > 1:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent not supported with multiple summation indices")
        if not state["BufferStore"]:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent NLL path requires BufferStore")
        # HalfPLR and RAP both set SuppressNoLoadLoop after this guard runs, and
        # both re-emit the next-tile prefetch outside the NLL; their supported
        # paths are validated in their own blocks. Only an explicitly requested
        # SuppressNoLoadLoop is visible here, and HalfPLR is exempted so that
        # asking for it twice is not an error.
        if state.get("SuppressNoLoadLoop", False) and not state["HalfPLR"]:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent NLL path requires NoLoadLoop if not using HalfPLR")
        if state["ProblemType"]["Sparse"]:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent NLL path not supported with sparse")
        if state["StoreRemapVectorWidth"]:
          reject(state, printRejectionReason, "PrefetchAcrossPersistent NLL path not supported with StoreRemap")
      if state["DebugPersistentKernelLoopForever"] and not hasStaticAssignment(state):
        # Mode 4 exits via KernelEnd in graWorkGroup, so the flag would no-op.
        reject(state, printRejectionReason,
               "DebugPersistentKernelLoopForever requires WorkAssignment=StaticGrid")
      if state["WorkQueueStealing"]:
        # Codegen-time rejections only; there is no hardware context here
        # (MI300A/MI300X both compile as gfx942). The kernel bakes a power-of-two
        # per-XCD queue count from origami; the host (ContractionSolution.cpp)
        # enforces the device's runtime NUM_XCD against that baked count and
        # otherwise serves a non-work-stealing solution. Work stealing only exists
        # in the dynamic-queue fetch (auto-mode SK4 and the SK4 sub-path of SK5).
        if not (hasDynamicAssignment(state) or hasHybridAssignment(state)):
          reject(state, printRejectionReason,
                 "WorkQueueStealing requires StreamK with DynamicWorkQueue or Hybrid")
        # Stealing is only defined for the non-atomic partials+fixup path.
        # Atomic SK4/SK5 is already rejected above; keep this explicit guard so
        # the combination can never slip through.
        if state["StreamKAtomic"]:
          reject(state, printRejectionReason,
                 "StreamKWorkStealing is not supported with StreamKAtomic")
        # Reject DebugStreamK with work stealing: it can leave a tile-owning
        # queue with no home workgroup, breaking the W_q>=1 auto-reset precondition.
        if state["DebugStreamK"]:
          reject(state, printRejectionReason,
                 "StreamKWorkStealing requires DebugStreamK=0 (the per-queue "
                 "auto-reset relies on W_q>=1 whenever tiles_q>=1); got %d"
                 % state["DebugStreamK"])
        # The steal path (streamKWorkStealingSteal) emits s_atomic_inc
        # unconditionally, but the home fetch (_fetchNextWorkItem) only falls
        # back to a returning vector atomic when scalar atomics are absent. On
        # arches without scalar atomics (HasSAtomic=false, e.g. gfx1250) the
        # steal would emit an unsupported s_atomic_inc with no vector fallback,
        # so reject work stealing there.
        if not isaInfoMap[isa].asmCaps["HasSAtomic"]:
          reject(state, printRejectionReason,
                 "StreamKWorkStealing requires scalar atomics (HasSAtomic); the "
                 "work-stealing steal path emits s_atomic_inc with no vector "
                 "fallback (e.g. gfx1250 has HasSAtomic=false)")
      if not state["Valid"]:
        print2("in assignDerivedParameters, state['Valid'] = False")
        return
    else:
      # If not using StreamK, clear other stream-k settings to avoid duplicate kernels
      state["StreamKAtomic"] = 0
      state["WorkQueueStealing"] = 0
      state["PersistentXCCMapping"] = 0
      state["StreamKFixupTreeReduction"] = 0
      state["DebugStreamK"] = 0
      state["PrefetchAcrossPersistent"] = 0
      state["ReuseAcrossPersistent"] = 0
      state["DebugPersistentKernelLoopForever"] = False

    if not state["BufferStore"]:
      if state["GlobalSplitU"] != 0:
        reject(state, printRejectionReason, "GlobalSplitU requires BufferStore (flat store workspace addressing not supported)")
      elif state["_GlobalAccumulation"]:
        reject(state, printRejectionReason, "GlobalAccumulation requires BufferStore (workspace SRD addressing not supported)")

    computeBytes = int(state["ProblemType"]["ComputeDataType"].numBytes())
    # AtomicDest reduces into D with packed atomics, so it stages nothing per
    # element of C. Zero here is what drops the WorkspaceCheck predicate
    # (Contractions.TaskPredicate only emits it for a non-zero size) and makes
    # requiredWorkspaceSizeGsu report 0 bytes.
    state["_WorkspaceSizePerElemC"] = \
        0 if isPersistentDataParallel(state) or state["GlobalSplitUAlgorithm"] == 'AtomicDest' else computeBytes
    state["_WorkspaceSizePerElemBias"] = 0
    if state["ProblemType"]["UseBias"] and state["ProblemType"]["Gradient"]:
      state["_WorkspaceSizePerElemBias"] = computeBytes

    state["WorkspaceCheck"] = [state["_WorkspaceSizePerElemC"], state["_WorkspaceSizePerElemBias"], state["GlobalSplitU"] if (state["GlobalSplitUAlgorithm"] == 'MultipleBuffer' or state["_GlobalAccumulation"] == 'MultipleBufferSingleKernel') else 1]

    if state["VectorStore"] == -1:
        state["_VectorStore"] = 1 # default, may be changed if needed to generate a valid kernel

    ProblemType.assignDerivedParameters(state["ProblemType"], printIndexAssignmentInfo)
    if not state["Valid"]:
      print2("in assignDerivedParameters, state['Valid'] = False")
      return

    if not isaInfoMap[isa].asmCaps["HasNTModifier"] and not isaInfoMap[isa].asmCaps.get("HasTHModifier", False):
      for ch in ["", "A", "B", "C", "D", "E", "WS", "Metadata"]:
        if state["NonTemporal%s"%ch] >= 4:
          state["NonTemporal%s"%ch] -= 4

    if state["TemporalHint"] != -1:
      for ch in _cacheHintTensors:
        state["TemporalHint%s"%ch] = state["TemporalHint"]

    if state["NonVolatile"] != -1:
      for ch in _cacheHintTensors:
        state["NonVolatile%s"%ch] = state["NonVolatile"]

    state["_HasTemporalHint"] = isaInfoMap[isa].asmCaps.get("HasTHModifier", False)

    if not isaInfoMap[isa].asmCaps.get("HasTHModifier", False):
      unsupportedTH = [
        "TemporalHint%s"%ch for ch in _cacheHintTensors
        if state["TemporalHint%s"%ch] != 0
      ]
      if unsupportedTH:
        reject(state, printRejectionReason, "TemporalHint is not supported on this platform (%s)" % ", ".join(unsupportedTH))
        return

    if not isaInfoMap[isa].asmCaps.get("HasNVModifier", False):
      unsupportedNV = [
        "NonVolatile%s"%ch for ch in _cacheHintTensors
        if state["NonVolatile%s"%ch] != 0
      ]
      if unsupportedNV:
        reject(state, printRejectionReason, "NonVolatile is not supported on this platform (%s)" % ", ".join(unsupportedNV))
        return

    if state["WavefrontSize"] == 32 and not isaInfoMap[isa].archCaps["HasWave32"]:
      reject(state, printRejectionReason, "WavefrontSize=32 not supported for ISA {}".format(isa))
      return

    if state["WavefrontSize"] == 32 and state["KernelLanguage"] == "Source":
      reject(state, printRejectionReason, "WavefrontSize=32 not yet supported for source kernels.")
      return

    if state["EnableMatrixInstruction"]:
      if not (isaInfoMap[isa].asmCaps["HasMFMA"] or isaInfoMap[isa].asmCaps["HasWMMA"]):
        reject(state, printRejectionReason, f"isa {isa} doesn't support matrix instruction")
        return
      key = state["ProblemType"]["MacDataTypeA"].toChar() + state["ProblemType"]["MacDataTypeB"].toChar()
      if key not in ("SS", "XX", "DD", "BB", "HH", "CC", "ZZ", "CHCH", "CBFCBF", "I8I8", \
                     "F8F8", "F8B8", "B8B8", "B8F8", \
                     "F8NF8N", "F8NB8N", "B8NB8N", "B8NF8N", \
                     "F8F6", "F6F8", "F8F4", "F4F8","B8F6", "F6B8", "B8F4", "F4B8", "F8B6", "B6F8","B8B6", "B6B8",\
                     "F6F6", "B6B6", "F6B6", "B6F6","B6F4", "F4B6", "F6F4", "F4F6", "F4F4"):
        reject(state, printRejectionReason, "didn't support Matrix Instruction with type %s" % key)
        return
      if (not isaInfoMap[isa].asmCaps["HasMFMA"] and isaInfoMap[isa].asmCaps["HasWMMA"] and (state["WavefrontSize"] == 64)):
         print2("!! Warning: WMMA only well tune on WGP mode, wave size = 32")
      #  reject(state, printRejectionReason, "WMMA only suppport on WGP mode, wave size = 32")
      #  return
      if not state["MIBlock"] or len(state["MIBlock"]) != 6:
        reject(state, printRejectionReason, "invalid MIBlock")
        return
      if not state["MIWaveGroup"] or len(state["MIWaveGroup"]) != 2:
        reject(state, printRejectionReason, "invalid MIWaveGroup")
        return
      if not state["MIWaveTile"] or len(state["MIWaveTile"]) != 2:
        reject(state, printRejectionReason, "invalid MIWaveTile")
        return
      # LraTileAssignment computes wave/block offsets with vectorStaticRemainder
      # using num1DWaves (=MIWaveGroup[0|1]) or num1DBlocks (=MatrixInstBM|BN)
      # as the divisor, and reuses one vgpr for dividend / quotient / remainder.
      # That aliasing is safe only on the power-of-2 fast path (single
      # v_and_b32); the magic-number path would overwrite the dividend with the
      # quotient before computing the remainder.
      for _name, _val in (("MIWaveGroup[0]", state["MIWaveGroup"][0]),
                          ("MIWaveGroup[1]", state["MIWaveGroup"][1]),
                          ("MatrixInstBM",   state["MatrixInstBM"]),
                          ("MatrixInstBN",   state["MatrixInstBN"])):
        if _val > 1 and (_val & (_val - 1)) != 0:
          reject(state, printRejectionReason,
                 f"{_name}={_val} must be a power of two (LraTileAssignment vectorStaticRemainder fast path)")
          return
      if state["UseSubtileImpl"] and (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]):
        # The MX scale local-read packs 2 MMA tiles in M x 2 in K per VGPR
        # (MXScaleLRGeometry.subtileShape = (2, 2)): scales are host-pre-swizzled
        # in 32-row groups, two 16-row MMA tiles per group.  An even MIWaveTile
        # keeps every wave and workgroup on a group boundary, so the tile pair
        # sharing a scale dword is fixed at compile time.
        #
        # mxfp8 (8-bit-float A and B) also accepts an odd MIWaveTile.  A wave or
        # workgroup can then start in the second half of a group; the kernel
        # reads the aligned group dwords and resolves that runtime start parity
        # with one of two schemes (SubtileScaleEmit.oddScaleScheme), on both the
        # dual-period (DepthU=128) and single-period (DepthU=256) paths.  What
        # the schemes do not serve (any other architecture or scale format than
        # the gfx950 host-pre-swizzled one included) is rejected below, once
        # the parameters they look at are derived (oddScaleSchemeRefusal).
        # fp4/fp6 stay even: the schemes are wired for the 8-bit-float data/GR
        # geometry only and have not been ported to the 4-/6-bit packing.
        def _miWaveTileDimOk(d):
          return state["MIWaveTile"][d] % 2 == 0 or mxOddWaveTileAdmitted(state, d)
        if not (_miWaveTileDimOk(0) and _miWaveTileDimOk(1)):
          reject(state, printRejectionReason,
                 "UseSubtileImpl=1 with MX datatype requires even MIWaveTile "
                 "(only mxfp8 supports odd MIWaveTile), got MIWaveTile=[%d, %d] "
                 "MIWaveGroup=[%d, %d]"
                 % (state["MIWaveTile"][0], state["MIWaveTile"][1],
                    state["MIWaveGroup"][0], state["MIWaveGroup"][1]))
          return
      if isaInfoMap[isa].asmCaps["HasMFMA"]:
        if not state["ProblemType"]["HighPrecisionAccumulate"] \
           and state["ProblemType"]["DataType"].numRegisters() < 1 \
           and state["ProblemType"]["DataTypeA"].numRegisters() <= state["ProblemType"]["MacDataTypeA"].numRegisters() \
           and state["ProblemType"]["DataTypeB"].numRegisters() <= state["ProblemType"]["MacDataTypeB"].numRegisters():
          reject(state, printRejectionReason, "Matrix instructions for half, bf16 (or i8) types are natively accumulated" + \
           " in fp32 (or i32) precision. Please add the following config:" + \
           "\n - HighPrecisionAccumulate: True")
          return
      #FIXME: remove this section?
      if isaInfoMap[isa].asmCaps["HasWMMA"]:
        if state["ProblemType"]["DataType"].numRegisters() > 2:
          reject(state, printRejectionReason, "WMMA only support f32, half, bf16 and i8 type")
          return
      if state["ProblemType"]["DataType"].isDouble() and not (isaInfoMap[isa].asmCaps["HasMFMA_f64"] or isaInfoMap[isa].asmCaps["HasWMMA_V3_f64"]):
        reject(state, printRejectionReason, f"isa {isa} doesn't support matrix instruction with type f64")
        return
      # Complex on WMMA (K>1) de-interleaves operands into temps just before each
      # matrix op; SIA3 flat-schedules the mac items individually, separating the
      # de-interleave moves from their consuming WMMA and recycling the temps early
      # -> wrong results. Reject SIA3 only (gfx1250 uses SIA4).
      if state["ProblemType"]["DataType"].isComplex() \
         and isaInfoMap[isa].asmCaps["HasWMMA_V3"] \
         and state["MatrixInstK"] > 1 \
         and state["_ScheduleIterAlg"] == 3:
        reject(state, printRejectionReason, "Complex WMMA de-interleave does not support ScheduleIterAlg=3")
        return
      # The same de-interleave splits two element layouts only: real and imaginary halves packed in
      # one register (CH/CBF) or one register per half (C). Drop a solution whose MAC operands have
      # another layout here; KernelWriterAssembly would stop the whole generation on it.
      if state["ProblemType"]["DataType"].isComplex() \
         and not isaInfoMap[isa].asmCaps["HasMFMA"] \
         and state["MIInputPerThreadA"] > 1 \
         and not complexWmmaSplitSupported(state["ProblemType"]["MacDataTypeA"].numRegisters(), \
                                           state["ProblemType"]["MacDataTypeB"].numRegisters(), \
                                           state["ProblemType"]["DataType"].isLowPrecisionComplex()):
        reject(state, printRejectionReason, "Complex WMMA de-interleave does not support %s/%s MAC operands for DataType %s" \
               % (state["ProblemType"]["MacDataTypeA"], state["ProblemType"]["MacDataTypeB"], state["ProblemType"]["DataType"]))
        return
      if state["InterleaveAlpha"] == 1:
        reject(state, printRejectionReason, "Matrix instruction doesn't support InterleaveAlpha")
        return
      if state["ProblemType"]["DataType"].isInt8():
        if not isaInfoMap[isa].archCaps["SupportsSmallKInt8Mfma"]:
          if tuple(state["MatrixInstruction"])[:3] in ((32, 32, 8), (16, 16, 16)):
            reject(state, printRejectionReason, "v_mfma_i32_32x32x8 and v_mfma_i32_16x16x16 have been deprecated in gfx94x")
            return
      if state["ProblemType"]["ComputeDataType"].isDouble():
        # See [4,4,4,4] snop for more info
        if state["MatrixInstruction"] == [4,4,4,4] and (not isaInfoMap[isa].archCaps["SupportsMfma4x4x4x4"]) and state["_ScheduleIterAlg"] == 3:
          reject(state, printRejectionReason, "Currently Matrix instructions [4,4,4,4] is disabled.")
          return
      if state["UseF32XEmulation"]:
        if not isaInfoMap[isa].archCaps["HasF32XEmulation"]:
          reject(state, printRejectionReason, "Missing emulation for F32X")
          return
        if state["_ScheduleIterAlg"] not in (0, 1, 3):
          reject(state, printRejectionReason, "F32X emulation requires ScheduleIterAlg to be one of {0, 1, 3}")
          return
        if tuple(state["MatrixInstruction"])[:3] in ((16, 16, 8), (16, 16, 16), (32, 32, 4)):
          reject(state, printRejectionReason, "tf32 emulation currently only supports mfma MI 16x16x32 and 32x32x16")
          return

    else:
      if not state["ProblemType"]["HighPrecisionAccumulate"] \
         and state["ProblemType"]["ComputeDataType"].numRegisters() > state["ProblemType"]["DataType"].numRegisters() :
        reject(state, printRejectionReason, "For non-MI Kernel, if sizeof(ComputeDataType) > sizeof(DataType), " + \
         "Please add the following config:" + \
         "\n - HighPrecisionAccumulate: True")
        return
      if state["ProblemType"]["Sparse"]:
        reject(state, printRejectionReason, "Sparse A problem is only supported by SMFMA MI kernel.")
        return

      if state["ThreadTile0"] > 16 or state["ThreadTile1"] > 16:
        reject(state, printRejectionReason, "Invalid value for ThreadTile")
        return

      if state["_ScheduleIterAlg"] == 2 or state["_ScheduleIterAlg"] == 3:
        reject(state, printRejectionReason, "SIA2 and SIA3 only support MatrixInstruction")
        return

    if state["ProblemType"]["Tensor0"]==0:
      state["ThreadTileA"] = state["ThreadTile0"]
      state["ThreadTileB"] = state["ThreadTile1"]
      state["SubGroupA"] = state["SubGroup0"]
      state["SubGroupB"] = state["SubGroup1"]
      state["MacroTileA"] = state["MacroTile0"]
      state["MacroTileB"] = state["MacroTile1"]
      if state["EnableMatrixInstruction"]:
        state["MIWaveTileA"] = state["MIWaveTile"][0]
        state["MIWaveTileB"] = state["MIWaveTile"][1]
    else:
      state["ThreadTileB"] = state["ThreadTile0"]
      state["ThreadTileA"] = state["ThreadTile1"]
      state["SubGroupB"] = state["SubGroup0"]
      state["SubGroupA"] = state["SubGroup1"]
      state["MacroTileB"] = state["MacroTile0"]
      state["MacroTileA"] = state["MacroTile1"]
      if state["EnableMatrixInstruction"]:
        state["MIWaveTileA"] = state["MIWaveTile"][1]
        state["MIWaveTileB"] = state["MIWaveTile"][0]

    if state["ProblemType"]["Sparse"] == 2 and state["DirectToVgprSparseMetadata"]:
      reject(state, printRejectionReason, "Sparse B does not supprot DirectToVgprSparseMetadata")
      return


    if state["ProblemType"]["Sparse"]:
      state["LocalWriteUseSgprMetadata"] = False
      if state["ProblemType"]["Sparse"] == 2:
        if not state["DirectToVgprSparseMetadata"]:
          state["ThreadTileMetadata"] = state["ThreadTileB"]
          state["SubGroupMetadata"] = state["SubGroupB"]
          state["MacroTileMetadata"] = state["MacroTileB"]
          state["WaveSeparateGlobalReadMetadata"] = state["WaveSeparateGlobalReadB"]
          state["ProblemType"]["MirrorDimsMetadata"]  = list(state["ProblemType"]["MirrorDimsB"])
          state["VectorWidthMetadata"] = state["VectorWidthB"]
        if state["EnableMatrixInstruction"]:
          state["MIWaveTileMetadata"] = state["MIWaveTileB"]
        if state["DirectToLdsMetadata"] and not state["DirectToLdsB"]:
          state["DirectToLdsMetadata"] = 0
      else:
        if not state["DirectToVgprSparseMetadata"]:
          state["ThreadTileMetadata"] = state["ThreadTileA"]
          state["SubGroupMetadata"] = state["SubGroupA"]
          state["MacroTileMetadata"] = state["MacroTileA"]
          state["WaveSeparateGlobalReadMetadata"] = state["WaveSeparateGlobalReadA"]
          state["ProblemType"]["MirrorDimsMetadata"]  = list(state["ProblemType"]["MirrorDimsA"])
          state["VectorWidthMetadata"] = state["VectorWidthA"]
        if state["EnableMatrixInstruction"]:
          state["MIWaveTileMetadata"] = state["MIWaveTileA"]
        if state["DirectToLdsMetadata"] and not state["DirectToLdsA"]:
          state["DirectToLdsMetadata"] = 0
    elif not state["ProblemType"]["Sparse"]:
      state["DirectToVgprSparseMetadata"] = False
      state["DirectToLdsMetadata"] = 0
      state["MIWaveTileMetadata"] = 0

    # An unsuffixed NonTemporal sets A, B, C, D, Gate and Metadata only; MXSA, MXSB, E and WS need
    # their own NonTemporal<tensor> key. (An unsuffixed TemporalHint or NonVolatile, above, is
    # expanded over every tensor.)
    # Under TDMFuse=1/2/3 a data tensor (A or B) and its scale tensor(s) share one tensor_load_to_lds
    # whose th/scope/nv bits are instruction-wide. The data tensor decides: its TemporalHint,
    # NonTemporal and NonVolatile are emitted for that
    # instruction (see tdmHintDeciders), so the generated asm follows A/B. Under TDMFuse=0 a field
    # is emitted only when the members of each set ({A,B}, {MXSA,MXSB}) agree.
    if state["NonTemporal"] != -1:
      state["NonTemporalA"] = state["NonTemporal"]
      state["NonTemporalB"] = state["NonTemporal"]
      state["NonTemporalC"] = state["NonTemporal"]
      state["NonTemporalD"] = state["NonTemporal"]
      state["NonTemporalGate"] = state["NonTemporal"]
      state["NonTemporalMetadata"] = state["NonTemporal"]

    droppedNT = sorted(
      "NonTemporal%s"%ch for ch in ("",) + _cacheHintTensors
      if state.get("NonTemporal%s"%ch, 0) >= 4
    )
    if droppedNT and ntBitIgnored(isaInfoMap[isa].asmCaps):
      reject(state, printRejectionReason,
             "NonTemporal 4-7 set the nt bit (0x4), which TemporalHint replaces wherever th: modifiers "
             "exist, so they emit what NonTemporal & 3 emits (%s): set each to NonTemporal & 3, and use "
             "TemporalHint*=1 (TH_NT) for non-temporal hints"
             % ", ".join("%s=%d emits %d" % (key, state[key], state[key] & 3) for key in droppedNT))
      return

    if isaInfoMap[isa].asmCaps.get("HasTHModifier", False):
      # No nt bit here: resolve auto NonTemporalGate to 0 before the scope check reads its bits.
      if state["NonTemporalGate"] == -1:
        state["NonTemporalGate"] = 0
      reservedLoadHints = [
        "TemporalHint%s"%ch for ch in _cacheHintLoadTensors
        if state["TemporalHint%s"%ch] == 7
      ]
      if reservedLoadHints:
        reject(
          state,
          printRejectionReason,
          "TemporalHint=7 is reserved for loads (%s)" % ", ".join(reservedLoadHints),
        )
        return

      # TODO: Remove this reject once amdclang++ supports SCOPE_SYS with LU/WB hints.
      invalidScopeParams = [
        "NonTemporal%s"%ch for ch in _cacheHintTensors
        if state["TemporalHint%s"%ch] == 3 and state["NonTemporal%s"%ch] & 0x3 == 0x3
      ]
      if invalidScopeParams:
        reject(
          state,
          printRejectionReason,
          "TemporalHint=3 maps to LU/WB and is not valid with SCOPE_SYS (%s)"
          % ", ".join(invalidScopeParams),
        )
        return

    # Init vars early since there are early-exit return statements below
    # tentative init for UseGeneralizedNLCOneA/B
    # set True for DTL
    state["UseGeneralizedNLCOneA"] = state["DirectToLdsA"]
    state["UseGeneralizedNLCOneB"] = state["DirectToLdsB"]
    state["UseGeneralizedNLCOneMetadata"] = state["ProblemType"]["Sparse"] and state["DirectToLdsMetadata"]

    state["UseGeneralizedNLCOneMXSA"] = False
    state["UseGeneralizedNLCOneMXSB"] = False

    state["LocalWriteUseSgprA"] = False
    state["LocalWriteUseSgprB"] = False
    state["LocalWriteUseSgprMetadata"] = False
    state["StoreSwapAddr"] = False

    if state["WorkGroupMappingXCC"] == -1:
      if not isPersistent(state):
        reject(state, printRejectionReason, "Auto WGMXCC requires persistent execution.")
        return False
      if state["PersistentXCCMapping"] != 0:
        reject(state, printRejectionReason, "Cannot use auto WGMXCC with SKXCC.")
        return False

    if state["WorkGroupMapping"] == 0:
      if state["WorkGroupMappingXCC"] == -1:
        if not isPersistent(state):
          reject(state, printRejectionReason, "Auto WGM requires persistent execution.")
          return False

    problemType = state["ProblemType"]

    for (tc,batchMask) in (('A', 0x1), ('B', 0x2)):
      freeDims = [i for i in problemType["IndexAssignments%s"%tc] if i in problemType["IndicesFree"]]
      if not freeDims:
        reject(state, printRejectionReason, "tensor%s contains no free indices.")
        return False

    # Determine which indices will be packed together as this impacts several different parms (sizes, magic numbers, etc)
    # The order in PackedC*Indices also determines the order that dimensions are packed - the first elements in
    # the list are the fastest-moving elements.
    # The store code optimizes for C0 being the coalesced dimension and C1 the perp dimension.
    # C0/C1 indices can come from IndexAssignmentsA or IndexAssignmentsB
    # grid size [0,1]
    state["PackedC0IdxChars"] = []
    state["PackedC0IndicesX"] = []
    indexChars = INDEX_CHARS
    # Pack all the dimensions (free) of A into grid[0]

    if problemType["Index0"] in problemType["IndexAssignmentsA"]:
      tc0 = 'A'
      tc1 = 'B'
    else:
      tc0 = 'B'
      tc1 = 'A'
    assert(isPackedIndex(state, problemType["Index01A"]))
    assert(isPackedIndex(state, problemType["Index01B"]))

    # Pack all the dimensions (batch and free) of A into grid[0]
    for idx in problemType["IndexAssignments%s"%tc0]:
      if isPackedIndex(state, idx):
        assert (idx < problemType["NumIndicesC"])
        state["PackedC0IdxChars"].append("%s" % indexChars[idx])
        state["PackedC0IndicesX"].append(idx)

    state["PackedC1IdxChars"] = []
    state["PackedC1IndicesX"] = []
    for idx in problemType["IndexAssignments%s"%tc1]:
      if isPackedIndex(state, idx):
        assert (idx < problemType["NumIndicesC"])
        state["PackedC1IdxChars"].append("%s" % indexChars[idx])
        state["PackedC1IndicesX"].append(idx)

    # If dims are packed, then need to ensure a global vector load isn't split by a tensor dim
    # (since this could result in non-contiguous addresses)
    # Current implementation ensures that the vector load is not partial across the Free* boundary:
    # GlobalReadVectorWidth=1 will always meet this requirement.
    # (TODO - could make this more sophisticated if dims use default strides and are thus contiguous)
    packedC0 = len(state["PackedC0IdxChars"])>1
    packedC1 = len(state["PackedC1IdxChars"])>1

    # MX scale layout + transport are validated by the MXLoadInst /
    # MXScaleFormat derivation below (search for "MX scale layout & transport
    # derivation").

    bufferLoad = state["BufferLoad"] and state["KernelLanguage"] == "Assembly"
    if not bufferLoad:
      state["DirectToLds"] = 0
      state["DirectToLdsA"] = False
      state["DirectToLdsB"] = False
      state["_UseSgprForGRO"] = False
      # StaggerU only works with source kernels, or with BufferLoad.
      state["StaggerU"] = 0
      if state["PrefetchGlobalRead"] >= 2:
        reject(state, printRejectionReason, "BufferLoad=0 does not support PrefetchGlobalRead>=2")
        return
      if state["DirectToVgprA"]:
        reject(state, printRejectionReason, "DirectToVgprA requires BufferLoad")
        return
      if state["DirectToVgprB"]:
        reject(state, printRejectionReason, "DirectToVgprB requires BufferLoad")
        return
      if problemType["UseBias"]:
        reject(state, printRejectionReason, "BufferLoad=0 does not support UseBias due to no suppress no load.")
        return
      if problemType["Sparse"]:
        reject(state, printRejectionReason, "BufferLoad=0 does not support Sparse due to VGPR pressure from non-SRD addressing")
        return
      if problemType["GroupedGemm"]:
        reject(state, printRejectionReason, "BufferLoad=0 does not support GroupedGemm")
        return
      # Sub-dword types (fp8, int8, fp16, bf16) have correctness issues with flat
      # addressing: tail loop reload uses globalread_gpr_record not populated for
      # flat path, and edge/tail global reads produce wrong results.
      if problemType["DataType"].numBytes() < 4:
        reject(state, printRejectionReason, "BufferLoad=0 does not support sub-dword data types (flat addressing not validated)")
        return
      if state["TDMInst"]:
        reject(state, printRejectionReason, "BufferLoad=0 does not support TDMInst")
        return

    #These modes only work under certain conditions, apply them here:
    #  - The "NoLoad" loop is only generated if PrefetchGlobalRead>0
    #  - And Suppress does not work if GSU>1 for some reason
    if state["SuppressNoLoadLoop"]:
      _vgprLoopModel = state.get("UseLoopModel", False)
      _supportedPgr = state["PrefetchGlobalRead"] == 1 or (
          _vgprLoopModel and state["PrefetchGlobalRead"] > 0)
      if not (bufferLoad and _supportedPgr
              and (state["GlobalSplitU"] == 1 or state["GlobalSplitU"] == -1)):
        state["SuppressNoLoadLoop"] = False

    # Stated VgprGroup/VgprAlloc force the no-load loop off only when the guard above allows it.
    # Registers.calculate must not set the flag. A derived ring that carries is decided once the
    # dials are known, in deriveLoopModelDepthUParameters.
    _statedLoopModelRegisters = [
        name
        for side in ("A", "B")
        for name in ("VgprGroup" + side, "VgprAlloc" + side)
        if state.get(name) is not None and int(state[name]) != -1
    ]
    if (_statedLoopModelRegisters and state.get("UseLoopModel", False)
        and bufferLoad
        and (state["PrefetchGlobalRead"] == 1 or state["PrefetchGlobalRead"] > 0)
        and state["GlobalSplitU"] in (1, -1)):
      state["SuppressNoLoadLoop"] = True

    #print("PackedC0IdxChars", state["PackedC0IdxChars"])
    #print("PackedC1IdxChars", state["PackedC1IdxChars"])

    #
    # UnrollMajorLDS{A,B}
    #   0: means M/N is contiguous in LDS
    #   1: means K is contiguous in LDS
    #
    # TLU{A,B}
    #   1: means M/N is contiguous in global memory
    #   0: means K is contiguous in global memory
    #
    if state["EnableMatrixInstruction"]:
      if state["TransposeLDS"] == -1:
        if state["ProblemType"]["TLUA"] and state["ProblemType"]["TLUB"]:
          state["TransposeLDS"] = 0
        else:
          state["TransposeLDS"] = 1
      if state["TransposeLDS"] == 0:
        state["UnrollMajorLDSA"] = 0
        state["UnrollMajorLDSB"] = 0
      elif state["TransposeLDS"] == 1:
        state["UnrollMajorLDSA"] = not state["ProblemType"]["TLUA"]
        state["UnrollMajorLDSB"] = not state["ProblemType"]["TLUB"]
      elif state["TransposeLDS"] == 2:
        state["UnrollMajorLDSA"] = 1
        state["UnrollMajorLDSB"] = 1
    else: # mac instruction
      if state["UseDotInstruction"]:
        # dot2: force TLDS = 2
        if state["TransposeLDS"] not in [-1,2]:
          reject(state, "dot2 kernel does not support TransposeLDS != 2")
        state["TransposeLDS"] =  2
        state["UnrollMajorLDSA"] = True
        state["UnrollMajorLDSB"] = True
      else:
        state["TransposeLDS"] =  0
        state["UnrollMajorLDSA"] = False
        state["UnrollMajorLDSB"] = False

    def findSparseVectorWidth(steps, optVW):
      if steps == 0:
        return optVW
      optVW_new = max(optVW // 2, 1)
      if optVW_new == 1:
        return optVW
      else:
        return findSparseVectorWidth(steps-1, optVW_new)

    # Save whether VW was auto-derived (-1) for TDM VW fallback in depthUIteration
    state.setdefault("_inputVWA_was_auto", state["VectorWidthA"] == -1)
    state.setdefault("_inputVWB_was_auto", state["VectorWidthB"] == -1)

    if state["VectorWidthA"] == -1:
      if state["EnableMatrixInstruction"]:
        regPerElem = state["ProblemType"]["MacDataTypeA"].numRegisters()
        optVW = _defaultVectorWidth(regPerElem)
        if state.get("LDSSegmentARotate") == 1:
          optVW = min(optVW, 1 << (max(state["MIWaveTile"][0] // 2, 1).bit_length() - 1))
        while 1:
          if state["MIWaveTile"][0] % optVW == 0:
            state["VectorWidthA"] = optVW
            break
          else:
            optVW //= 2
        if state["ProblemType"]["Sparse"] == 1:
          state["VectorWidthA"] = max(findSparseVectorWidth(2, state["VectorWidthA"]), 1)
        state["VectorWidthA"] = _capSplitVectorWidth(state, "A", state["VectorWidthA"])
      else:
        state["VectorWidthA"] = 1

    if state["VectorWidthB"] == -1:
      if state["EnableMatrixInstruction"]:
        regPerElem = state["ProblemType"]["MacDataTypeB"].numRegisters()
        optVW = _defaultVectorWidth(regPerElem)
        if state["LDSSegmentBRotate"] == 1:
          optVW = min(optVW, 1 << (max(state["MIWaveTile"][1] // 2, 1).bit_length() - 1))
        while 1:
          if state["MIWaveTile"][1] % optVW == 0:
            state["VectorWidthB"] = optVW
            break
          else:
            optVW //= 2
        if state["ProblemType"]["Sparse"] == 2:
          state["VectorWidthB"] = max(findSparseVectorWidth(2, state["VectorWidthB"]), 1)
        state["VectorWidthB"] = _capSplitVectorWidth(state, "B", state["VectorWidthB"])
      else:
        state["VectorWidthB"] = 1

    # Element sizes that have a ds_load_tr* read: ds_load_tr4_b64, tr6_b96,
    # tr8_b64 and tr16_b128. Keep in step with the arms of isLDSTrEnabled below.
    _LDS_TR_READ_BYTES = (0.5, 0.75, 1, 2)
    # VW vs ONE TDMSPLIT REGION -- the check lives at the earlier TDMSplit block, NOT here.
    #
    # It belongs at that site, in that form, for two reasons:
    #
    #  * The read ADDRESS is already right.  `LraTileAssignment` folds the wave offset into the
    #    local-read address (`wOffset = wtid0 * strideWave`, `strideWave = numTileInInst *
    #    matrixInstT * VectorWidth`), and an MT split under unroll-major leaves the regions
    #    CONTIGUOUS, so wave `w` starting at row `w*strideWave` lands at region `w`'s base with no
    #    separate region term.  The gate's wording ("its reads address the wrong one") does not
    #    hold for this layout.
    #  * Ordering uses the exact per-agent frame address, not a unioned memory token:
    #    `theta.Hop.region_agent_relative` says the explicit region term is zero because the wave
    #    offset already selected this agent's region. Other agents are symmetric.
    #
    # Moving the check here so it also fired for an auto `VectorWidth` would REJECT the fp8
    # split cells, which is coverage loss for a shape whose address is correct.  Leaving the
    # check where it was keeps behaviour exactly as it was before this work.

    def isLDSTrEnabled(asmCaps: Dict, hasLDSTrans: bool, unrollMajorLDS: bool, dtv: bool, numBytes: int):
      if unrollMajorLDS:
        return False

      if not hasLDSTrans:
        return False

      if numBytes == 0.5:
        # False on gfx950: the probe assembles ds_load_tr4_b64, the gfx1250
        # spelling; gfx9 calls it ds_read_b64_tr_b4.  Harmless today (the
        # subtile path emits it directly), but fixing the probe would flip this
        # true and reach LDS padding off the subtile path -- own change.
        return asmCaps["HasLDSTrB64B4"]
      elif numBytes == 0.75:
        return asmCaps["HasLDSTrB96B6"]
      elif numBytes == 1:
        return asmCaps["HasLDSTrB64B8"]
      elif numBytes == 2:
        return asmCaps["HasLDSTrB64B16"] or asmCaps["HasLDSTrB128B16"]
      return False

    numBytesA = state["ProblemType"]["MacDataTypeA"].numBytes()
    numBytesB = state["ProblemType"]["MacDataTypeB"].numBytes()
    isa = tuple(state["ISA"])
    # state["enableLDSTrA"] = state["LDSTrInst"] and isaInfoMap[isa].asmCaps["HasLDSTr"] and numBytes == 2 \
    #         and not state["UnrollMajorLDSA"] and not state["DirectToVgprA"]
    # state["enableLDSTrB"] = state["LDSTrInst"] and isaInfoMap[isa].asmCaps["HasLDSTr"] and numBytes == 2 \
    #         and not state["UnrollMajorLDSB"] and not state["DirectToVgprB"]
    # TODO- Is it possible for devices with asmCaps["HasLDSTr"], we automatically use it when UnrollMajorLDS=0
    #       Supporting manually transpose load when having "HasLDSTr" is not worthy.
    state["enableLDSTrA"] = isLDSTrEnabled(isaInfoMap[isa].asmCaps, state["LDSTrInst"], state["UnrollMajorLDSA"], state["DirectToVgprA"], numBytesA)
    state["enableLDSTrMXSA"] = False
    state["enableLDSTrB"] = isLDSTrEnabled(isaInfoMap[isa].asmCaps, state["LDSTrInst"], state["UnrollMajorLDSB"], state["DirectToVgprB"], numBytesB)
    state["enableLDSTrMXSB"] = False
    state["enableLDSTrMetadata"] = state["ProblemType"]["Sparse"] and state["ProblemType"]["MetadataLayout"] \
      and isLDSTrEnabled(isaInfoMap[isa].asmCaps, hasLDSTrans=True, unrollMajorLDS=False, dtv=False, numBytes=1)

    # This reject kernels in 950 logic yaml, temporarily comment it out.
    # finalLDSTrInst = state["enableLDSTrA"] or state["enableLDSTrB"]
    # if state["LDSTrInst"] != finalLDSTrInst:
    #   # This means LDSTrInst=True, but none of A/B can be enabled (False)
    #   reject(state, printRejectionReason, "LDSTrInst is True but none of A/B can be enabled")
    #   return

    state["enableGLTrA"] = state["DirectToVgprA"] and state["ProblemType"]["TLUA"] \
      and ((numBytesA == 1 and isaInfoMap[isa].asmCaps["HasGLTr8B64"]) \
        or (numBytesA == 2 and isaInfoMap[isa].asmCaps["HasGLTr16B128"]) \
      )
    state["enableGLTrB"] = state["DirectToVgprB"] and state["ProblemType"]["TLUB"] \
      and ((numBytesB == 1 and isaInfoMap[isa].asmCaps["HasGLTr8B64"]) \
        or (numBytesB == 2 and isaInfoMap[isa].asmCaps["HasGLTr16B128"]) \
      )
    if state["ProblemType"]["Sparse"]:
      # ON/OFF the sourceswap according to the sparse type automatically
      state["SourceSwap"] = False if state["ProblemType"]["Sparse"] == 1 else True
    # Normalise LDSTrStoreShuffle to 0 where the shuffle could not run regardless of what the
    # yaml asked for: without enableLDSTrA there is no layout to bridge, and storeRemap is the
    # alternative bridge rather than a companion. 1 and 2 would emit the same assembly as 0 in
    # those cases, so collapsing them keeps one kernel name instead of three.
    # VectorWidthA == 1 lands here too: the shuffle is a no-op at 1, so an explicit
    # VectorWidthA: 1 with LDSTrStoreShuffle 1 or 2 must not get its own kernel name.
    # Checked here rather than with the other VectorWidthA preconditions because
    # StoreRemapVectorWidth is not final until the block just above.
    if not (state["enableLDSTrA"] and state["VectorWidthA"] > 1 and state["SourceSwap"] \
      and not state["ProblemType"]["MXBlockA"]) or state["StoreRemapVectorWidth"] > 0:
      # Say why, but only when the yaml actually asked for the shuffle. The default is 0, so
      # warning unconditionally would fire for every kernel that never wanted it.
      if state["LDSTrStoreShuffle"]:
        if not state["enableLDSTrA"]:
          _ssWhy = "enableLDSTrA is off (needs LDSTrInst, a 1- or 2-byte MacDataTypeA, " \
                   "UnrollMajorLDSA off and DirectToVgprA off)"
        elif state["VectorWidthA"] <= 1:
          _ssWhy = "VectorWidthA is %u -- the shuffle is a no-op at 1" % state["VectorWidthA"]
        elif not state["SourceSwap"]:
          _ssWhy = "SourceSwap is off (the store takes vectorWidth0 = VectorWidthA only in " \
                   "SourceSwap mode)"
        elif state["ProblemType"]["MXBlockA"]:
          _ssWhy = "MXBlockA is set: A would be read in the ds_read_tr VW=1 row order while " \
                   "VectorWidthMXSA inherits VectorWidthA and the scale reads stay " \
                   "VW-interleaved (enableLDSTrMXSA is always False), so rows would be " \
                   "scaled wrongly and the epilogue shuffle cannot undo it"
        elif state["StoreRemapVectorWidth"] > 0:
          _ssWhy = "StoreRemapVectorWidth is %u -- storeRemap is the alternative bridge, " \
                   "not a companion" % state["StoreRemapVectorWidth"]
        else:
          _ssWhy = "UnKnown"
        # The clamp below only moves VectorWidthA when it is currently > 1; saying so when the
        # reason IS that it is already 1 would be nonsense.
        _ssClamp = " VectorWidthA %u will be clamped to 1." % state["VectorWidthA"] \
                   if (state["enableLDSTrA"] and state["VectorWidthA"] > 1) else ""
        printWarning("LDSTrStoreShuffle %u requested but disabled: %s.%s"
                     % (state["LDSTrStoreShuffle"], _ssWhy, _ssClamp))
      state["LDSTrStoreShuffle"] = 0

    # enableLDSTrA used to clamp VectorWidthA unconditionally: ds_read_tr fixes the lane->row
    # stride at 1, so a wider store had nothing to read. storeShuffleForLDSTrVW lifts that by
    # re-ordering the accumulators in the epilogue, but only when asked -- LDSTrStoreShuffle 0
    # keeps the old clamp so kernels that predate the shuffle are unaffected, including the
    # ones that leave VectorWidthA at -1 and would otherwise be auto-promoted to 2/4/8 (which
    # changes both their performance and, at VectorWidthA > 8, whether they build at all).
    # The clamp is silent rather than a rejection because that is what it did before.
    if state["enableGLTrA"] or (state["enableLDSTrA"] and state["LDSTrStoreShuffle"] == 0):
      state["VectorWidthA"] = 1

    if state["enableLDSTrB"] or state["enableGLTrB"]:
      state["VectorWidthB"] = 1

    for tc in ("A", "B"):
      cap = _splitVectorWidthCap(state, tc)
      if cap is not None and state["VectorWidth%s" % tc] > cap:
        reject(state, printRejectionReason,
               "TDMSplit%s=1 cuts %s's M/N axis, so VectorWidth%s=%u cannot span the whole "
               "MIWaveTile (%u): use at most %u, or -1"
               % (tc, tc, tc, state["VectorWidth%s" % tc],
                  state["MIWaveTile"][0 if tc == "A" else 1], cap))
        return

    if state["ProblemType"]["Sparse"]:
      if not state["DirectToVgprSparseMetadata"]:
        state["VectorWidthMetadata"] = state["VectorWidthA"] if state["ProblemType"]["Sparse"] == 1 else state["VectorWidthB"]

    # ds_load_tr_b64_b8 always writes 2 VGPRs. When the MFMA/SWMMAC only consumes
    # MIInputPerThreadMetadata // bpr < 2 VGPRs of metadata per unroll iteration (fp16/bf16
    # inputs, where MIInputPerThreadMetadata is 4 bytes = 1 VGPR), the second VGPR is dead
    # weight. widerLDSTrMetadata turns that waste into a saving, in two halves:
    #   - LraTileAssignment points the lanes that feed the high VGPR one unroll iteration
    #     further, so it holds the NEXT iteration's metadata instead of a duplicate of the
    #     low VGPR (which is what multiplyBy == 2 would otherwise give).
    #   - LocalRead then has the even iteration issue the read and the odd iteration issue
    #     none; the odd iteration's MFMA reads the high VGPR in place.
    state["widerLDSTrMetadata"] = 0
    if state["enableLDSTrMetadata"]:
      bpr = 4  # KernelWriter.bpr; not imported here because KernelWriter imports us
      instVgprs = 2
      # HasWMMA_V3 rather than the ds_load_tr capability that gates enableLDSTrMetadata:
      # wider's premise is that the high VGPR is a bit-for-bit duplicate of the low one,
      # which comes from SWMMAC's wave32 lane mapping (multiplyBy == 2 makes lane L and
      # lane L+8 address the same metadata, and the LRA shift re-points the second half at
      # the next unroll iteration). gfx950 reaches this code too -- it has the same
      # ds_load_tr_b64_b8 -- but its SMFMAC takes 2 bytes of metadata per thread for 16-bit
      # inputs and 4 for 8-bit, over wave64. MIInputPerThreadMetadata // bpr < instVgprs
      # holds there for an unrelated reason, so the lane shift would move lanes that are not
      # duplicates. Leave that path on one read per iteration until the mapping is derived
      # and validated on the hardware.
      # One ds_load_tr_b64_b8 delivers instVgprs VGPRs. Wider is the case where an unroll
      # iteration consumes exactly one of them, so a single read covers exactly two
      # iterations and the second VGPR -- a duplicate of the first under multiplyBy == 2 --
      # can be re-pointed at the next iteration. Equality, not "fits in fewer than two":
      # metadata narrower than a VGPR (gfx950's 2 bytes for 16-bit inputs) would put two
      # iterations in the same register, and selecting between their halves is not something
      # the SMFMAC/SWMMAC metadata operand can express -- it is emitted as a bare register.
      # Such a layout could still pair up by spending one whole VGPR per iteration and
      # wasting the rest, but that is a different read mapping than the one implemented here.
      #
      # The equality covers the data layout; HasWMMA_V3 covers the lane mapping, which it
      # cannot see. The shift in LraTileAssignmentTransposedMFMAB8 assumes multiplyBy == 2
      # leaves the high VGPR a bit-for-bit duplicate of the low one -- that is read off the
      # wave32 transpose and uses WavefrontSize directly, so it is a SWMMAC fact, not a
      # property of ds_load_tr_b64_b8.
      #
      # gfx950 has the instruction and would satisfy the equality with its 4 bytes for 8-bit
      # inputs, but it runs SMFMAC over wave64, where that assumption is unverified. It does
      # not reach here today for an unrelated reason -- the HasLDSTrB64B8 probe assembles
      # "ds_load_tr8_b64", the gfx1250 spelling, while gfx9 calls the same instruction
      # "ds_read_b64_tr_b8", so the cap reads false and enableLDSTrMetadata never turns on.
      # Correcting that probe is a reasonable change for someone to make knowing nothing of
      # this gate, and it would otherwise hand wider to wave64 silently. Drop HasWMMA_V3 once
      # the lane mapping has been derived and validated there.
      state["widerLDSTrMetadata"] = 1 if (state["MIInputPerThreadMetadata"] == bpr
                                          and isaInfoMap[isa].asmCaps["HasWMMA_V3"]) else 0
      state["VectorWidthMetadata"] = 1
      # The metadata read and the sparse operand's read used to be required to share a
      # VectorWidth, which forced VectorWidthA=1 for Sparse==1 and VectorWidthB=1 for
      # Sparse==2. That coupling is gone on the A side: ds_read_tr fixes the metadata read at
      # VW=1 in the tile direction regardless (lrvwTileMetadata, KernelWriter.py), and A's
      # VW>1 is now expressed in the epilogue by storeShuffleForLDSTrVW rather than in the
      # read geometry, so the two no longer have to agree. Sparse==2 still clamps B, but for
      # an unrelated reason -- see the enableLDSTrB clamp: N is the strided direction of C/D.
      if state["ProblemType"]["Sparse"] == 1:
        state["VectorWidthA"] = 1
      elif state["ProblemType"]["Sparse"] == 2:
        state["VectorWidthB"] = 1

    if state["_ScheduleIterAlg"] == 2:
      state["ExpandPointerSwap"] = True
      print2("\nSet SIA=2, force ExpandPointerSwap=1")

    if state["ExpandPointerSwap"]:
      # Pointer swap only used if PGR==1 or (PGR>1 and double/double complex) - so set ExpandPointerSwap=0 here
      # So far, EPS=1 and PGR>1 works only with double/double complex.
      #if not (bufferLoad and state["PrefetchGlobalRead"] == 1):
      if not (bufferLoad and ( state["PrefetchGlobalRead"] == 1 \
              or (state["PrefetchGlobalRead"] > 1 and \
                  (state["ProblemType"]["DataType"].isDouble() or state["ProblemType"]["DataType"].isDoubleComplex()))
              or (state["ProblemType"]["Sparse"] and state["DirectToVgprSparseMetadata"]))):
        state["ExpandPointerSwap"] = False

    if state["ProblemType"]["FusedA2A"] == "A2AGemm" and isa[:2] == (12, 5):
      state["ExpandPointerSwap"] = False

    #################################################################
    # ForceUnrollSubIter requirements
    # - Needs PGR > 0, double buffer
    # - MIWaveTile must be even and larger than 2
    # - TLU{A,B} cases only supported if using LdsTR or if VPerm not needed (size{A,B} >= 4)
    # - Not supported for mixed precision cases currently
    # - For non-CMS F32X kernels, SubIter is disabled after CMS check because
    #   the default scheduler's sub-tiling conflicts with F32X pack code.
    TLUA = state["ProblemType"]["TLUA"]
    TLUB = state["ProblemType"]["TLUB"]
    def _canEnableSubIter():
      sizeDataTypeA = state["ProblemType"]["DataTypeA"].numBytes()
      sizeDataTypeB = state["ProblemType"]["DataTypeB"].numBytes()
      sizeDataType = state["ProblemType"]["DataType"].numBytes()
      return (
        state["EnableMatrixInstruction"] and not state["ExpandPointerSwap"]
        and state["DepthU"] == state["MatrixInstK"] and state["PrefetchGlobalRead"] and not state["1LDSBuffer"]
        and (state["MIWaveTile"][0] > 2  and state["MIWaveTile"][1] > 2)
        and (state["MIWaveTile"][0] % 2 == 0 and state["MIWaveTile"][1] % 2 == 0)
        and (sizeDataTypeA == sizeDataType) and (sizeDataTypeB == sizeDataType)
        and ((TLUA == False or state["enableLDSTrA"] or sizeDataTypeA >= 4) and (TLUB == False or state["enableLDSTrB"] or sizeDataTypeB >= 4) )
        and (not state["ProblemType"]["Sparse"] or state["TransposeLDSMetadata"])
        and not state["TDMInst"]
      )

    def _applySubIterSetting(enable):
      if enable:
        state["ForceUnrollSubIter"] = True
        state["numSubTiles"] = 2
      else:
        state["ForceUnrollSubIter"] = False
        state["numSubTiles"] = 1

    _applySubIterSetting(_canEnableSubIter())
    if state["ForceUnrollSubIter"]:
      state["ClusterLocalRead"] = 1
      setPerOperandUnderLoopModel(state, "ClusterLocalRead", 1)
      state["TailloopInNll"] = False

    if state["VectorWidthA"] == -1:
      if state["EnableMatrixInstruction"]:
        regPerElem = state["ProblemType"]["MacDataTypeA"].numRegisters()
        optVW = _defaultVectorWidth(regPerElem)
        if state.get("LDSSegmentARotate") == 1:
          optVW = min(optVW, 1 << (max(state["MIWaveTile"][0] // 2, 1).bit_length() - 1))
        while 1:
          if state["MIWaveTile"][0] % optVW == 0:
            state["VectorWidthA"] = optVW
            break
          else:
            optVW //= 2
        if state["ProblemType"]["Sparse"]:
          state["VectorWidthA"] = 1
        state["VectorWidthA"] = _capSplitVectorWidth(state, "A", state["VectorWidthA"])
      else:
        state["VectorWidthA"] = 1
    # VW adjustment for F32XEmu + TLU + SubIter
    # -> this logic does not work. Reject the kernel so far.
    if state["UseF32XEmulation"]:
      if TLUA and state["numSubTiles"] > 1 and state["MIWaveTile"][0] % (state["VectorWidthA"] * state["numSubTiles"]) != 0:
        # reject(state, printRejectionReason, "F32XEmulation + SubTiles requires MIWaveTile[0](%u) is multiple of VectorWidthA(%u) * 2"%(state["MIWaveTile"][0], state["VectorWidthA"]))
        # return
        # Many existing kernels are rejected with this condition.
        # So far, continue with VectorWidthA //=state["numSubTiles"]
        while state["MIWaveTile"][0] % (state["VectorWidthA"] * state["numSubTiles"]) != 0:
          state["VectorWidthA"] //= state["numSubTiles"]
        if state["SourceSwap"] and state["StoreVectorWidth"] > state["VectorWidthA"]:
          # need to adjust StoreVectorWidth in SourceSwap case
          state["StoreVectorWidth"] = state["VectorWidthA"]

    if state["VectorWidthB"] == -1:
      if state["EnableMatrixInstruction"]:
        regPerElem = state["ProblemType"]["MacDataTypeB"].numRegisters()
        optVW = _defaultVectorWidth(regPerElem)
        if state["LDSSegmentBRotate"] == 1:
          optVW = min(optVW, 1 << (max(state["MIWaveTile"][1] // 2, 1).bit_length() - 1))
        while 1:
          if state["MIWaveTile"][1] % optVW == 0:
            state["VectorWidthB"] = optVW
            break
          else:
            optVW //= 2
        if state["ProblemType"]["Sparse"]:
          state["VectorWidthB"] = 1
        state["VectorWidthB"] = _capSplitVectorWidth(state, "B", state["VectorWidthB"])
      else:
        state["VectorWidthB"] = 1
    # VW adjustment for F32XEmu + TLU + SubIter
    # -> this logic does not work. Reject the kernel so far.
    if state["UseF32XEmulation"]:
      if TLUB and state["numSubTiles"] > 1 and state["MIWaveTile"][1] % (state["VectorWidthB"] * state["numSubTiles"]) != 0:
        # reject(state, printRejectionReason, "F32XEmulation + SubTiles requires MIWaveTile[1](%u) is multiple of VectorWidthB(%u) * 2"%(state["MIWaveTile"][1],state["VectorWidthB"]))
        # return
        # Many existing kernels are rejected with this condition.
        # So far, continue with VectorWidthB //=state["numSubTiles"]
        while state["MIWaveTile"][1] % (state["VectorWidthB"] * state["numSubTiles"]) != 0:
          state["VectorWidthB"] //= state["numSubTiles"]

    # ds_read_tr hands lane L the tile row (m_base + L), so the A read is laid out VW=1 in
    # the tile direction whatever VectorWidthA is (see mTileOffset in Components/LocalRead.py).
    # VectorWidthA runs along M, which is contiguous in C/D, so VWA > 1 still pays for itself:
    # the accumulators are shuffled from the read's VW=1 row order into the store's
    # VW-interleaved order once in the epilogue (storeShuffleForLDSTrVW in KernelWriterAssembly).
    # The shuffle handles VectorWidthA 2, 4 and 8 and any MIWaveTile[0] that is a multiple of
    # it; its cost grows as VW*VW per group of VW tiles, so the wider settings want a
    # benchmark before use. Placed after the sparse block above because SourceSwap is not
    # final until then.
    if state["LDSTrStoreShuffle"]:
      vwA = state["VectorWidthA"]
      if vwA not in (2, 4, 8):
        reject(state, printRejectionReason, \
            "enableLDSTrA with VectorWidthA=%u: only 1, 2, 4 and 8 are implemented" % vwA)
        return
      if vwA > state["MatrixInstM"]:
        # lane = ((L << log2VW) & (MI-1)) | s needs the VW slots to fit inside one MI lane group.
        reject(state, printRejectionReason, \
            "enableLDSTrA with VectorWidthA(%u) > MatrixInstM(%u)" % (vwA, state["MatrixInstM"]))
        return
      if state["MIWaveTile"][0] % vwA != 0:
        reject(state, printRejectionReason, \
            "enableLDSTrA with VectorWidthA=%u requires MIWaveTile[0](%u) to be a multiple " \
            "of VectorWidthA" % (vwA, state["MIWaveTile"][0]))
        return
      # MIWaveGroup[0] > 1 is supported: the wave offset keeps the real VectorWidth
      # (strideWave in Components/LraTileAssignment.py) and the tile offset splits into
      # group/tile-in-group (mTileOffset in Components/LocalRead.py), so each wave still owns
      # exactly the VW*MatrixInstM rows the store assigns it and the shuffle stays within the
      # wave. MatrixInstBM > 1 has not been derived.
      if state["MatrixInstBM"] != 1:
        reject(state, printRejectionReason, \
            "enableLDSTrA with VectorWidthA>1 requires MatrixInstBM(%u) == 1" \
            % state["MatrixInstBM"])
        return
      if state["LocalSplitU"] > 1:
        reject(state, printRejectionReason, \
            "enableLDSTrA with VectorWidthA>1 does not support LocalSplitU>1 (LSU reduces " \
            "through LDS with its own element layout)")
        return
      if state["WavefrontSize"] != 32:
        # The shuffle's ds_bpermute addressing assumes one N group per MI_M lanes within a
        # 32-lane wave; wave64 has not been derived or validated.
        reject(state, printRejectionReason, \
            "enableLDSTrA with VectorWidthA>1 is only implemented for WavefrontSize 32 (got %u)" \
            % state["WavefrontSize"])
        return

    # The real value of "1LDSBuffer" will be determined later (when it is -1), not here

    # if state["EnableMatrixInstruction"] and not state["SourceSwap"] and (state["VectorWidthA"] > 1 or state["VectorWidthB"] > 1):
    #   reject(state, printRejectionReason, "not implement VectorWidth without SourceSwap")

    # TT0,1 both must be multiples of VW, b/c of rC, rA, rB
    if state["EnableMatrixInstruction"]:
      if (state["MIWaveTile"][0] % state["VectorWidthA"]) != 0:
        reject(state, printRejectionReason, "MIWaveTile0(%u) should be multiple of VectorWidthA(%u)" % (state["MIWaveTile"][0], state["VectorWidthA"]))
        return
      if (state["MIWaveTile"][1] % state["VectorWidthB"]) != 0:
        reject(state, printRejectionReason, "MIWaveTile0(%u) should be multiple of VectorWidthB(%u)" % (state["MIWaveTile"][1], state["VectorWidthB"]))
        return

    if len(problemType["IndicesSummation"]) > 1:
      # not supported with multiple summations, bug is maybe something with
      # how stagger iteration is wrapped when unroll loop exits
      state["StaggerU"] = 0

    if state["ProblemType"]["MXBlockA"]:
      state["DirectToVgprMXSA"] = state["DirectToVgprA"]
      state["ThreadTileMXSA"] = state["ThreadTileA"]
      state["SubGroupMXSA"] = state["SubGroupA"]
      state["MacroTileMXSA"] = state["MacroTileA"]
      state["WaveSeparateGlobalReadMXSA"] = state["WaveSeparateGlobalReadA"]
      state["NumLoadsCoalescedMXSA"] = state["NumLoadsCoalescedA"]
      Solution.checkAndAssignWaveSeparateGlobalRead(state, 'MXSA', printRejectionReason)
      state["DirectToLdsMXSA"] = state["DirectToLdsA"]
      state["LocalWriteUseSgprMXSA"] = state["DirectToLdsMXSA"]
      state["ProblemType"]["MirrorDimsMXSA"] = list(state["ProblemType"]["MirrorDimsA"])
      state["VectorWidthMXSA"] = state["VectorWidthA"]
      state["MIWaveTileMXSA"] = state["MIWaveTileA"]
      state["UnrollMajorLDSMXSA"] = state["UnrollMajorLDSA"]

    if state["ProblemType"]["MXBlockB"]:
      state["DirectToVgprMXSB"] = state["DirectToVgprB"]
      state["ThreadTileMXSB"] = state["ThreadTileB"]
      state["SubGroupMXSB"] = state["SubGroupB"]
      state["MacroTileMXSB"] = state["MacroTileB"]
      state["WaveSeparateGlobalReadMXSB"] = state["WaveSeparateGlobalReadB"]
      state["NumLoadsCoalescedMXSB"] = state["NumLoadsCoalescedB"]
      Solution.checkAndAssignWaveSeparateGlobalRead(state, 'MXSB', printRejectionReason)
      state["DirectToLdsMXSB"] = state["DirectToLdsB"]
      state["LocalWriteUseSgprMXSB"] = state["DirectToLdsMXSB"]
      state["ProblemType"]["MirrorDimsMXSB"]  = list(state["ProblemType"]["MirrorDimsB"])
      state["VectorWidthMXSB"] = state["VectorWidthB"]
      state["MIWaveTileMXSB"] = state["MIWaveTileB"]
      state["UnrollMajorLDSMXSB"] = state["UnrollMajorLDSB"]

    if state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]:
      if state["ProblemType"]["MXBlockA"]:
        state["LocalReadVectorWidthMXS"] = state["MIInputPerThreadMXSA"]
      elif state["ProblemType"]["MXBlockB"]:
        state["LocalReadVectorWidthMXS"] = state["MIInputPerThreadMXSB"]

    # Some restrictions for half:
    if state["KernelLanguage"] == "Assembly" \
      and state["ProblemType"]["DataType"].isHalf():

      if isaInfoMap[state["ISA"]].archCaps["HasEccHalf"]:
        if not state["ProblemType"]["HighPrecisionAccumulate"] and state["AssertFree0ElementMultiple"] % 2 != 0:
          # beta-on-edge has AF0EM requirement except for HPA kernels
          reject(state, printRejectionReason, "Archs with HasEccHalf require AF0EM%2==0 except for HPA kernels")
          return

    if state["ConvertAfterDS"]:
      if (state["ProblemType"]["DataType"].isHalf() == False) and (state["ProblemType"]["DataType"].isBFloat16() == False):
          reject(state, printRejectionReason, "ConvertAfterDS only support DataType half")
          return
      if (state["ProblemType"]["DataTypeA"].isAnyFloat8() == False) and (state["ProblemType"]["DataTypeB"].isAnyFloat8() == False) \
          and not (state["ProblemType"]["DataTypeA"].isSingle() and state["ProblemType"]["DataTypeB"].isSingle()):
          reject(state, printRejectionReason, "one of DataTypeA or DataTypeB need to be float8/float8_fnuz or both are fp32")
          return
      if state["ProblemType"]["DataType"].isBFloat16() \
          and (state["ProblemType"]["DataTypeA"].isSingle() and state["ProblemType"]["DataTypeB"].isSingle()):
          reject(state, printRejectionReason, "ConvertAfterDS doesn't support SS_BSS type")
          return

    # Complex datatype restrictions.
    if state["ProblemType"]["DataType"].isComplex():
      if state["MIArchVgpr"] and isPersistent(state):
        reject(state, printRejectionReason, "Complex datatype kernel does not support StreamK with MIArchVgpr yet.")
        return


    if state["TDMInst"]:
      if not isaInfoMap[isa].asmCaps["HasTDM"]:
        reject(state, printRejectionReason, "This arch does not support TDM")
        return
      # TDM data_size is a 2-bit field (max element 8B); f64-complex is 16B.
      if state["ProblemType"]["DataType"].isDoubleComplex():
        reject(state, printRejectionReason, "TDM does not support f64-complex (16B exceeds data_size field)")
        return

    if state["CompactLoopStore"]:
      if not isaInfoMap[isa].asmCaps["HasMovRelsD2B32"]:
        state["CompactLoopStore"] = False
        print("WARNING: This arch does not support CompactLoopStore (no v_movrelsd_2_b32) CompactLoopStore->false")
      # The CLS store reads acc VGPRs through M0-relative v_movrelsd_2_b32 and turns
      # the per-batch row advance into a delayed primer chain; both are defined only
      # by the MFMA acc->arch mapping, so there is nothing to compact on a VALU
      # kernel. Clearing it here keeps every downstream site testing CompactLoopStore
      # alone.
      if not state["EnableMatrixInstruction"]:
        state["CompactLoopStore"] = False

    # MX scale layout + transport derivation and validation. See
    # _deriveAndValidateMXScaleLayoutAndTransport for the full set of rules.
    if not _deriveAndValidateMXScaleLayoutAndTransport(
        state,
        isaInfoMap[isa].asmCaps,
        isaInfoMap[isa].archCaps,
        printRejectionReason):
      return

    # MX scale-format combination validation. Rejects candidates whose joint
    # (A type, A scale, B type, B scale) tuple is not legal on gfx1250's
    # WMMA_V3 MX path (see `Validators.MXScaleFormat.validateMXScaleFormatCombination`
    # / ROCm/llvm-project#2634). Gated on HasWMMA_V3 so non-gfx1250 arches
    # are unaffected.
    if not validateMXScaleFormatCombination(
        state,
        isaInfoMap[isa].asmCaps,
        printRejectionReason):
      return

    if state["TDMStoreInst"] and not isaInfoMap[isa].asmCaps["HasTDM"]:
      reject(state, printRejectionReason, "TDMStoreInst requires asmCaps HasTDM")
      return
    tdmStoreReject = tdmStoreRejectReason(state)
    if tdmStoreReject:
      reject(state, printRejectionReason, tdmStoreReject)
      return

    tdmInst: int = state["TDMInst"]
    state["enableTDMA"] = bool(tdmInst & 0x01)
    state["enableTDMB"] = bool(tdmInst & 0x02)
    state["enableTDMMetadata"] = bool(state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"] and tdmInst > 0)

    # Odd MIWaveTile MX scale dimensions (admitted for mxfp8 above): reject what
    # their scale schemes do not serve, with the predicate the kernel writer
    # raises on, so that a library build skips the solution.  Asked here because
    # it reads derived parameters (_ABTilePair*, PackedC1IndicesX,
    # CompactLoopStore, enableTDM*).
    if state.get("UseSubtileImpl"):
      # Lazy import: Components/Subtile at module scope deadlocks the package load.
      from ..Components.Subtile.SubtileScaleEmit import isOddScaleDim, oddScaleSchemeRefusal
      for _dim in (0, 1):
        _refusal = oddScaleSchemeRefusal(state, _dim) if isOddScaleDim(state, _dim) else None
        if _refusal:
          reject(state, printRejectionReason, "odd MIWaveTile=[%d, %d] MX scale: %s"
                 % (state["MIWaveTile"][0], state["MIWaveTile"][1], _refusal))
          return

    if tdmInst not in (0, 3):
      reject(state, printRejectionReason, "Currently TDMA and TDMB must be enabled simultaneously")
      return

    for tc in ("A", "B"):
      expectedUnrollMajorLDS = not state["ProblemType"]["TLU%s" % tc]
      actualUnrollMajorLDS = bool(state["UnrollMajorLDS%s" % tc])
      if state["enableTDM%s" % tc] and actualUnrollMajorLDS != expectedUnrollMajorLDS:
        reject(
            state,
            printRejectionReason,
            "TDM%s layout mismatch: TLU%s=%s requires UnrollMajorLDS%s=%s, "
            "got %s. Use TransposeLDS=-1 (recommended)."
            % (tc, tc, state["ProblemType"]["TLU%s" % tc], tc,
               expectedUnrollMajorLDS, actualUnrollMajorLDS))
        return

    for tc, numBytes in (("A", numBytesA), ("B", numBytesB)):
      if state["enableTDM%s"%tc] and numBytes in _LDS_TR_READ_BYTES \
         and not state["UnrollMajorLDS%s"%tc] and not state["enableLDSTr%s"%tc]:
        reject(state, printRejectionReason,
               "TileMajor%s with TDM requires LDSTrInst=True"%tc)
        return

    if state["enableTDMMetadata"] and state["ProblemType"]["MetadataLayout"]:
      # reject if NumWaves // 2 > metadata k-major dimension (DepthU * 0.25 // 2).
      # Reaching this branch (enableTDMMetadata + NumWaves > 1) implies TDMInst==3
      # (enableTDMA and enableTDMB both set; TDMInst is validated to be 0 or 3
      # above), i.e. isTdmWaveSeparated() is true. In wave-separated mode, only
      # even "component" waves transfer metadata (see the wCompId = WaveIdx // 2
      # partitioning in KernelWriterAssembly.initTDMDescriptor and
      # TensorDataMover.calculateStartAddr), so the metadata region only needs
      # to be sized for NumWaves // 2 components, not the full NumWaves.
      metadataKMajorDimension = (state["DepthU"] * 0.25) // 2
      numComp = state["NumWaves"] // 2
      if state["NumWaves"] > 1 and metadataKMajorDimension < numComp:
        reject(state, printRejectionReason,
               "Metadata Layout 1 can not support NumWaves // 2 > metadata k-major dimension (DepthU * 0.25 // 2)"
               "(DepthU=%d * 0.25 // 2)=%d < NumWaves//2=%d)" % (state["DepthU"], metadataKMajorDimension, numComp))
        return

    if state.get("PrefetchAcrossPersistent", 0) and (state["enableTDMA"] or state["enableTDMB"]):
      if not (state["enableTDMA"] and state["enableTDMB"]):
        reject(state, printRejectionReason, "TDM + PrefetchAcrossPersistent requires TDMInst == 3 (enableTDMA and enableTDMB)")
        return
      if not hasStaticAssignment(state):
        reject(state, printRejectionReason, "TDM + PrefetchAcrossPersistent requires WorkAssignment=StaticGrid")
        return
      if state["TDMInst"] == 3 and state["StaggerU"] != 0:
        reject(state, printRejectionReason, "TDM + PrefetchAcrossPersistent with StaggerU is not implemented")
        return
      if (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]) \
          and (state["ProblemType"]["TransposeA"], state["ProblemType"]["TransposeB"]) != (True, False):
        reject(state, printRejectionReason, "TDM + PrefetchAcrossPersistent with MX supports TN only")
        return
      if math.prod(state["MIWaveGroup"]) <= 1:
        reject(state, printRejectionReason, "TDM + PrefetchAcrossPersistent requires wave-separated mode (prod(MIWaveGroup) > 1)")
        return
      # Multi-wave TDMSplit recomputes split increments transiently instead of
      # persisting SGPRs, so MX-scaled SK+PAP tiles are allowed here; the
      # SGPR-overflow check still drops any tile that overflows.

    # TDMSplit is disabled: it has unresolved read-token/tensorcnt races under
    # the decoupled load-vs-compute wave layout. Reject any solution requesting it.
    #
    # SCOPED TO THE SCAFFOLD PATH.  The races are in the scaffold's own split walk, which is the
    # part GIR replaces: under UseLoopModel the region walk, its tokens and its fences are all
    # GIR's, so the disable does not apply there.  `TDMSplit` is per-operand now, so the
    # truthiness test on the old scalar becomes `any_split`.
    if TDMSplit.any_split(state) and not state.get("UseLoopModel", False):
      reject(state, printRejectionReason,
             "TDMSplit is currently disabled: it has unresolved read-token and tensorcnt races "
             "under the decoupled load-vs-compute wave layout. Use TDMSplit=0, or UseLoopModel")
      return

    # Wave-separated TDM splits waves by parity (even=A, odd=B) and requires
    # numComp = numWaves//2 to be a power of two; equivalently, numWaves
    # itself must be a power of two (>= 2).
    if state["enableTDMA"] and state["enableTDMB"]:
      numWaves: int = state["NumWaves"]
      if numWaves > 1 and (numWaves & (numWaves - 1)) != 0:
        reject(state, printRejectionReason, f"Wave-separated TDM requires NumWaves={numWaves} to be a power of two")
        return

    # TDM needs at least 2 LDS buffers, so auto (-1) resolves to 0 here.
    # An explicit or forced 1LDSBuffer=1 is rejected once its value is final.
    if (state["enableTDMA"] or state["enableTDMB"]) and state["1LDSBuffer"] == -1:
      state["1LDSBuffer"] = 0

    # TDMLoadWaveSync needs the StinkyTofu backend (ScheduleIterAlg=4); reject
    # otherwise. It only matters with TDM in flight and >1 wave; else turn it off.
    if state["TDMLoadWaveSync"]:
      if state["ScheduleIterAlg"] != 4:
        reject(state, printRejectionReason, "TDMLoadWaveSync requires ScheduleIterAlg=4 (StinkyTofu backend)")
        return
      if not ((state["enableTDMA"] or state["enableTDMB"]) and state["NumWaves"] > 1):
        state["TDMLoadWaveSync"] = False
    # TDMFuse pins which tensors share a TDM descriptor set; see ValidParameters.py.
    tdmFuse: int = state.get("TDMFuse", 0)
    if tdmFuse not in TDM_FUSE_GROUPING:
      fuseValues = sorted(TDM_FUSE_GROUPING)
      reject(state, printRejectionReason,
             "TDMFuse=%r names no descriptor grouping; supported values are %s and %d"
             % (tdmFuse, ", ".join(str(v) for v in fuseValues[:-1]), fuseValues[-1]))
      return
    if tdmFuse:
      if not tdmBothTensors(state):
        reject(state, printRejectionReason,
               "TDMFuse=%d is not implemented with TDMInst=%d: it chooses which TDM descriptor "
               "sets A, B and their MX scales share, so it needs the TDM on both tensors "
               "(TDMInst=3). Use TDMInst=3, or TDMFuse=0" % (tdmFuse, state["TDMInst"]))
        return
      if state["NumWaves"] <= 1:
        reject(state, printRejectionReason,
               "TDMFuse=%d needs more than one wave (NumWaves=%d): it splits the waves among the "
               "TDM descriptor sets of A, B and their MX scales, while a one-wave kernel keeps one "
               "descriptor per tensor. Use TDMFuse=0 on one wave" % (tdmFuse, state["NumWaves"]))
        return
      bothScales: bool = tdmLiveScales(state) == TDM_SCALE_TENSORS
      if state.get("UseSubtileImpl"):
        reject(state, printRejectionReason,
               "TDMFuse=%d is not implemented with UseSubtileImpl on more than one wave "
               "(NumWaves=%d): the subtile path keeps one TDM descriptor per tensor, so no "
               "descriptor set can be shared. Use UseSubtileImpl=0, or TDMFuse=0"
               % (tdmFuse, state["NumWaves"]))
        return
      if tdmFuse in (2, 3) and _oneSidedMX(state):
        # A block row seats both scales on one data tensor; the dead one leaves that tensor and
        # one scale. That set IS the paired row when the survivor is the tensor's own scale, so
        # the solution carries the row that names what it actually runs -- the block wave layout
        # would otherwise disagree with the parity the split region step emits. The other way
        # round the set seats a tensor with the peer's scale, which no row names.
        demoted = tdmOneSidedBlockFuse(state)
        if demoted is None:
          reject(state, printRejectionReason,
                 "TDMFuse=%d is not implemented with %s: the dead scale leaves %s seated with "
                 "the other tensor's scale, a set no descriptor grouping names. Use TDMFuse=0, "
                 "or %d, whose block tensor owns the live scale"
                 % (tdmFuse, _oneSidedMXHead(state), "A" if tdmFuse == 2 else "B",
                    3 if tdmFuse == 2 else 2))
          return
        state["TDMFuse"] = tdmFuse = demoted
      if tdmFuse in (2, 3) and bothScales and state["NumWaves"] not in (2, 4):
        reject(state, printRejectionReason,
               "TDMFuse=%d with MX scales on both tensors supports 2 or 4 waves; got "
               "NumWaves=%d: the %s grouping has a wave layout for its set {%s,MXSA,MXSB} only "
               "on those counts. Use TDMFuse=0 or 1 on other wave counts"
               % (tdmFuse, state["NumWaves"], TDM_FUSE_GROUPING[tdmFuse],
                  "A" if tdmFuse == 2 else "B"))
        return
      if tdmFuse in (2, 3) and bothScales:
        owner = "A" if tdmFuse == 2 else "B"
        other = "B" if tdmFuse == 2 else "A"
        decoupled, blkA, blkB = decouplePGRBlocks(state)
        if decoupled and blkA != blkB:
          # Only the scale laid into the other side's LDS blocks conflicts.
          conflicting = next(mx for mx in ("MXSA", "MXSB") if dcpLdsSide(mx) != owner)
          reject(state, printRejectionReason,
                 "TDMFuse=%d with MX scales on both tensors is not implemented at a divergent "
                 "decoupled pair (PGRA=%d, PGRB=%d -> %d and %d LDS blocks) on more than one "
                 "wave: %s is in %s's descriptor group but follows %s's LDS block count. Use an "
                 "equal pair, or TDMFuse=0 or 1"
                 % (tdmFuse, state["PrefetchGlobalReadA"], state["PrefetchGlobalReadB"],
                    blkA, blkB, conflicting, owner, other))
          return
      # Catch a row declined by a precondition no arm checks (TDMFuse=4's staggered regions).
      # A declined row falls back to TDMFuse=0 silently, so say so instead.
      if not tdmGroupingAccepted(state):
        reject(state, printRejectionReason,
               "TDMFuse=%d grouping %s was declined" % (tdmFuse, tdmGroupingName(state)))
        return
    if _oneSidedMX(state) and state["enableTDMA"] and state["enableTDMB"] and state["NumWaves"] > 1:
      decoupled, blkA, blkB = decouplePGRBlocks(state)
      if decoupled and blkA != blkB:
        # A set with one live member rides every wave, and the divergent-pair late fill
        # re-slots one set by wave parity.
        reject(state, printRejectionReason,
               "%s are not implemented at a divergent decoupled pair (PGRA=%d, PGRB=%d -> %d and "
               "%d LDS blocks) on more than one wave (NumWaves=%d): a set with one live member "
               "rides every wave, while the divergent-pair late fill re-slots a set by wave "
               "parity. Use an equal pair"
               % (_oneSidedMXHead(state), state["PrefetchGlobalReadA"],
                  state["PrefetchGlobalReadB"], blkA, blkB, state["NumWaves"]))
        return
    if not _validateMX2DFreeTile(state, printRejectionReason):
      return

    # Check PAP after TDMFuse-specific errors.
    if state.get("PrefetchAcrossPersistent", 0) and state["enableTDMA"] and state["enableTDMB"]:
      papGroupingReason = tdmPapRejectReason(state)
      if papGroupingReason:
        reject(state, printRejectionReason, papGroupingReason)
        return

    if state.get("AdaptiveGemmNTAB", 0) and isaInfoMap[isa].asmCaps.get("HasTHModifier", False) \
        and tdmABShareOneLoad(state):
      reject(state, printRejectionReason,
             "AdaptiveGemmNTAB is not implemented where A and B share one tensor_load_to_lds "
             "(TDMFuse=%d on %d waves): the instruction keeps only the cache hints A and B agree "
             "on, so the NTA and NTB loop bodies, which set TemporalHint on one tensor, issue the "
             "same loads as the default body. Use TDMFuse=1, or AdaptiveGemmNTAB=0"
             % (tdmFuse, state["NumWaves"]))
      return

    ignoredHints = tdmIgnoredHints(state, isaInfoMap[isa].asmCaps)
    if ignoredHints:
      reject(state, printRejectionReason,
             "TDM cache hints that no tensor_load_to_lds carries (%s): wave-separated TDM loads a "
             "descriptor set with one instruction, which keeps only the hints its data tensors "
             "(or, without one, both scales) agree on, and a scale riding a data tensor's "
             "instruction takes that tensor's hints (TDMFuse=%d). Use TDMFuse=1 for per-tensor A/B "
             "hints, with each scale's hints equal to those of the data tensor it rides"
             % (", ".join("%s=%d emits %d" % hint for hint in ignoredHints), tdmFuse))
      return

    absentHints = tdmAbsentHints(state) if isaInfoMap[isa].asmCaps.get("HasTHModifier", False) else []
    if absentHints:
      reject(state, printRejectionReason,
             "Cache-hint keys on a tensor this problem does not carry (%s): an MX scale without "
             "MXBlock, or the metadata of a dense problem, is never loaded. Set them to 0"
             % ", ".join("%s=%d" % hint for hint in absentHints))
      return

    # DepthU == -1?
    if state["DepthU"] == -1:
      depthuList = [1024,512,256,128,64,32,16]
    else:
      depthuList = [state["DepthU"]]
    index = [0]
    for _rotateKey in ("LDSSegmentARotate", "LDSSegmentBRotate"):
      if state[_rotateKey] == -1 and not (
          tuple(state["ISA"]) == (12, 5, 0) and state["LDSSegmentInterleave"] == 1):
        state[_rotateKey] = 0
    backupValues = []
    for key, value in state.items():
      if isinstance(value, int) and value < 0:
        backupValues.append([key, value])
    # Skip this check for subtile impl?
    # TODO: Add this check back

    # Save auto-derived VW for restoration across DepthU loop iterations.
    # TDM VW fallback in depthUIteration may reduce VW for a specific DepthU;
    # each DepthU attempt should start from the original auto-derived VW.
    _savedVWA = state["VectorWidthA"]
    _savedVWB = state["VectorWidthB"]

    # The per-side flags stay here, where the scaffold has always derived them. Only the
    # value they mask moved: `_HalfPLR` is the request off the loop model and 0 under it,
    # so a loop-model kernel reads both flags false and spells the split in its dials.
    halfPLR: int = state["_HalfPLR"]
    state["HalfPLRA"] = bool(halfPLR & 0x01)
    state["HalfPLRB"] = bool(halfPLR & 0x02)

    # Registers.calculate writes these to concrete counts. A DepthU retry must
    # start from the request, including a scalar that was not -1 (backupValues
    # only restores negatives).
    _loopModelDialKeys = (
        "PrefetchLocalRead", "ClusterLocalRead",
        "PrefetchLocalReadA", "PrefetchLocalReadB",
        "ClusterLocalReadA", "ClusterLocalReadB",
        "VgprGroupA", "VgprGroupB", "VgprAllocA", "VgprAllocB",
    )
    _savedLoopModelDials = {
        key: state[key] for key in _loopModelDialKeys if key in state
    }

    # Save the inputs before the first DepthU attempt.
    # Start each interleave attempt from a fresh copy of those inputs.
    layoutInputs = None
    while True:
      for backup in backupValues:
        state[backup[0]] = backup[1]
      state.update(_savedLoopModelDials)
      state["VectorWidthA"] = _savedVWA
      state["VectorWidthB"] = _savedVWB
      state["ValidDepthU"] = True
      state.pop(Solution.DCP_LDS_CAPACITY_REFUSED, None)
      state["DepthU"]      = depthuList[index[0]]
      if (layoutInputs is None and isaInfoMap[isa].archCaps["UsesWaveTileContiguousAMapping"]
          and state["LDSSegmentInterleave"] != 0):
        layoutInputs = copy.deepcopy(state)
      selected, output = state, ""
      if layoutInputs is None:
        Solution.depthUIteration(
          state, index, depthuList, problemType, isa, bufferLoad, packedC0, packedC1,
          printRejectionReason, isaInfoMap, rocmVersion)
      else:
        selected, output = Solution._selectLdsLayoutForDepthU(
          state, layoutInputs, isa, bufferLoad, packedC0, packedC1,
          printRejectionReason, isaInfoMap, rocmVersion)

      if selected["Valid"] or selected["ValidDepthU"] or index[0] + 1 >= len(depthuList):
        if selected is not state:
          state.clear()
          state.update(selected)
        if output:
          sys.stdout.write(output)
        break
      index[0] += 1
    if "ValidDepthU" in state:
      del state["ValidDepthU"]
    # Layout selection may commit a separately derived ProblemType copy.
    problemType = state["ProblemType"]

    if state["A2ASubRounds"] > 1 \
        and state["DepthU"] * state["ProblemType"]["DataTypeB"].numBytes() % 128 != 0:
      reject(state, printRejectionReason,
             "A2ASubRounds > 1 requires DepthU*bpeB %% 128 == 0; got DepthU=%d" % state["DepthU"])
      return

    # Some restrictions for float4 and 6bitFloat:
    # TODO: remove this if edge and tail are supported for fp4/fp6/bf6
    isFloat4 = state["ProblemType"]["DataTypeA"].isFloat4() or state["ProblemType"]["DataTypeB"].isFloat4()
    isFloat6 = state["ProblemType"]["DataTypeA"].is6bitFloat() or state["ProblemType"]["DataTypeB"].is6bitFloat()
    if isaInfoMap[isa].archCaps["AppliesFp4Fp6WmmaRestrictions"] and state["KernelLanguage"] == "Assembly" and (isFloat4 or isFloat6):
      # gfx1250 v0 silicon lacks the fp4 32x16 WMMA opcode. Gate on the *physical* opcode dims
      # MIBlock[0]/[1], not the effective MatrixInstM/N: under SourceSwap the effective extents
      # transpose (32x16 -> 16x32) while the physical opcode is unchanged. Real 32x16 fp4 configs
      # ship with SourceSwap both ways (true in mxf4_gfx1250.yaml, false in
      # streamk/gfx1250/sk_mxf4gemm_tdm_ext.yaml), so only the physical dims identify the opcode.
      if isFloat4 and not isaInfoMap[isa].asmCaps.get("HasWMMA_f4_32x16", True) \
          and len(state.get("MIBlock", [])) >= 2 \
          and state["MIBlock"][0] == 32 and state["MIBlock"][1] == 16:
        reject(state, printRejectionReason,
               "This gfx1250 stepping does not support the fp4 32x16 matrix-instruction shape; "
               "use a 16x16 MatrixInstruction or build for gfx1250")
        return
      if state["ProblemType"]["MacDataTypeA"].isFloat4() or state["ProblemType"]["MacDataTypeB"].isFloat4():
        if not state["enableLDSTrA"] and not state["UnrollMajorLDSA"]:
          reject(state, printRejectionReason, "Currently FP4 requires LDSTrInst == True for UnrolledMajorLDSA == False")
          return

        if not state["enableLDSTrB"] and not state["UnrollMajorLDSB"]:
          reject(state, printRejectionReason, "Currently FP4 requires LDSTrInst == True for UnrolledMajorLDSB == False")
          return

        # Currently we only support fp4 edge with AssertFree0(1)ElementMultiple = 2.
        # TODO: Enalbe edge with arbitrary number
        state["AssertFree0ElementMultiple"] = 2
        state["AssertFree1ElementMultiple"] = 2

        # Currently we only support fp4 tail-loop with AssertSummationElementMultiple = 8.
        # TODO: Enalbe tail-loop with arbitrary number
        state["AssertSummationElementMultiple"] = 8

      if state["ProblemType"]["MacDataTypeA"].is6bitFloat() or state["ProblemType"]["MacDataTypeB"].is6bitFloat():
        state["AssertFree0ElementMultiple"] = 1
        state["AssertFree1ElementMultiple"] = 1
        state["AssertSummationElementMultiple"] = 16
        if not state["ProblemType"]["TransposeA"]:
          state["AssertFree0ElementMultiple"] = 16
        if state["ProblemType"]["TransposeB"]:
          state["AssertFree1ElementMultiple"] = 16

    state["AssertSummationElementMultiple"] = max(state["ProblemType"]["MXBlockA"], state["AssertSummationElementMultiple"])
    state["AssertSummationElementMultiple"] = max(state["ProblemType"]["MXBlockB"], state["AssertSummationElementMultiple"])

    if state["ProblemType"]["FusedA2A"] == "A2AGemm":
      asem = state["AssertSummationElementMultiple"]
      if asem not in (1, state["DepthU"]):
        reject(state, printRejectionReason,
               "FusedA2A=A2AGemm requires AssertSummationElementMultiple 1 or DepthU (%u), got %u"
               % (state["DepthU"], asem))
        return
      state["AssertSummationElementMultiple"] = state["DepthU"]
      threadsPerRowB = state["DepthU"] // state["GlobalReadVectorWidthB"]
      if state["UseGeneralizedNLCOneB"] and state["NumThreads"] % threadsPerRowB != 0:
        reject(state, printRejectionReason,
               "FusedA2A=A2AGemm requires NumThreads (%u) to be a multiple of "
               "DepthU / GlobalReadVectorWidthB (%u) under UseGeneralizedNLCOneB"
               % (state["NumThreads"], threadsPerRowB))
        return

    # NoTailLoop parameter initialization.
    # If ASEM is multiple of DepthU TailLoop will not be used.
    # ASEM is final only from here on: depthUIteration raises it for DirectToVgpr
    # and sets it for sparse, and the fp4/fp6/MX overrides above set it again. The
    # runtime predicate admits any K that is a multiple of the final ASEM, so a
    # NoTailLoop derived from an earlier value drops the K remainder.
    # NoTailLoop says only that no tail loop is emitted; whether K can leave a
    # remainder is ASEM % DepthU != 0. ReuseAcrossPersistent never emits one: a
    # remainder is tail-folded into the main loop instead (_TailFolding, below).
    state["NoTailLoop"] = False
    if state["AssertSummationElementMultiple"] % state["DepthU"] == 0 or state.get("ReuseAcrossPersistent", 0):
      state["NoTailLoop"] = True

    if not _checkScalarLoadB(state, isaInfoMap, printRejectionReason):
      return

    # TailloopInNll optimization check
    if state["TailloopInNll"]:
      # Disable TailloopInNll
      # - (not MFMA) or WMMA
      # - PrefetchGlobalRead is 0
      # - NoTailLoop
      # - DepthU is not power of 2
      # - LocalSplitU > 1
      # - MX case
      if ((not state["EnableMatrixInstruction"]) or isaInfoMap[isa].asmCaps["HasWMMA"]) or \
         (state["PrefetchGlobalRead"] == 0) or \
         state["NoTailLoop"] or \
         (state["DepthU"] <=1 or (state["DepthU"] & (state["DepthU"] - 1) != 0)) or \
         state["LocalSplitU"] > 1 or \
         state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"] or \
         not bufferLoad:
        state["TailloopInNll"] = False

      # need restrictions for TailloopInNll
      if state["TailloopInNll"]:
        # need to disable SuppressNoLoadLoop
        state["SuppressNoLoadLoop"] = False

      # disable StaggerUcode
      # - TailloopInNll
      # - MX + StreamK (not enough sgpr)
      if state["TailloopInNll"] or \
         (isPersistent(state) and (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"])):
        _disableRuntimeStaggerU(state)

    if state["UseDirect32XEmulation"] == True:
      #   Turn off Direct32X for the following kernels:
      #   Cijk_Ailk_Bjlk_S_MX_B_Bias_HA_S_SAV_UserArgs_MT16x16x512_MI16x16x1
      if (state["MacroTile0"] == 16 and state["MacroTile1"] == 16 and state["DepthU"] == 512):
        state["UseDirect32XEmulation"] = False

    # workaround for TF32 Emu Inf support:
    # disable CMS only when the Inf-guard is actually active (its pack-path
    # instruction scheduling is not yet handled under CMS). The guard is active
    # when F32X emulation is on AND the arch advertises F32XEmulationInfSupport
    # (gfx1250+); on gfx950 (cap off) CMS is left untouched.
    # TODO: re-enable CMS with Inf support
    if state["UseF32XEmulation"] and isaInfoMap[state["ISA"]].archCaps.get("F32XEmulationInfSupport", False):
      state["UseCustomMainLoopSchedule"] = 0

    # backup UsePLRPack from yaml before calling hasCustomSchedule
    backup_UsePLRPack = state["UsePLRPack"]
    # UseSubtileImpl has its own main loop scheduler; CMS is never used.
    # Resolve the -1 auto value to 0 up front so the hasCustomSchedule probe
    # below does not flip it to 1 (which it does for PLR=0), which would then
    # be rejected by the subtile/CMS incompatibility check.
    if state["UseSubtileImpl"] and state["UseCustomMainLoopSchedule"] == -1:
      state["UseCustomMainLoopSchedule"] = 0
    # Check if CMS is available for this solution
    if state["UseCustomMainLoopSchedule"] in [-1, 1]:
      # initialize CMS related config parameters (for CMS only)
      state["SwapGlobalReadOrder"] = 0
      state["UsePLRPack"] = 0

      hasCMS,_ = hasCustomSchedule(state)
      if state["UseCustomMainLoopSchedule"] == 1 and not hasCMS:
        reject(state, printRejectionReason, "UseCustomMainLoopSchedule=1 but CMS is not supported")
      state["UseCustomMainLoopSchedule"] = 1 if hasCMS else 0
      # reject CMS + TailloopInNll
      if state["TailloopInNll"] and state["UseCustomMainLoopSchedule"] == 1:
        reject(state, printRejectionReason, "UseCustomMainLoopSchedule=1 is incompatible with TailloopInNll=True")
        return
    # UseSubtileImpl has its own main loop scheduler; CMS is not compatible.
    if state["UseSubtileImpl"] and state["UseCustomMainLoopSchedule"] == 1:
        reject(state, printRejectionReason, "UseCustomMainLoopSchedule=1 is incompatible with UseSubtileImpl")
    if state.get("PrefetchAcrossPersistent", 0) and state["UseCustomMainLoopSchedule"] == 1:
      reject(state, printRejectionReason, "PrefetchAcrossPersistent NLL path not supported with custom main-loop scheduling")
    # RAP unrolls the loop body by hand, one section per resident k-tile, which
    # the custom scheduler would rebuild. Checked here rather than with RAP's
    # other conditions because those run from depthUIteration, before the -1
    # auto value above is resolved.
    if state.get("ReuseAcrossPersistent", 0) and state["UseCustomMainLoopSchedule"] == 1:
      reject(state, printRejectionReason, "ReuseAcrossPersistent not supported with custom main-loop scheduling")

    # additional setting for non CMS
    if state["UseCustomMainLoopSchedule"] == 0:
      # Non-CMS, non-MFMA F32X (e.g. gfx1250 WMMA): disable SubIter because
      # the default scheduler's sub-tiling conflicts with F32X pack code's
      # destructive in-place VGPR conversion.
      # MFMA-based XF32 (gfx950) and CMS kernels are exempt.
      if state["UseF32XEmulation"] and not state["UseMFMAF32XEmulation"] and state["ForceUnrollSubIter"]:
        _applySubIterSetting(False)
      if state["UseMFMAF32XEmulation"]:
        state["MfmaInitCVgprs"] = True
      # usePLRPack check
      # adjust setting only for non CMS (keep original setting for CMS)
      if backup_UsePLRPack:
        state["UsePLRPack"] = 1
        # MatrixInstruction only
        if not state["EnableMatrixInstruction"]:
          state["UsePLRPack"] = 0
        # F32X emulation only
        if not state["UseF32XEmulation"]:
          state["UsePLRPack"] = 0
        # SIA3 only
        if state["_ScheduleIterAlg"] != 3:
          state["UsePLRPack"] = 0
        # enable UsePLRPack for SubIter only
        if not state["ForceUnrollSubIter"]:
          state["UsePLRPack"] = 0
        # DirectToLds (both A and B) only
        if state["DirectToLds"] != 1:
          state["UsePLRPack"] = 0
        # PGR and PLR should be non 0
        if state["PrefetchGlobalRead"] == 0 or state["PrefetchLocalRead"] == 0:
          state["UsePLRPack"] = 0

    # disable SwapGlobalReadOrder if grmode(normal/DTL/DTV) is different between A and B
    # GRA and GRB need to be equivalent to swap the order
    # keep original setting in CMS case
    def getGrMode(tc):
      grmode = 0
      if state["DirectToLds%s"%tc]:
        grmode = 1
      elif state["DirectToVgpr%s"%tc]:
        grmode = 2
      return grmode
    if state["UseCustomMainLoopSchedule"] == 0:
      if getGrMode("A") != getGrMode("B"):
        state["SwapGlobalReadOrder"] = 0
      # SwapGlobalReadOrder does not work with UnrollLoopSwapGlobalReadOrder
      if state["UnrollLoopSwapGlobalReadOrder"]:
        state["SwapGlobalReadOrder"] = 0

    # 0: Normal mode. Hardware applies all of the normal data dependency checks
    # 1: Full expert mode (not suppoeted yet). Disable hardware checks against: VA_VDST, VA_SDST, VA_SSRC, VA_VCC, VM_VSRC and SA_SDST.
    # 2: Disable only VA_VDST and VM_VSRC checks.
    def evaluateExpertSchedulingMode() -> Literal[0, 1, 2]:
      # Check if the current parameters is supported by the ExpertSchedulingMode
      if not isaInfoMap[isa].archCaps["HasSchedMode"]: return 0
      if state["ProblemType"]["Sparse"]: return 0
      if state["ProblemType"]["DataType"].isSingle(): return 0
      if state["ProblemType"]["FusedA2A"] == "A2AGemm": return 0

      # parameters not tested yet:
      supportedParameters = {
        "EnableMatrixInstruction": state["EnableMatrixInstruction"],
        "_ScheduleIterAlg": state["_ScheduleIterAlg"] == 3,
        "WavefrontSize": state["WavefrontSize"] == 32,
        "UnrollLoopSwapGlobalReadOrder": not state["UnrollLoopSwapGlobalReadOrder"],
        "SuppressNoLoadLoop": not state["SuppressNoLoadLoop"],
        "ScheduleGlobalRead": state["ScheduleGlobalRead"] == 1,
        "ScheduleLocalWrite": state["ScheduleLocalWrite"] == 1,
        "GlobalReadPerMfma": state["GlobalReadPerMfma"] == 1,
        "InterleaveAlpha": state["InterleaveAlpha"] != 1,
        "DirectToLds": not state["DirectToLds"],
        "UseSgprForGRO": state["UseSgprForGRO"] == -1,
        "UseInstOffsetForGRO": not state["UseInstOffsetForGRO"],
        "Use64bShadowLimit": state["Use64bShadowLimit"] == 1,
        "StorePriorityOpt": not state["StorePriorityOpt"],
        "StoreSyncOpt": not state["StoreSyncOpt"],
        "GroupLoadStore": not state["GroupLoadStore"],
        "TileProcessingStrategy": not isPersistent(state),
        "StreamKAtomic": not state["StreamKAtomic"],
        "StreamKWorkStealing": not state["WorkQueueStealing"],
        "StreamKXCCMapping": not state["PersistentXCCMapping"],
        "StreamKFixupTreeReduction": not state["StreamKFixupTreeReduction"],
        "DebugStreamK": not state["DebugStreamK"],
        "WorkGroupReduction": not state["WorkGroupReduction"],
        "ConvertAfterDS": not state["ConvertAfterDS"],
        "ForceDisableShadowInit": not state["ForceDisableShadowInit"],
      }

      for key, supported in supportedParameters.items():
        if supported:
          continue

        print2(f"ExpertSchedulingMode not supported with {key}={state[key]}")
        return 0

      # Currently, only the mode that disables VA_VDST and VM_VSRC checks is supported.
      return 2

    # StinkyTofu expert scheduling mode2 (EnableStinkyTofuESM2) — independent of the rocisa ExpertSchedulingMode rules.
    def evaluateStinkyTofuESM2() -> bool:
      # Currently on for every data type.
      return bool(isaInfoMap[isa].archCaps["HasSchedMode"])

    # Let WMMAs issue back to back (SCHED_MODE DISABLE_XDL_ARB_STALL).
    def evaluateDisableXdlArbStall() -> bool:
      return True

    # Track VALU source operands on VA_VDST (src-operand WAR hazard).
    def evaluateEnableESM2TrackValuVsrc() -> bool:
      return True

    state["ExpertSchedulingMode"] = evaluateExpertSchedulingMode()
    state["EnableStinkyTofuESM2"] = evaluateStinkyTofuESM2()
    state["EnableESM2TrackValuVsrc"] = evaluateEnableESM2TrackValuVsrc()
    state["DisableXdlArbStall"] = evaluateDisableXdlArbStall()

    state["ESMRuntimeGate"] = bool(isaInfoMap[isa].archCaps["NeedsEsmRuntimeGate"])

    # A 2D scaling tile divides the free dimension of the scale tensor, so a
    # partial last tile would need a scale covering fewer than MXBlockFree
    # rows/columns; require the free dimension to be tile-aligned instead.
    # Free0 is M (A's free index), Free1 is N, as in the 6-bit branch above.
    # Both extents default to 1, making this a no-op for 1xMXBlock scaling.
    state["AssertFree0ElementMultiple"] = max(state["ProblemType"]["MXBlockFreeA"], state["AssertFree0ElementMultiple"])
    state["AssertFree1ElementMultiple"] = max(state["ProblemType"]["MXBlockFreeB"], state["AssertFree1ElementMultiple"])

    # Tail folding: the main loop runs a partial last k-tile, which TDM clamps at
    # K. Only RAP folds, so only RAP solutions carry _TailFolding (readers default
    # it to False). Set after the fp4/fp6/MX ASEM overrides above, which can leave
    # a remainder depthUIteration never saw.
    if state["Valid"] and state["ReuseAcrossPersistent"]:
      state["_TailFolding"] = state["AssertSummationElementMultiple"] % state["DepthU"] != 0
      # The clamp is one K-dim subtract per descriptor set, so every member must
      # keep K in the same field.
      if state["_TailFolding"] and not tdmKDimTrackable(state):
        reject(state, printRejectionReason, "ReuseAcrossPersistent with AssertSummationElementMultiple % DepthU != 0 requires TDM descriptor sets that keep K in one field (TDMFuse = 0, K-contiguous A and B that step K alike or by bytes, no sparse, no TDM iterate mode)")
        return

    # We have the real "1LDSBuffer" value now, so we have to test the rejection condition here
    # TODO-
    #  On gfx1250, i8, f8, it seem working for 1LDSBuffer=0 "BUT EPS=0", haven't checked for other archs/types, so we still reject by 1LDSBuffer only
    # if (state["enableLDSTrA"] or state["enableLDSTrB"]) and (not state["1LDSBuffer"] and state["ExpandPointerSwap"]):
    if (state["enableLDSTrA"] or state["enableLDSTrB"]) and (not state["1LDSBuffer"] and state["ExpandPointerSwap"]):
      reject(state, printRejectionReason, "Current LDSTrInst implementation does not support 1LDSBuffer=0")
      return

    # TDM requires 1LDSBuffer=0. With a single LDS buffer, the next tile's tensor
    # loads would write the only buffer while other waves are still reading it.
    if (state["enableTDMA"] or state["enableTDMB"]) and state["1LDSBuffer"]:
      reject(state, printRejectionReason, "1LDSBuffer must be 0 for TDM")
      return

    # Tail folding (fixed at codegen): every kernel whose structure allows it folds a K tail into the
    # unroll loop -- ceil(K/DepthU) unroll iterations, TDM zero-fills the partial last k-tile -- and
    # emits no tail loop (NoTailLoop), the way RAP folds (RAP sets its own _TailFolding above). Any
    # other kernel keeps the tail loop -- this never rejects a kernel. Sparse metadata keeps the tail loop.
    # A K-contiguous data tensor's K dim step is derived from its TDM address increment
    # (KernelWriterAssembly.tailFoldTensorShift): K at unit stride, unmirrored and unswizzled, K dim units of
    # a power-of-2 size (bytes for F8/F6/F4, elements otherwise), increments in SGPRs (BufferLoad). A data
    # tensor with K in dim1 (NN / NT / TT) counts rows and MX scales count MatrixInstK groups; both step
    # (GSUC ? 1 : GSU) k-tiles (tailFoldScaleKDim). Members of one descriptor set that step differently
    # update on their own waves (tailFoldSplitPair, tailFoldMixedSet).
    # Persistent DataParallel / StreamK fold too: the host already counts ceil(K/DU) iterations per tile
    # (getItersPerTile), each tile re-initializes its descriptors, and a StreamK work unit's K dim starts at
    # K - StreamKLocalStart * DU (KernelWriterAssembly.tailFoldSkStart).
    if not state["ReuseAcrossPersistent"]:
      state.pop("_TailFolding", None)
      if tailFoldable(state) and loopModelCarriesFoldedKRegionWalk(state):
        state["_TailFolding"] = True
        state["NoTailLoop"] = True

    # Capability, fully derived like SupportOccupancyProbe (overrides the solution YAML).
    state["InternalSupportParams"]["SupportPureGemmArgBit"] = _supportPureGemmArgBit(state)

  @staticmethod
  def rapMaxResidentKTiles(state, problemType, isa, isaInfoMap, packedC0, packedC1):
    """Most k-tiles ReuseAcrossPersistent can hold without splitting the store.

    RAP buys fewer LDS transfers by withholding registers the store would otherwise
    use as scratch. The store writes E elements per thread at V registers each, so
    it keeps to a single batch while the registers it can still reach cover E*V;
    what is left over is slack RAP may spend, R registers per resident k-tile.

    The real quantities live in KernelWriterAssembly's register pool, far past
    derivation, so every term is rebuilt from state here. Measured against the two
    audited gfx1250 configs, whose true bounds (largest k that clears
    rapCheckStoreNeutrality) are 8 for MacroTile 64x256 and 3 for 64x512:

        ValuC 128, E  64, V 4, R 68 -> (1024 - 128 - 256 - 40) / 68 -> 8
        ValuC 256, E 128, V 4, R 68 -> (1024 - 256 - 512 - 40) / 68 -> 3

    Returns None when the store cannot be priced, which leaves the caller at the
    PrefetchGlobalRead + 1 the emit-once sections supply for free -- what shipped
    before this model existed, and still guarded at codegen.
    """
    # Each of these adds a term to AsmStoreState.numVgprsPerElement. Under-counting
    # V over-counts k, and an over-counted k only surfaces at codegen as a kernel
    # the store guard throws away, so decline to raise rather than guess.
    if (problemType.get("UseE", False)
        or problemType.get("Gradient", False)
        or problemType.get("UseScaleAlphaVec", 0)
        or problemType.get("UseScaleAB", "") == "Vector"
        or problemType.get("UseGateResidual", False)
        or problemType.get("UseBias", 0)
        or state.get("GroupLoadStore", False)):
      return None

    bpr = 4  # KernelWriter.bpr; not imported here because KernelWriter imports us
    bpeCinternal = bpr * problemType["ComputeDataType"].numRegisters()
    bpeCexternal = bpr * problemType["DestDataType"].numRegisters()
    if state["GlobalSplitU"] > 0 and state.get("_GlobalAccumulation") \
       and state["_GlobalAccumulation"] != 'PartialsBuffer':
      bpeCexternal = bpeCinternal

    valuC = int(state["ThreadTile0"] * state["ThreadTile1"] * bpeCinternal // bpr)
    gwvw = state["StoreVectorWidth"]
    if gwvw <= 0 or valuC <= 0 or valuC % gwvw:
      return None
    elementsPerThread = valuC // gwvw

    # optSingleColVgpr shares one address vgpr across the batch, so the store needs
    # no per-element address register. Mirrors AsmStoreState's beta, non-edge,
    # non-atomic branch.
    #
    # Non-edge even though an edge store is reachable: the edge path loses
    # optSingleColVgpr and so costs one more register per element, and pricing it
    # here would lower the resident k-tile count for every problem to pay for the
    # ones that take it. That count is what K's ceiling is made of, so the edge
    # path is left to cost a store batch instead. See rapCheckStoreNeutrality.
    optSingleColVgpr = (state["BufferStore"] and not packedC0 and not packedC1
                        and not problemType["UseInitialStridesCD"])
    vgprsPerAddr = 0 if optSingleColVgpr else (1 if state["BufferStore"] else 2)
    # serializedStore is unconditionally set on this allocation path, so ValuC is
    # checked out of the pool per element rather than pre-staged.
    vgprsPerElement = int(bpeCinternal // bpr) * gwvw + vgprsPerAddr \
                      + int(math.ceil((bpeCexternal / bpr) * gwvw))
    if state.get("_GlobalAccumulation") == "MultipleBufferSingleKernel":
      vgprsPerElement += vgprsPerAddr  # addrGSUSyncVgprs

    # One buffer set per resident k-tile: a Valu block of the resident operand
    # plus its MX scale block, LoopIters blocks of each, one per iteration
    # whatever the prefetch slots. Mirrors vgprAllocationImplClassic, including
    # its ceil: at MXBlock 128 a WaveTile's single e8 still takes a whole VGPR,
    # which flooring the product would price at none. The MX TileSpan halving is
    # deliberately not modelled: leaving it out overstates R, which understates
    # k, and only the understating direction is safe here.
    from ..LoopModel.theta import rap_resident_side
    tc = rap_resident_side(state["ReuseAcrossPersistent"])
    numVgprBuffer = state["LoopIters"]
    mac = problemType.get("MacDataType%s" % tc) or problemType["DataType"]
    bpe = bpr * mac.numRegisters()
    mxsPerBlock = 0
    if problemType["MXBlock%s" % tc]:
      mxsWaveTiles = state["MIWaveTileMXS%s" % tc]
      if problemType.get("MXBlockFree%s" % tc, 1) > 1 and not state.get("UseLoopModel", False):
        # A 2D tile gives VectorWidth WaveTiles one shared SSSS VGPR on the
        # classic allocator; UseLoopModel allocates one slot position per
        # MIWaveTileMXS without dividing by VectorWidthMXS.
        mxsWaveTiles = max(1, mxsWaveTiles // max(1, int(state["VectorWidthMXS%s" % tc])))
      mxsPerBlock = mxsWaveTiles * int(math.ceil(state["MIInputPerThreadMXS%s" % tc] / bpr))
    residentPerKTile = numVgprBuffer * (
        int(state["MIWaveTile%s" % tc] * state["MIInputPerThread%s" % tc] * bpe // bpr) + mxsPerBlock)
    if residentPerKTile <= 0:
      return None

    # Everything live at the store that is neither ValuC nor resident, plus the
    # two-register pad inside the withheld block, plus the fragmentation lost when
    # that block is lent back to the store. Measured 24+2+14 and 28+2+10 on the two
    # audited configs -- exactly 40 both times. Anything in 29..52 reproduces both
    # bounds, so there is roughly a fifth of a k-tile of margin either side.
    #
    # A resident B lends the ValuA block below it rather than the block above, and
    # its scales split the lendable scale registers in two. Against the true bounds
    # of nine B-resident configs (MacroTile 256x64, 512x64, 128x128 by F8, MX F8 and
    # MX F8 x F4), 40 is one k-tile high on 512x64 MX F8 x F4 and anything in 42..53
    # reproduces all nine; 48 sits in the middle.
    storeOverhead = 40 if tc == "A" else 48
    # With TDMStoreInst on the NonEdge store goes through the TDM block, which holds one more VGPR:
    # the staged tile's base.
    if state.get("TDMStoreInst", False):
      storeOverhead += 1
    slack = (isaInfoMap[isa].regCaps["MaxVgpr"] - valuC
             - elementsPerThread * vgprsPerElement - storeOverhead)
    if slack < residentPerKTile:
      return None
    return slack // residentPerKTile

  ########################################
  @staticmethod
  def _rotateAutoCandidates(inputs):
    rotateA, rotateB = inputs["LDSSegmentARotate"], inputs["LDSSegmentBRotate"]
    if rotateA != -1 and rotateB != -1:
      return None
    order = [(1, 1), (1, 0), (0, 1), (0, 0)]
    if list(inputs["MIWaveGroup"]) == [1, 2] and inputs.get("LocalSplitU", 1) == 2:
      order = [(1, 0), (1, 1), (0, 1), (0, 0)]
    return [(a, b) for a, b in order if rotateA in (-1, a) and rotateB in (-1, b)]

  @staticmethod
  def _capRotateVectorWidth(candidate, rotateA, rotateB):
    for tc, idx, rotate in (("A", 0, rotateA), ("B", 1, rotateB)):
      if rotate != 1 or not candidate.get("_inputVW%s_was_auto" % tc):
        continue
      wt = candidate["MIWaveTile"][idx]
      vw = candidate["VectorWidth" + tc]
      while vw > 1 and (wt % vw or wt // vw < 2):
        vw //= 2
      candidate["VectorWidth" + tc] = vw
      if candidate["ProblemType"].get("MXBlock" + tc) and not candidate.get("DirectToVgpr" + tc):
        candidate["VectorWidthMXS" + tc] = vw

  @staticmethod
  def _selectLdsLayoutForDepthU(
      baseline, inputs, isa, bufferLoad, packedC0, packedC1,
      printRejectionReason, isaInfoMap, rocmVersion
    ):
    """Derive gfx1250 interleave; only auto also derives an ordinary fallback."""
    requested = inputs["LDSSegmentInterleave"]
    depthU = baseline["DepthU"]

    def derive(candidate):
      retryInputs = {key: candidate[key] for key in (
        "StaggerUStride", "LocalReadVectorWidth", "LocalReadVectorWidthA",
        "LocalReadVectorWidthB", "GlobalReadVectorWidthA", "GlobalReadVectorWidthB")}
      candidate["Valid"] = candidate["ValidDepthU"] = True
      index = [0]
      info = {}
      output = io.StringIO()
      with contextlib.redirect_stdout(output):
        Solution.depthUIteration(
          candidate, index, [depthU], candidate["ProblemType"], isa, bufferLoad,
          packedC0, packedC1, printRejectionReason, isaInfoMap, rocmVersion,
          layoutInfo=info)
      if index[0] > 0:
        # The inner search requested another DU; let the outer loop retry.
        candidate["ValidDepthU"] = False
        # Restore the inputs that the inner loop would reuse for its next DU.
        candidate.update(retryInputs)
      return info, output.getvalue()

    rotateCandidates = Solution._rotateAutoCandidates(inputs) if requested == 1 else None
    if rotateCandidates:
      for rotateA, rotateB in rotateCandidates:
        candidate = copy.deepcopy(inputs)
        candidate["DepthU"] = depthU
        candidate["LDSSegmentARotate"] = rotateA
        candidate["LDSSegmentBRotate"] = rotateB
        Solution._capRotateVectorWidth(candidate, rotateA, rotateB)
        _, candidateOutput = derive(candidate)
        if candidate["Valid"]:
          break
      if candidate["Valid"]:
        print2("LDSSegmentRotate=-1: selected LDSSegmentARotate=%d LDSSegmentBRotate=%d"
               % (rotateA, rotateB))
      return candidate, candidateOutput

    trial = copy.deepcopy(inputs)
    trial["DepthU"] = depthU
    trialInfo, trialOutput = derive(trial)
    # Both explicit modes require the requested mapping, even for persistent kernels.
    if requested != -1:
      return trial, trialOutput

    baseline["LDSSegmentInterleave"] = 0
    baseline["_WaveTileContiguousA"] = False
    baseline["_WaveTileContiguousB"] = False
    baseline["LDSSegmentBRotate"] = 0
    baseline["LDSSegmentARotate"] = 0
    baseInfo, baseOutput = derive(baseline)

    # Auto considers only the original A-priority mapping, including WTCA.
    if (trial["Valid"] and trial["LDSSegmentInterleave"] == 1
        and all(key in baseInfo and key in trialInfo and trialInfo[key] <= baseInfo[key]
                for key in ("ldsBytesAB", "ldsBytes"))):
      return trial, trialOutput

    # Explicit B rotation cannot be satisfied by an interleave-off fallback.
    if inputs["LDSSegmentBRotate"] or inputs.get("LDSSegmentARotate"):
      reason = "LDSSegmentBRotate requires active interleave; auto fallback is unavailable"
      reject(trial, False, reason)
      return trial, trialOutput + "\nreject: " + reason + "\n"

    print2("LDSSegmentInterleave=-1: selecting the complete ordinary layout")
    return baseline, baseOutput

  ########################################
  @staticmethod
  def assignLoopModelOrder(state, resolved) -> None:
    """Write the order `Order.calculate` returned. `Order` itself does not assign kernel keys."""
    if not resolved:
      return
    extra, outer, inner, word = resolved
    for role, name in Order.FACTOR_PARAM.items():
      state[name] = extra[role]
    state["WmmaOuterOrder"] = outer
    state["WmmaInnerOrder"] = inner
    state["LoopOrder"] = word

  @staticmethod
  def assignLoopModelRegisters(state, resolved) -> None:
    """Write the dials `Registers.calculate` returned."""
    if not resolved:
      return
    for side, (plr, clr, vg, va, explicit_va) in resolved["operands"].items():
      state["PrefetchLocalRead" + side] = plr
      state["ClusterLocalRead" + side] = clr
      state["VgprGroup" + side] = vg
      state["VgprAlloc" + side] = va
      state["VgprAllocExplicit" + side] = explicit_va
    state["PrefetchLocalRead"] = resolved["PrefetchLocalRead"]
    state["ClusterLocalRead"] = resolved["ClusterLocalRead"]

  @staticmethod
  def halfPlrSpelled(vg, plr, va) -> bool:
    """Do these three dials say "half a prefetch unit per buffer, plus the extra half"?

    ONLY what the forward rule could have written: it doubles the global count, so an odd one is
    some other ring and halving it back would not round-trip.
    """
    return vg == 2 and plr is not None and plr >= 0 and plr % 2 == 0 and va == plr + 1

  ########################################
  @staticmethod
  def halfPlrLoopModelDials(state, printRejectionReason) -> bool:
    """Write the halved operand's dials, in the order the three of them depend on each other.

    VgprGroup is the half, so it must be 2 -- derived here or stated as 2, anything else is a
    contradiction.  PrefetchLocalRead derives from the global one and is then OVERWRITTEN at
    VG times that, because PLR counts buffers and a half-size buffer needs twice as many to
    hold the same read-ahead.  VgprAlloc is the overwritten count plus one, the extra "half".
    A stated VgprAlloc is used when it agrees and rejected when it does not.

    HALFPLR IS FINAL WHEN THIS RETURNS.  `WmmaInnerOrder` derives from it, and the nest decides
    the LDS layout, so the bit cannot still be moving when anything reads it: the reverse mark
    happens HERE, off the dials as stated plus the one value a bare `VgprGroup=2` will derive
    to, rather than after `Registers.calculate`.
    """
    if not state.get("UseLoopModel", False):
      return False
    halfPlr = int(state["HalfPLR"])
    globalPlr = max(0, int(state["PrefetchLocalRead"]))
    plr = 2 * globalPlr
    # The bits whose VgprAlloc this writes. Only those rings are SPELLED by HalfPLR; a bit the
    # reverse mark sets, or one stated beside its VgprAlloc, carries a count that was stated.
    state["_HalfPLRSpelled"] = 0
    for bit, side in ((0x01, "A"), (0x02, "B")):
      vgName, plrName, vaName = "VgprGroup" + side, "PrefetchLocalRead" + side, "VgprAlloc" + side
      # PrefetchLocalRead{A,B}=0 is a real value, so test against -1 rather than falsiness.
      def _stated(name):
        value = state.get(name)
        return None if value is None or int(value) == -1 else int(value)
      if halfPlr & bit:
        if _stated(vgName) not in (None, 2):
          return reject(state, printRejectionReason,
                        "HalfPLR=%u halves %s, which is VgprGroup%s=2; got %d"
                        % (halfPlr, side, side, _stated(vgName)))
        if _stated(vaName) not in (None, plr + 1):
          return reject(state, printRejectionReason,
                        "HalfPLR=%u gives %s VgprAlloc%s=%d (PrefetchLocalRead%s=%d plus the "
                        "half); got %d"
                        % (halfPlr, side, side, plr + 1, side, plr, _stated(vaName)))
        if _stated(vaName) is None:
          state["_HalfPLRSpelled"] |= bit
        state[vgName], state[plrName], state[vaName] = 2, plr, plr + 1
      else:
        # An auto PrefetchLocalRead<side> takes the global count, so the half is readable now:
        # VgprGroup is only ever 2 because it was STATED (it derives to 1).
        elected = _stated(plrName)
        elected = globalPlr if elected is None else elected
        if Solution.halfPlrSpelled(_stated(vgName), elected, _stated(vaName)):
          state["HalfPLR"] |= bit
    return False

  ########################################
  @staticmethod
  def halfPlrRestoreGlobalPlr(state, stated_plr=None) -> None:
    """Put the global PrefetchLocalRead back after `Registers.calculate` raised it.

    It raises the global count to the largest per-operand one, which for a halved operand is the
    DOUBLED one, so the kernel would state a read-ahead nobody asked for. A halved operand
    contributes half its buffer count. A non-halved operand contributes its count when that
    count was stated for the operand, so the scalar is not lowered below it. A count derived
    from the scalar is that scalar; using it as a floor would keep the doubled read-ahead.
    READ-ONLY on HalfPLR: the bit is already final (`halfPlrLoopModelDials`), because
    `WmmaInnerOrder` derived from it long before this point.
    """
    if not state.get("UseLoopModel", False):
      return
    halfPlr = int(state["HalfPLR"])
    stated_plr = stated_plr or {}
    contributed = []
    for bit, side in ((0x01, "A"), (0x02, "B")):
      plr = int(state.get("PrefetchLocalRead" + side, -1) or -1)
      if plr < 0:
        continue
      if halfPlr & bit:
        if plr % 2 == 0:
          contributed.append(plr // 2)
      elif stated_plr.get(side):
        contributed.append(plr)
    if contributed:
      state["PrefetchLocalRead"] = max(contributed)

  ########################################
  @staticmethod
  def depthUIteration(
      state,
      index,
      depthuList,
      problemType,
      isa,
      bufferLoad,
      packedC0,
      packedC1,
      printRejectionReason: bool,
      isaInfoMap: Dict[IsaVersion, IsaInfo],
      rocmVersion: SemanticVersion,
      layoutInfo=None,
    ):
    ########################################
    # Auto search for DepthU starts here
    # Activates when DepthU == -1
    ########################################
    wmmaV3 = isaInfoMap[isa].asmCaps["HasWMMA_V3"]
    resetStaggerUStride = state["StaggerUStride"]
    resetLocalReadVectorWidth = state["LocalReadVectorWidth"]
    resetLocalReadVectorWidthA = state["LocalReadVectorWidthA"]
    resetLocalReadVectorWidthB = state["LocalReadVectorWidthB"]
    resetGlobalReadVectorWidthA = state["GlobalReadVectorWidthA"]
    resetGlobalReadVectorWidthB = state["GlobalReadVectorWidthB"]
    resetSuppressNoLoadLoop = state["SuppressNoLoadLoop"]
    tuning = (state.get("SolutionIndex", -1) == -1)

    while True:
      userDepthU = depthuList[index[0]]
      state["StaggerUStride"] = resetStaggerUStride
      state["LocalReadVectorWidth"] = resetLocalReadVectorWidth
      state["LocalReadVectorWidthA"] = resetLocalReadVectorWidthA
      state["LocalReadVectorWidthB"] = resetLocalReadVectorWidthB
      state["GlobalReadVectorWidthA"] = resetGlobalReadVectorWidthA
      state["GlobalReadVectorWidthB"] =  resetGlobalReadVectorWidthB
      state["SuppressNoLoadLoop"] = resetSuppressNoLoadLoop
      state["Valid"] = True
      ########################################
      # Initial DepthU
      ########################################
      depthU = userDepthU
      depthUA = depthUB = depthUM = depthU
      if state["ProblemType"]["Sparse"]:
        if state["ProblemType"]["Sparse"] == 2:
          depthUB = depthUB // 2
          depthUM = depthUB if state["DirectToVgprSparseMetadata"] else depthUB // 4
        else:
          depthUA = depthUA // 2
          depthUM = depthUA if state["DirectToVgprSparseMetadata"] else depthUA // 4
      # Confirm the dual-period gate now that MXScaleFormat is resolved: it only
      # applies on the gfx950 HostPreSwizzle pipeline.  The scale swizzle tile
      # spans a fixed 256 K, so dual-period only applies when the data unroll is
      # finer than that tile (ScaleReuse >= 2, i.e. the target DepthU=128).
      # DepthU=256 (reuse 1) stays on the legacy multi-DU path, which rejects
      # PGR2 exactly as before.  Keep the state flag in sync so downstream
      # codegen reads the authoritative value.
      SCALE_SWIZZLE_K = MX_SCALE_SWIZZLE_K
      dualPeriodMXFP8 = (state.get("_DualPeriodMXFP8", False)
                         and state["MXScaleFormat"] == "HostPreSwizzle"
                         and mxDepthUFinerThanScaleSwizzleTile(depthU))

      # PrefetchLocalRead is not a gate. The dual-period schedule pins its own
      # plr=0 base and applies for both PLR0 and PLR1, matching the baseline.
      # The partition constraint belongs after the scale period has confirmed
      # this is truly dual-period. The provisional gate above also covers
      # DU256 while selecting geometry, but DU256 has ScaleReuse=1 and must
      # retain its existing partition eligibility.
      if dualPeriodMXFP8:
        # Kernel.mainLoop splits each MIWaveTile axis in half at the scale
        # local-read granularity (SubtileScaleEmit.scaleLocalReadTiles) and the
        # scheduler normalizes the split, so count the partitions with the same
        # two rules.  Both axes have scale reads: a dual-period kernel is a
        # gfx950 kernel, where MX scales on one operand only are rejected
        # before this point.  Partition-directed prefetch needs at least two
        # partitions to have a distinct next partition
        # (Subtile/LogicalScheduler.MFMASchedulerConfig.__post_init__): without
        # the check the solution validates and then asserts out of code-gen.
        # Lazy import: Components/Subtile at module scope deadlocks the package load.
        from ..Components.Subtile.LogicalScheduler import dualPeriodPartitionSizes
        from ..Components.Subtile.SubtileGeometry import MXScaleLRGeometry
        from ..Components.Subtile.SubtileScaleEmit import isOddScaleDim, scaleLocalReadTiles
        numPartitions = 1
        for dim, tiles in enumerate(state["MIWaveTile"]):
          scaleReadTiles = scaleLocalReadTiles(isOddScaleDim(state, dim), MXScaleLRGeometry.subtileShape[0])
          numPartitions *= len(dualPeriodPartitionSizes(tiles, scaleReadTiles, "MN"[dim]))
        if numPartitions < 2:
          reject(state, printRejectionReason,
                 "dual-period MXFP8 requires at least two normalized partitions")
          state["_DualPeriodMXFP8"] = False
          return

      state["_DualPeriodMXFP8"] = dualPeriodMXFP8

      # Scale epoch period, in K.  The dual-period path decouples the scale
      # cadence from the data unroll: it loads the fixed 256-K swizzle tile,
      # which then feeds (256/depthU) consecutive data iterations.  Every other
      # path keeps scales in lockstep with the data, so the epoch is the data
      # unroll and each fetch is consumed once.  Both cases are recorded here so
      # downstream code reads the period directly instead of re-deriving it from
      # the dual-period flag.
      scalePeriod = SCALE_SWIZZLE_K if dualPeriodMXFP8 else depthU
      state["_ScalePeriodUA"] = scalePeriod
      state["_ScalePeriodUB"] = scalePeriod
      scaleReuse = scalePeriod // depthU if depthU > 0 else 1
      state["_ScaleReuseA"] = scaleReuse
      state["_ScaleReuseB"] = scaleReuse

      if state["MXScaleFormat"] == "HostPreSwizzle":
        mxBlock = state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]
        # MXFP8 subtile (AB_B8): 256B K swizzle tiles → dataDU=128 < DepthU=256.
        # MXFP4/BF16 subtile (AB_B4/B16) use a different data layout; keep full DepthU.
        # The dual-period MXFP8 path deliberately stays single-DU (data==scale SRDs
        # advance independently), so it must NOT take the multi-DU split below.
        enableMultiDu = (
          state.get("UseSubtileImpl")
          and state.get("_ABTilePairA") == "AB_B8"
          and state.get("_ABTilePairB") == "AB_B8"
          and not dualPeriodMXFP8
        )
        if mxBlock and enableMultiDu:
          swizzleSize1 = 256
          dataDU = depthU * state["MatrixInstK"] // swizzleSize1
          if dataDU < depthU and max(state["MacroTileA"], state["MacroTileB"]) > dataDU:
            depthUA = dataDU
            depthUB = dataDU
            if state["PrefetchGlobalRead"] > 1:
              reject(state, printRejectionReason,
                     f"Multi-DU (DepthU={depthU}, dataDU={dataDU}) is incompatible "
                     f"with PrefetchGlobalRead={state['PrefetchGlobalRead']}")

      state["_DepthU"] = depthU
      state["DepthU"] = depthU

      # One K-group of scales per MXBlock: a DepthU below it has no scale to load
      # (DepthU // MXBlock is 0 and later divides by zero).
      for tc in ("A", "B"):
        mxBlock = state["ProblemType"][f"MXBlock{tc}"]
        if mxBlock and depthU < mxBlock:
          reject(state, printRejectionReason,
                 f"MX scale for {tc} requires DepthU >= MXBlock{tc} ({depthU} < {mxBlock})")
          return
      if not _validateMX2DTdmMSplit(state, printRejectionReason):
        return
      if not _validateMXScaleKGroupSplit(state, printRejectionReason):
        return

      # Scales are sized by their epoch period, so _DepthUMXS* counts the scale
      # rows in one epoch: 256/32 = 8 on the dual-period path, even though the
      # data unroll there is only depthU (128).
      state["_DepthUA"] = depthUA# internal — data SRD advance
      if state["ProblemType"]["MXBlockA"]:
        state["_DepthUMXSA"] = state["_ScalePeriodUA"] // state["ProblemType"]["MXBlockA"]
      state["_DepthUB"] = depthUB# internal — data SRD advance
      if state["ProblemType"]["MXBlockB"]:
        state["_DepthUMXSB"] = state["_ScalePeriodUB"] // state["ProblemType"]["MXBlockB"]
      state["_DepthUMetadata"] = depthUM# internal

      # Subtile only: this is a rule about the subtile tile geometry, and the
      # classic path has its own LocalSplitU K handling. Scoped here rather
      # than inside a shared block because the surrounding code in this
      # function runs for every solution.
      #
      # LocalSplitU divides each operand's K extent by the group count, and the
      # duUnit check above guarantees that is exact -- but it tests the shared
      # DepthU, while the tile geometry is built from the per-tensor _DepthU{tc}.
      # Multi-DU drives those below DepthU, so a split that duUnit accepted can
      # still leave a group holding less than one subtile K unit and collapse
      # the K grid to zero. TileInfo would then divide by it, which is a
      # ZeroDivisionError out of a validator rather than a rejection.
      if state["UseSubtileImpl"] and state["LocalSplitU"] > 1:
        # Dual-period MXFP8 is the one path where the scale epoch is not the
        # loop DepthU: one fetch of scales feeds several data iterations. The
        # data slices would split by group while the scale epoch stayed whole,
        # so a group would scale its own K with another slice's exponents --
        # wrong numbers rather than a fault, hence a rejection. Decided here
        # rather than with the other subtile rules because dualPeriodMXFP8 is
        # only authoritative once this function has revised it.
        if dualPeriodMXFP8:
          reject(state, printRejectionReason,
                 "UseSubtileImpl=1 does not support LocalSplitU>1 (got %d) with "
                 "dual-period MXFP8: the scale epoch spans several data "
                 "iterations and does not split with them" % state["LocalSplitU"])
          return
        # fp6 groups would read the wrong K: a group's K offset is sized in the
        # 1-byte load footprint rather than fp6's 0.75 B, and its LDS write base
        # takes the whole wave id rather than the wave's id within the group.
        if (state["ProblemType"]["MacDataTypeA"].is6bitFloat()
            or state["ProblemType"]["MacDataTypeB"].is6bitFloat()):
          reject(state, printRejectionReason,
                 "UseSubtileImpl=1 does not support LocalSplitU>1 (got %d) with "
                 "fp6 operands" % state["LocalSplitU"])
          return
        subIterKUnit = (subtileNumSubIterK(state, dualPeriodMXFP8)
                        * state["MatrixInstK"] * state["LocalSplitU"])
        for tc in ("A", "B"):
          tensorDepthU = state["_DepthU%s" % tc]
          if tensorDepthU % subIterKUnit != 0:
            reject(state, printRejectionReason,
                   f"UseSubtileImpl=1 with LocalSplitU={state['LocalSplitU']} needs "
                   f"_DepthU{tc} ({tensorDepthU}) to be a multiple of {subIterKUnit}; "
                   f"each group must still hold a whole subtile K unit")
            return

      # Runs here (not earlier) because it needs MacroTileA/B and _DepthUA/B,
      # which TileInfo reads and which are only set by this point.
      if not validateSubtileGRKPartition(state, printRejectionReason):
        return

      # fp6 doesn't support LDS padding yet.
      for tc in ["A", "B"]:
        if state["ProblemType"]["MacDataType%s" % tc].is6bitFloat():
          if state["LdsPad%s" % tc] == -1:
            state["LdsPad%s" % tc] = 0
          if state["LdsBlockSizePerPad%s" % tc] == -1:
            state["LdsBlockSizePerPad%s" % tc] = 0
          if state["LdsPad%s" % tc] != 0 or state["LdsBlockSizePerPad%s" % tc] != 0:
            reject(state, printRejectionReason,
                   f"fp6 MacDataType{tc}: LdsPad{tc} and LdsBlockSizePerPad{tc} must be 0")
            return

      iterModeMask = state["TDMIterateMode"]
      autoTdmIterateMode = iterModeMask == -1
      if state["TDMInst"] and state["EnableMatrixInstruction"]:
        # Stage 1: decide iterate-mode per tensor.
        if iterModeMask == -1:
          state.pop("_TDMIterateModeA", None)
          state.pop("_TDMIterateModeB", None)
          for tc in ["A", "B"]:
            if not state["UnrollMajorLDS%s" % tc]:
              continue
            vw = state["VectorWidth%s" % tc]
            bpe_tc = state["ProblemType"]["MacDataType%s" % tc].numBytes()
            lbspp = roundUpToNearestMultiple(int(state["_DepthU%s" % tc] * bpe_tc * vw), 256)
            if lbspp > 1024:
              state["_TDMIterateMode%s" % tc] = True
          # Resolve -1 into the concrete mask for kernel naming. backupValues
          # restores -1 before each DepthU candidate, so this overwrite is safe.
          state["TDMIterateMode"] = (1 if state.get("_TDMIterateModeA", False) else 0) | \
                                    (2 if state.get("_TDMIterateModeB", False) else 0)
        else:
          if iterModeMask & 1:
            if not state["UnrollMajorLDSA"]:
              reject(state, printRejectionReason, "TDMIterateMode bit for A set but UnrollMajorLDSA is False")
              return
            state["_TDMIterateModeA"] = True
          if iterModeMask & 2:
            if not state["UnrollMajorLDSB"]:
              reject(state, printRejectionReason, "TDMIterateMode bit for B set but UnrollMajorLDSB is False")
              return
            state["_TDMIterateModeB"] = True

        # Stage 2: for non-iterate tensors, halve auto-derived VW until LBSPP
        # fits the pad_interval 1024 B limit.
        multiple = 256
        for tc in ["A", "B"]:
          if state.get("_TDMIterateMode%s" % tc, False):
            continue
          if not state.get("_inputVW%s_was_auto" % tc, False):
            continue
          if not state["UnrollMajorLDS%s" % tc]:
            continue
          vw = state["VectorWidth%s" % tc]
          if vw <= 1:
            continue
          tmpBpe = state["ProblemType"]["MacDataType%s" % tc].numBytes()
          depthU_tc = state["_DepthU%s" % tc]
          origVw = vw
          while vw > 1:
            candidate = roundUpToNearestMultiple(int(depthU_tc * tmpBpe * vw), multiple)
            if ldsBlockError(candidate) is None:
              break  # current VW fits the pad_interval encoding
            vw //= 2
          if vw != origVw:
            state["VectorWidth%s" % tc] = vw
            # Update derived values that were set from VW before depthUIteration
            if state["ProblemType"].get("MXBlock%s" % tc) and not state.get("DirectToVgpr%s" % tc):
              state["VectorWidthMXS%s" % tc] = vw

      # Check the final widths after iterate/VW resolution. Only mode 2 can select WTCB.
      mode = state["LDSSegmentInterleave"]
      state["_WaveTileContiguousA"] = (mode in (-1, 1)
                                      and bool(isaInfoMap[isa].archCaps["UsesWaveTileContiguousAMapping"])
                                      and state["EnableMatrixInstruction"]
                                      and state["MIWaveGroup"] == [2, 2]
                                      and not TDMSplit.any_split(state)
                                      and state["MIWaveTile"][0] > state["VectorWidthA"])
      state["_WaveTileContiguousB"] = False
      if mode == 2:
        reason = segBContiguousReason(state)
        if reason is None and _resolveStoreRemapVectorWidth(state) != 0:
          reason = "B-priority requires StoreRemapVectorWidth=0"
        if reason:
          reject(state, printRejectionReason, f"LDSSegmentInterleave=2 requires WTCB: {reason}")
          return
        state["_WaveTileContiguousB"] = True
      if state["TDMInst"] and autoTdmIterateMode:
        for tc, bit in (("A", 1), ("B", 2)):
          if state["_WaveTileContiguous" + tc]:
            # Recompute auto from the actual padding block below; keep VW fixed.
            state.pop("_TDMIterateMode" + tc, None)
            state["TDMIterateMode"] &= ~bit

      for tc in ["A", "B"]:
        if state.get("_TDMIterateMode%s" % tc, False) and state["ProblemType"]["TLU%s" % tc]:
          reject(state, printRejectionReason,
                 "TDMIterateMode %s requires TLU%s to be False" % (tc, tc))
          return

      if state["TDMInst"] and state["EnableMatrixInstruction"] and \
         state["ProblemType"]["FusedA2A"] == "A2AGemm" and \
         (not tdmWaveSeparated(state) or tdmSeparateABDescriptors(state)):
        reject(state, printRejectionReason,
               "FusedA2A=A2AGemm with TDM loads requires A and B on one wave-separated "
               "descriptor set")
        return

      Solution.checkAndAssignWaveSeparateGlobalRead(state, 'A', printRejectionReason)
      Solution.checkAndAssignWaveSeparateGlobalRead(state, 'B', printRejectionReason)
      if state["ProblemType"]["Sparse"]:
        if state["ProblemType"]["Sparse"] == 2:
          if not state["DirectToVgprSparseMetadata"]:
            Solution.checkAndAssignWaveSeparateGlobalRead(state, 'Metadata', printRejectionReason)
        else:
          if not state["DirectToVgprSparseMetadata"]:
            Solution.checkAndAssignWaveSeparateGlobalRead(state, 'Metadata', printRejectionReason)

      # Set up stagger shift:
      bpeAB = state["ProblemType"]["DataType"].numBytes()
      # (1<<staggerStrideShift) is number of loop iterations to traverse the stride
      if state["StaggerU"] == 0:
        state["StaggerUMapping"] = 0
        state["StaggerUStride"] = 0

      if state["StaggerUStride"] == -1 or state["StaggerUStride"] < (state["DepthU"] * bpeAB):
        # (StaggerUStride) shoud be greater than or equal to (DepthU * bpeAB)
        target_stagger_stride = state["DepthU"] * bpeAB
        # Assert that it is an int or a float with no fractional part
        is_integer = isinstance(target_stagger_stride, int) \
                     or (isinstance(target_stagger_stride, float) and target_stagger_stride.is_integer())
        assert is_integer, "StaggerUStride must be an int or a float with no fractional part"
        state["StaggerUStride"] = int(target_stagger_stride)
        state["_staggerStrideShift"] = 0
      else:
        state["_staggerStrideShift"] = (int)(math.ceil(math.log(state["StaggerUStride"] / (state["DepthU"] * bpeAB), 2)))

      def getLdsBpe(tc: str) -> float:
        return state["ProblemType"]["DataType%s"%tc].numBytes() if state["ConvertAfterDS"] else state["ProblemType"]["MacDataType%s"%tc].numBytes()

      def fp32LrvwTile(tc: str) -> int:
        return effective_lrvw_tile(
            vectorWidth=state[f"VectorWidth{tc}"],
            unrollMajorLDS=state[f"UnrollMajorLDS{tc}"],
            macDataTypeBytes=state["ProblemType"][f"MacDataType{tc}"].numBytes(),
            enableMatrixInstruction=state["EnableMatrixInstruction"],
            miInputPerThread=state["MIInputPerThread" if tc == "A" else "MIInputPerThreadB"],
            useF32XEmulation=state["UseF32XEmulation"],
            useMFMAF32XEmulation=state["UseMFMAF32XEmulation"],
            useCustomMainLoopSchedule=state["UseCustomMainLoopSchedule"],
            hasWMMAV3=wmmaV3)

      def tdmTileMajorComponentLayout(tc: str, mt: int) -> Tuple[int, int]:
        """Raw equal-component layout used by wave-separated TDM."""
        if (not (state["enableTDMA"] and state["enableTDMB"])
            or state["NumWaves"] <= 1
            or state.get("UseSubtileImpl", False)):
          return 0, 1

        numComponents = state["NumWaves"] // 2
        du = state["_DepthU%s" % tc]
        sparse = state["ProblemType"]["Sparse"]
        dim1Divisor = 2 if state["TDMSplit%s" % tc] and not sparse else 1

        # _DepthU{tc} is the effective A/B storage depth: it equals DepthU for
        # dense tensors and already accounts for the compressed sparse operand.
        # TDMSplit divides each dense component once more in the descriptor.
        bpeTimesFour = int(getLdsBpe(tc) * 4)
        componentBytes = (mt // numComponents * du * bpeTimesFour
                          // (4 * dim1Divisor))
        return componentBytes, numComponents

      def calcLdsPad(isaInfoMap: Dict[str, IsaInfo]) -> Tuple[int, int, int, int, int]:
        # SubtileImpl: LDS padding is disabled.
        # gfx950 subtile uses software swizzle+rotation for bank conflict avoidance instead.
        # gfx1250 subtile (TDM) currently has no bank conflict mitigation -- TDM hardware
        # padding could be enabled here in the future by computing non-zero LdsPad values.
        if state["UseSubtileImpl"]:
          return 0, 0, 0, 0, 0
        numBytesA = state["ProblemType"]["MacDataTypeA"].numBytes()
        numBytesB = state["ProblemType"]["MacDataTypeB"].numBytes()
        lrvwA = state["LocalReadVectorWidthA"]
        lrvwB = state["LocalReadVectorWidthB"]
        ldsPadA = state["LdsPadA"]
        ldsPadB = state["LdsPadB"]
        ldsPadM = state["LdsPadMetadata"]
        optPadA = lrvwA
        optPadB = lrvwB
        readRegsA = int(lrvwA * state["ProblemType"]["MacDataTypeA"].numBytes() // 4)
        readRegsB = int(lrvwB * state["ProblemType"]["MacDataTypeB"].numBytes() // 4)
        if state["ProblemType"]["Sparse"]:
          if state["ProblemType"]["Sparse"] == 2:
            optPadB //= 2
            readRegsB //= 2
          else:
            optPadA //= 2
            readRegsA //= 2
        if (not isaInfoMap[isa].asmCaps['HasWMMA']) and (readRegsA > 6 or readRegsB > 6):
          reject(state, "LocalReadVectorWidth results in attempting to read LDS larger than b192, reject")
          return ldsPadA, ldsPadB, ldsPadM, 0, 0
        if state["EnableMatrixInstruction"]:
          # MI16x16xNx1 needs double padding to avoid bank conflict:
          # WMMA_V3 doubles when readRegs == 2; other ISAs double when readRegs in {1, 4}.
          if state["MatrixInstB"] == 1 and state["MatrixInstM"] == 16:
            if wmmaV3:
              if readRegsA == 2: optPadA *= 2
              if readRegsB == 2: optPadB *= 2
            else:
              if readRegsA in (1, 4): optPadA *= 2
              if readRegsB in (1, 4): optPadB *= 2

        def calcLdsPadPerOperand(tc: str, idx: int, numBytes: float, lrvw: int, optPad: int) -> int:
          """Auto-resolve LdsPad{tc} (tc in {A, B}) when the user left it on -1.

          Order of overrides is intentional: later writes can clobber earlier
          ones (e.g. the gfx1250 solver path can replace the MatrixInstM=16
          formula, and the DirectToLds branch overrides everything that came
          before).
          """
          mt   = state[f"MacroTile{idx}"]
          vw   = state[f"VectorWidth{tc}"]
          grvw = state[f"GlobalReadVectorWidth{tc}"]
          ldstr     = state.get(f"enableLDSTr{tc}", False)
          tdm       = state.get(f"enableTDM{tc}", False)
          macDtype  = state["ProblemType"][f"MacDataType{tc}"]
          tlu       = state["ProblemType"][f"TLU{tc}"]
          (tdmComponentBytes, tdmNumComponents) = (
              tdmTileMajorComponentLayout(tc, mt))

          ldsPad = 0
          if not state[f"UnrollMajorLDS{tc}"]:
            if state["EnableMatrixInstruction"]:
              if state["MatrixInstB"] == 1 and state["MatrixInstM"] == 16:
                # One pass over every bank: 64 banks of 4 bytes, 32 on earlier
                # chips. Same spelling as calcLdsBlockSizePerPad below.
                bankCycle = 256 if wmmaV3 else 128
                ldsPad = int(((16 * vw * numBytes + mt * numBytes * lrvw) % bankCycle) // numBytes)
              if grvw * numBytes == 32 and ldsPad == 0:
                ldsPad = int(16 // numBytes)
              if wmmaV3:
                # MIWaveTile / MIWaveGroup are only populated for MFMA/WMMA
                # kernels; reading them outside this guard breaks non-MI dtypes
                # (e.g. FP64) where the keys are absent.
                miwt = state["MIWaveTile"][idx]
                miwg = state["MIWaveGroup"][idx]
                if macDtype.numBytes() == 0.5 and ldstr:
                  ldsPad = get_fp4_mt_config(
                      mt, "pad", miwt, miwg, state["MatrixInstK"], tdm,
                      tdmComponentBytes=tdmComponentBytes,
                      tdmNumComponents=tdmNumComponents)
                elif _usesFp8LdsConfig(macDtype, state) and ldstr:
                  ldsPad = get_fp8_mt_config(
                      mt, "pad", miwt, miwg, state["MatrixInstK"], tdm,
                      tdmComponentBytes=tdmComponentBytes,
                      tdmNumComponents=tdmNumComponents)
                elif macDtype.numBytes() == 2 and ldstr:
                  ldsPad = get_fp16_mt_config(mt, "pad", miwg,
                              miInputPerThUnroll=state["MIInputPerThread"],
                              lrvw=state[f"LocalReadVectorWidth{tc}"],
                              miWaveTile=miwt,
                              vw=vw,
                              matrixInstK=state["MatrixInstK"],
                              usesTDM=tdm,
                              tdmComponentBytes=tdmComponentBytes,
                              tdmNumComponents=tdmNumComponents)
                # isLDSTrEnabled has no arm for fp32, so TDM decides here.
                elif macDtype.numBytes() == 4 and tdm:
                  ldsPad = get_fp32_mt_config(mt, "pad",
                              vw, state[f"LocalReadVectorWidth{tc}"], miwg,
                              miInputPerThread=state[f"MIInputPerThread{tc}"],
                              miWaveTile=miwt,
                              matrixInstK=state["MatrixInstK"],
                              usesTDM=tdm,
                              xf32EmuPack=state.get("UseF32XEmulation", False),
                              tdmComponentBytes=tdmComponentBytes,
                              tdmNumComponents=tdmNumComponents,
                              lrvwTile=fp32LrvwTile(tc))
              if state[f"DirectToLds{tc}"]:
                # TODO: Check if there are cases which benefit from padding, currently set to zero by default
                ldsPad = state["MatrixInstM"] if ldstr else 0
            else: # mac instruction
              ldsPad = 0 if tlu else vw
          else:
            if state[f"DirectToLds{tc}"]:
              if not tlu:
                bpe = state["ProblemType"][f"DataType{tc}"].numBytes()
                LdsStride            = vw   * bpe * state["DepthU"]
                MinLdsBlockSizePerPad = grvw * bpe * state["WavefrontSize"]
                isM0PadEnough = LdsStride >= MinLdsBlockSizePerPad
                ldsPad = state["MatrixInstK"] if bpe == 2 and not isM0PadEnough else 2 * lrvw
              else:
                ldsPad = 0
            else:
              ldsPad = max(grvw, optPad)
          assert ldsPad >= 0
          return ldsPad

        if ldsPadA == -1:
          ldsPadA = calcLdsPadPerOperand("A", 0, numBytesA, lrvwA, optPadA)
        if ldsPadB == -1:
          ldsPadB = calcLdsPadPerOperand("B", 1, numBytesB, lrvwB, optPadB)

        if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
          optPadM = (optPadB if state["ProblemType"]["Sparse"] == 2 else optPadA) // 4
          grvwM = (state["GlobalReadVectorWidthB"] if state["ProblemType"]["Sparse"] == 2 else state["GlobalReadVectorWidthA"])  // 4
          vwM = (state["VectorWidthB"] if state["ProblemType"]["Sparse"] == 2 else state["VectorWidthA"]) // 4

          if ldsPadM == -1:
            ldsPadM = 0
            if state["EnableMatrixInstruction"] and state["UnrollMajorLDSMetadata"]:
              ldsPadM = max(grvwM, optPadM)
            elif wmmaV3 and state["EnableMatrixInstruction"] and state.get("enableLDSTrMetadata", False):
              # TileMajor (UnrollMajorLDSMetadata=False): metadata is
              # byte-typed and its TileMajor LDS read uses ds_load_tr8_b64.
              # reuse FP8 bank-conflict search instead of the coarse vwM fallback.
              mIdx = 0 if state["ProblemType"]["Sparse"] == 1 else 1
              miwtM = state["MIWaveTile"][mIdx]
              miwgM = state["MIWaveGroup"][mIdx]
              lrvwBytesM = state.get("LocalReadVectorWidthMetadata", 0) // 4
              miInputPerThreadBytesM = state.get("MIInputPerThreadMetadata", 0)
              ldsPadM = get_metadata_mt_config(state["MacroTileMetadata"], "pad",
                                               miwtM, miwgM, lrvwBytesM,
                                               miInputPerThreadBytesM,
                                               state["MatrixInstK"],
                                               state.get("enableTDMMetadata", False))
            elif not state["ProblemType"]["TLUMetadata"]:
              # Legacy (MetadataLayout=0) TileMajor-without-LDSTr fallback (not UnrollMajorLDSMetadata).
              ldsPadM = vwM
            ## turn-off padding for directToLds
            if state["EnableMatrixInstruction"] and state["TransposeLDSMetadata"] and state["DirectToLdsMetadata"]:
              ldsPadM = 0
            # TDM pads must be an even number of dwords (see LDS_PAD_STEP_BYTES).
            if state["TDMInst"] and ldsPadM != 0:
              ldsPadM = roundUpToNearestMultiple(int(ldsPadM), LDS_PAD_STEP_BYTES)
          assert(ldsPadM >= 0)

        def removeLdsPadLogicForDTL(tc, ldsPad):
          ret = ldsPad
          miwt = state["MIWaveTile%s"%tc]
          # If TLU = 1 and not using LDSTR, lds read is contiguous so no padding needed
          if state["ProblemType"]["TLU%s"%tc] and (not state["enableLDSTr%s"%tc]):
            ret = 0
          if state["ProblemType"]["TLU%s"%tc] and state["enableLDSTr%s"%tc] \
             and (miwt & (miwt-1)) != 0 and state["UseGeneralizedNLCOne%s"%tc]:
            ret = 0
          return ret

        if state["DirectToLdsA"]:
          ldsPadA = removeLdsPadLogicForDTL('A', ldsPadA)
        if state["DirectToLdsB"]:
          ldsPadB = removeLdsPadLogicForDTL('B', ldsPadB)
        # set ldsPadA,B=0 for DirectToVgpr
        if state["DirectToVgprA"]:
          ldsPadA = 0
        if state["DirectToVgprB"]:
          ldsPadB = 0

        def calcLdsPadPerMxOperand(tc: str) -> int:
          """Auto-resolve LdsPad{tc} (tc in {MXSA, MXSB}) when user left it on -1."""
          if state[f"LdsPad{tc}"] != -1:
            return state[f"LdsPad{tc}"]
          sub = tc[-1]   # "A" or "B"
          if not state["ProblemType"][f"MXBlock{sub}"]:
            return 0
          if wmmaV3:
            vectorWidth = state[f"VectorWidth{sub}"]
            return get_mxs_mt_config(state["MatrixInstK"],
                                      state["ProblemType"][f"MXBlock{sub}"],
                                      vectorWidth, "pad")
          return 0

        ldsPadMXSA = calcLdsPadPerMxOperand("MXSA")
        ldsPadMXSB = calcLdsPadPerMxOperand("MXSB")

        if state["TDMInst"]:
          pads = {"A": ldsPadA * state["ProblemType"]["MacDataTypeA"].numBytes(), "B": ldsPadB * state["ProblemType"]["MacDataTypeB"].numBytes(), "MXSA": ldsPadMXSA, "MXSB": ldsPadMXSB}
          if state["ProblemType"]["Sparse"]:
            pads["Metadata"] = ldsPadM  # already in bytes (metadata bpe=1)
          for tc, val in pads.items():
            if val == 0: continue
            err = ldsPadError(int(val), LDS_PAD_STEP_BYTES)
            if err:
              reject(state, printRejectionReason,
                     f"ldsPad{tc}={int(val)}: {err} for the TDM pad_amount field")

        return ldsPadA, ldsPadB, ldsPadM, ldsPadMXSA, ldsPadMXSB

      def checkLdsBlockSizePerPadForTDM(ldsBlockSizePerPadA: int, ldsBlockSizePerPadB: int, ldsBlockSizePerPadMXSA: int, ldsBlockSizePerPadMXSB: int, ldsBlockSizePerPadMetadata: int = 0):
        if state["TDMInst"]:
          if autoTdmIterateMode and (state.get("_WaveTileContiguousA") or state.get("_WaveTileContiguousB")):
            # Contiguous tiles change the row mapping, not whether TDM may walk rows.
            # Explicit iterate bits are preserved; auto uses the recomputed
            # padding block at the already-fixed vector width.
            for tc, block in (("A", ldsBlockSizePerPadA), ("B", ldsBlockSizePerPadB)):
              if not state.get("_WaveTileContiguous" + tc):
                continue
              if (state["UnrollMajorLDS" + tc] and state["LdsPad" + tc] != 0
                  and block > TDM_PAD_INTERVAL_LIMIT):
                if state["ProblemType"]["TLU" + tc]:
                  reject(state, printRejectionReason,
                         "TDMIterateMode %s requires TLU%s to be False" % (tc, tc))
                  return
                state["_TDMIterateMode" + tc] = True
              else:
                state.pop("_TDMIterateMode" + tc, None)
            state["TDMIterateMode"] = ((1 if state.get("_TDMIterateModeA", False) else 0)
                                       | (2 if state.get("_TDMIterateModeB", False) else 0))
          pads = {"A": ldsBlockSizePerPadA, "B": ldsBlockSizePerPadB, "MXSA": ldsBlockSizePerPadMXSA, "MXSB": ldsBlockSizePerPadMXSB}
          if state["ProblemType"]["Sparse"]:
            pads["Metadata"] = ldsBlockSizePerPadMetadata
          for tc, val in pads.items():
            # A/B in iterate-mode bypass the pad_interval encoding; skip their
            # check. MXSA/MXSB/Metadata do not support iterate-mode, so their
            # LBSPP must still satisfy the pad_interval constraints.
            if tc in ("A", "B") and (state.get("_TDMIterateMode%s" % tc, False)
                                      or isSubtileIterateMode(state, tc)):
              if val == 0:
                reject(state, printRejectionReason,
                       f"TDMIterateMode set for {tc} but LdsBlockSizePerPad{tc}=0; "
                       f"iterate-mode needs a non-zero pad block.")
                return
              # Iterate mode only exists to reach pad blocks the pad_interval field
              # cannot encode. Up to the limit the plain pad_interval path produces
              # the same layout with one descriptor and no walk, so a pad block that
              # fits is a sign the iterate bit was set by mistake.
              if (state.get("_TDMIterateMode%s" % tc, False)
                  and val <= TDM_PAD_INTERVAL_LIMIT):
                reject(state, printRejectionReason,
                       f"TDMIterateMode set for {tc} but LdsBlockSizePerPad{tc}={val} "
                       f"is within the {TDM_PAD_INTERVAL_LIMIT}B pad_interval limit, "
                       f"which non-iterate mode already covers; clear the "
                       f"TDMIterateMode bit for {tc}.")
                return
              continue
            if val == 0: continue
            err = ldsBlockError(val)
            if err:
              reject(state, printRejectionReason,
                     f"LdsBlockSizePerPad{tc}={val}: {err} for the TDM pad_interval "
                     "field. Set TDMIterateMode or reduce DepthU / VectorWidth.")
              return

      def calcMXSLdsBlockSizePerPad(tc: str, lrvw: int) -> int:
        LdsBlockSizePerPad = state["LdsBlockSizePerPad%s"%tc]
        if wmmaV3:
          if LdsBlockSizePerPad != -1:
            return LdsBlockSizePerPad
          subTc = tc[3]
          mxBlock = state["ProblemType"]["MXBlock%s"%subTc]
          if not mxBlock:
            return 0
          vectorWidth = state["VectorWidth%s"%subTc]
          return get_mxs_mt_config(state["MatrixInstK"], mxBlock,
                                   vectorWidth, "perBlock")
        return 0

      def calcMetadataLdsBlockSizePerPad() -> int:
        """Auto-resolve LdsBlockSizePerPadMetadata when left on -1.
          - UnrollMajorLDS (K-major): same roundUpToNearestMultiple(DepthU*bpe)
            heuristic A/B use for their K-major layout (bpe=1, metadata is
            byte-typed).
          - TileMajor (UnrollMajorLDSMetadata=False; note
            `state["UnrollMajorLDSMetadata"] = state["TransposeLDSMetadata"]`,
            so this is also TransposeLDSMetadata=False) with enableLDSTrMetadata:
            reuse the FP8 ds_load_tr8_b64 bank-conflict search
            (get_metadata_mt_config), since enableLDSTrMetadata shares that
            exact HW cap/instruction.
        """
        if not state["ProblemType"]["Sparse"] or state["DirectToVgprSparseMetadata"]:
          return 0
        LdsBlockSizePerPad = state["LdsBlockSizePerPadMetadata"]
        if LdsBlockSizePerPad == -1:
          LdsBlockSizePerPad = 0
          if state["EnableMatrixInstruction"]:
            multiple = 256 if wmmaV3 else 128
            if state["UnrollMajorLDSMetadata"]:
              LdsBlockSizePerPad = roundUpToNearestMultiple(int(state["_DepthUMetadata"]), multiple)
            elif wmmaV3 and state.get("enableLDSTrMetadata", False):
              mIdx = 0 if state["ProblemType"]["Sparse"] == 1 else 1
              miwtM = state["MIWaveTile"][mIdx]
              miwgM = state["MIWaveGroup"][mIdx]
              lrvwBytesM = state.get("LocalReadVectorWidthMetadata", 0) // 4
              miInputPerThreadBytesM = state.get("MIInputPerThreadMetadata", 0)
              LdsBlockSizePerPad = get_metadata_mt_config(state["MacroTileMetadata"], "perBlock",
                                                          miwtM, miwgM, lrvwBytesM,
                                                          miInputPerThreadBytesM,
                                                          state["MatrixInstK"],
                                                          state.get("enableTDMMetadata", False))
        if state["DirectToLdsMetadata"]:
          LdsBlockSizePerPad = 0
        # Wave-separated TDM restarts the LDS pad interval at each wave's piece of the
        # metadata tile, so a piece must not straddle a pad-block boundary (a piece that
        # starts mid-block but ends within it is fine, e.g. a whole tile under one block).
        # Auto (-1) shrinks the block to gcd(block, piece); a manual value is rejected.
        if LdsBlockSizePerPad and state["UnrollMajorLDSMetadata"] and state["TDMInst"] \
            and tdmWaveSeparated(state):
          numComp = tdmWavePartition(state, "Metadata")[0]
          if numComp > 1:
            pieceBytes = (state["MacroTileMetadata"] // numComp) * int(state["_DepthUMetadata"])
            if any(start % LdsBlockSizePerPad and start % LdsBlockSizePerPad + pieceBytes > LdsBlockSizePerPad
                   for start in range(pieceBytes, pieceBytes * numComp, pieceBytes)):
              if state["LdsBlockSizePerPadMetadata"] == -1:
                LdsBlockSizePerPad = math.gcd(LdsBlockSizePerPad, pieceBytes)
              else:
                reject(state, printRejectionReason,
                       f"LdsBlockSizePerPadMetadata={LdsBlockSizePerPad} splits "
                       f"TDM metadata piece {pieceBytes}B")
        return int(LdsBlockSizePerPad)

      def calcLdsBlockSizePerPad(tc: str, lrvw: int) -> int:
        if "MXS" in tc:
          return calcMXSLdsBlockSizePerPad(tc, lrvw)
        if tc == "Metadata":
          return calcMetadataLdsBlockSizePerPad()
        if state.get("_WaveTileContiguous" + tc) and state["LdsPad" + tc] == 0:
          # Resolve before the pad_interval check, not only after LDS sizing.
          return 0
        mt = state["MacroTile0"] if ("A" in tc) else state["MacroTile1"]
        LdsBlockSizePerPad = state["LdsBlockSizePerPad%s"%tc]
        tmpBpe = getLdsBpe(tc)
        multiple = 256 if wmmaV3 else 128
        if LdsBlockSizePerPad == -1:
          if state["EnableMatrixInstruction"] and tmpBpe != 0.75:
            if state["UnrollMajorLDS%s"%tc]:
              rowStride = state["VectorWidth%s"%tc]
              LdsBlockSizePerPad = roundUpToNearestMultiple(int(state["_DepthU%s"%tc] * tmpBpe), multiple)
              if state["_DepthU%s"%tc] * tmpBpe * rowStride > multiple:
                LdsBlockSizePerPad = roundUpToNearestMultiple(int(state["_DepthU%s"%tc] * tmpBpe * rowStride), multiple)
            else:
              if state["MatrixInstB"] == 1 and state["MatrixInstM"] == 16:
                LdsBlockSizePerPad = int(mt * tmpBpe * lrvw)
                if wmmaV3:
                  miWaveTileIdx = 0 if "A" in tc else 1
                  ldsType = state["ProblemType"]["DataType%s"%tc] if state["ConvertAfterDS"] else state["ProblemType"]["MacDataType%s"%tc]
                  miwt = state["MIWaveTile"][miWaveTileIdx]
                  miwg = state["MIWaveGroup"][miWaveTileIdx]
                  (tdmComponentBytes, tdmNumComponents) = (
                      tdmTileMajorComponentLayout(tc, mt))
                  if tmpBpe == 0.5 and state.get("enableLDSTr%s"%tc, False):
                    LdsBlockSizePerPad = get_fp4_mt_config(mt, "perBlock", miwt, miwg, state["MatrixInstK"],
                                            state.get(f"enableTDM{tc}", False),
                                            tdmComponentBytes=tdmComponentBytes,
                                            tdmNumComponents=tdmNumComponents)
                  elif tmpBpe == 1 and _usesFp8LdsConfig(ldsType, state) and state.get("enableLDSTr%s"%tc, False):
                    LdsBlockSizePerPad = get_fp8_mt_config(mt, "perBlock", miwt, miwg, state["MatrixInstK"],
                                            state.get(f"enableTDM{tc}", False),
                                            tdmComponentBytes=tdmComponentBytes,
                                            tdmNumComponents=tdmNumComponents)
                  elif tmpBpe == 2 and state.get("enableLDSTr%s"%tc, False):
                    LdsBlockSizePerPad = get_fp16_mt_config(mt, "perBlock", miwg,
                                            miInputPerThUnroll=state["MIInputPerThread"],
                                            lrvw=lrvw,
                                            miWaveTile=miwt,
                                            vw=state[f"VectorWidth{tc}"],
                                            matrixInstK=state["MatrixInstK"],
                                            usesTDM=state.get(f"enableTDM{tc}", False),
                                            tdmComponentBytes=tdmComponentBytes,
                                            tdmNumComponents=tdmNumComponents)
                  # Same rule as the pad above.
                  elif tmpBpe == 4 and state.get(f"enableTDM{tc}", False):
                    if state[f"LdsPad{tc}"] == 0:
                      return 0
                    LdsBlockSizePerPad = get_fp32_mt_config(mt, "perBlock",
                                            state[f"VectorWidth{tc}"], lrvw, miwg,
                                            miInputPerThread=state[f"MIInputPerThread{tc}"],
                                            miWaveTile=miwt,
                                            matrixInstK=state["MatrixInstK"],
                                            usesTDM=True,
                                            xf32EmuPack=state.get("UseF32XEmulation", False),
                                            tdmComponentBytes=tdmComponentBytes,
                                            tdmNumComponents=tdmNumComponents,
                                            lrvwTile=fp32LrvwTile(tc))
              else:
                LdsBlockSizePerPad = 0
          else:
            LdsBlockSizePerPad = 0

        # set LdsBlockSizePerPad,B=0 for DirectToVgpr
        if state["DirectToVgpr%s"%tc]:
          LdsBlockSizePerPad = 0

        if state["DirectToLds%s"%tc]:
          bpeA = state["ProblemType"]["DataType%s"%tc].numBytes()
          # For DTL lds padding must be a multiple of the instruction load size (in bytes)
          # Also, LBSPP must be less than or equal to GRVW*bpe*NumThreads (cannot handle LBSPP larger than m0 inc value)
          MinLdsBlockSizePerPad = int((state[f"GlobalReadVectorWidth%s"%tc] * bpeA) * state["WavefrontSize"])
          MaxLdsBlockSizePerPad = int((state[f"GlobalReadVectorWidth%s"%tc] * bpeA) * state["NumThreads"])
          if state["UseGeneralizedNLCOne%s"%tc]:
            LdsBlockSizePerPad = MinLdsBlockSizePerPad
          else:
            LdsBlockSizePerPad = max(LdsBlockSizePerPad, MinLdsBlockSizePerPad)
            LdsBlockSizePerPad = min(LdsBlockSizePerPad, MaxLdsBlockSizePerPad)
            LdsBlockSizePerPad = roundUpToNearestMultiple(LdsBlockSizePerPad, MinLdsBlockSizePerPad)

        return int(LdsBlockSizePerPad)


      def calcLdsNumBytesAB(mxTc: str, ldsPad: int, LdsBlockSizePerPad: int):
        tc = mxTc.replace("MXS", "")
        if ("MXS" in mxTc) and (state["ProblemType"]["MXBlock%s"%tc] == 0):
          return (0, 0)
        if state["DirectToVgpr%s"%mxTc]:
          return (0, 0)

        bpe = state["ProblemType"]["DataType%s"%tc].numBytes() if state["ConvertAfterDS"] else state["ProblemType"]["MacDataType%s"%tc].numBytes()
        bpe = 1 if ("MXS" in mxTc) else bpe
        ldsAlign = int(64 / state["ProblemType"]["MacDataType%s"%tc].numRegisters())
        ldsAlign = 64 if state["ProblemType"]["MacDataType%s"%tc].is6bitFloat() else ldsAlign

        if "MXS" in mxTc:
          mxTile = mxFreeTile(state, mxTc)
          ldsAlign = mxLdsAlign(mxTile, ldsAlign)
          ldsNumBytes = mxLdsNumBytes(
            state["MacroTile%s"%mxTc],
            state["DepthU"],
            state["ProblemType"]["MXBlock%s"%tc],
            mxTile=mxTile,
            ldsPad=ldsPad,
            unrollMajor=state["UnrollMajorLDS%s"%mxTc],
            padInterval=LdsBlockSizePerPad,
          )
        elif state["UnrollMajorLDS%s"%mxTc]:
          ldsNumBytes = int((state["_DepthU%s"%mxTc] + ldsPad) * state["MacroTile%s"%mxTc] * bpe)
        else:
          ldsNumBytes = int(state["_DepthU%s"%mxTc] * (state["MacroTile%s"%mxTc] + ldsPad) * bpe)
        padInterval = LdsBlockSizePerPad

        if "MXS" not in mxTc and padInterval != 0:
          ldsNumBytes = int((state["_DepthU%s"%mxTc] * state["MacroTile%s"%mxTc] * bpe) / padInterval * (padInterval + ldsPad * bpe))
        ldsNumBytesAligned = roundUpToNearestMultiple(ldsNumBytes, ldsAlign)

        if state["DirectToVgpr%s"%mxTc]:
          ldsNumBytes = 0
          ldsNumBytesAligned = 0

        return (ldsNumBytes, ldsNumBytesAligned)


      def calcLdsNumBytesM():
        if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
          ldsAlign = int(64 / state["ProblemType"]["DataType"].numRegisters())
          ldsAlign = 64 if state["ProblemType"]["DataType"].is6bitFloat() else ldsAlign
          bpeAB = state["ProblemType"]["DataType"].numBytes()
          if state["UnrollMajorLDSMetadata"]:
            ldsNumBytesMetadata = (state["_DepthUMetadata"] + state["LdsPadMetadata"]) * state["MacroTileMetadata"]
          else:
            ldsNumBytesMetadata = state["_DepthUMetadata"] * (state["MacroTileMetadata"] + state["LdsPadMetadata"])
          ldsNumBytesMetadata = roundUp(ldsNumBytesMetadata / bpeAB) # metadata is in byte type. so divide ldsNumBytesMetadata by A,B's bpe
          padInterval = state["LdsBlockSizePerPadMetadata"]
          if padInterval != 0:
            ldsNumBytesMetadata = int(roundUp(state["_DepthUMetadata"] * state["MacroTileMetadata"] / bpeAB) / padInterval * (padInterval + state["LdsPadMetadata"]))
          ldsNumBytesAlignedMetadata = int(roundUpToNearestMultiple(ldsNumBytesMetadata, ldsAlign) * bpeAB)
          ldsNumBytesMetadata = int(ldsNumBytesMetadata * bpeAB)
        else:
          ldsNumBytesMetadata = 0
          ldsNumBytesAlignedMetadata = 0

        return ldsNumBytesMetadata, ldsNumBytesAlignedMetadata

      if state["LocalReadVectorWidthA"] == -1:
        state["LocalReadVectorWidthA"] = state["LocalReadVectorWidth"]
        if (not state["enableLDSTrA"]) and (state["ProblemType"]["Sparse"] == 1):
          state["LocalReadVectorWidthA"] = min(state["LocalReadVectorWidthA"], state["MIInputPerThreadA"])
      if state["LocalReadVectorWidthB"] == -1:
        state["LocalReadVectorWidthB"] = state["LocalReadVectorWidth"]
        if (not state["enableLDSTrB"]) and (state["ProblemType"]["Sparse"] == 2):
          state["LocalReadVectorWidthB"] = min(state["LocalReadVectorWidthB"], state["MIInputPerThreadB"])

      def calLRVW():
        # Default LocalReadVectorWidth
        if state["EnableMatrixInstruction"]:
          # Default LocalReadVectorWidth
          autoLRVWA = False
          maxNumDsLoadBytesA = Solution.MAX_NUM_DS_LOAD_BYTES
          maxLRVWA = int(maxNumDsLoadBytesA // state["ProblemType"]["MacDataTypeA"].numBytes())
          # Set maxLRVW to 32 for 6 bits float: use two load instructions b128(4 vgpr) and b64(2 vgpr) to mimic b192
          if isaInfoMap[isa].asmCaps["HasWMMA_f8f6f4"] and state["ProblemType"]["MacDataTypeA"].numBytes() == 0.75:
            maxLRVWA = 32
          if state["LocalReadVectorWidthA"] == -1:
            autoLRVWA = True
            if state["TransposeLDS"] or (state["MIInputPerThread"] * state["ProblemType"]["MacDataTypeA"].numBytes() > maxNumDsLoadBytesA):
              state["LocalReadVectorWidthA"] = maxLRVWA
            else:
              state["LocalReadVectorWidthA"] = min(state["MIInputPerThreadA"], maxLRVWA)
            if state["LocalReadVectorWidthA"] > maxLRVWA:
              raise RuntimeError("LocalReadVectorWidthA (%d) exceeds max %d (# bytes of lrvw > 32)" \
                                 % (state["LocalReadVectorWidthA"], maxLRVWA))
          else:
            if isaInfoMap[isa].asmCaps["HasWMMA_V3"]:
              if state["LocalReadVectorWidthA"] != maxLRVWA and state["TransposeLDS"]:
                reject(state, printRejectionReason, f"gfx1250 requires lrvwA == {maxLRVWA} for datatype {state['ProblemType']['MacDataTypeA']}, actual value: {state['LocalReadVectorWidthA']}")
            if state["ProblemType"]["Sparse"]:
              if state["LocalReadVectorWidthA"] * state["ProblemType"]["MacDataTypeA"].numBytes() > maxNumDsLoadBytesA:
                reject(state, printRejectionReason, "LocalReadVectorWidthA(%d) * BytePerMacDataTypeA(%s) > %d bytes." % (state["LocalReadVectorWidthA"], state["ProblemType"]["MacDataTypeA"].numBytes(), maxNumDsLoadBytesA))
            elif not state["ProblemType"]["Sparse"] and not state["UseF32XEmulation"] and not(state["ProblemType"]["MacDataTypeA"].is8bitFloat() and (state["MatrixInstK"] in [64, 128,])):
              if state["LocalReadVectorWidthA"] < state["MIInputPerThread"] and not state["LDSTrInst"] and not isaInfoMap[isa].asmCaps["HasWMMA_V3"]:
                reject(state, printRejectionReason, "LocalReadVectorWidthA < %u" %(state["MIInputPerThread"])) # << Rejected here
            if state["LocalReadVectorWidthA"] > state["MIInputPerThread"] and not state["TransposeLDS"]:
              reject(state, printRejectionReason, "LocalReadVectorWidth require Transpose LDS")

          if autoLRVWA:
            if state["LocalReadVectorWidthA"] // state["MIInputPerThreadA"] > 1:
              if (state["DepthU"] // state["MatrixInstK"] <= state["LocalReadVectorWidthA"] // state["MIInputPerThreadA"]):
                # if only have 1 iteration with wider local read, reduce LRVW to have better scheduling (at least 2 iterations)
                state["LocalReadVectorWidthA"] //= 2
            # HalfPLR has room for one local-read iteration in each of its
            # two active half-blocks; do not coalesce multiple iterations.
            if state["_HalfPLR"] & 0x01:
              state["LocalReadVectorWidthA"] = min(
                state["LocalReadVectorWidthA"], state["MIInputPerThreadA"])

          # Default LocalReadVectorWidth
          autoLRVWB = False
          maxNumDsLoadBytesB = Solution.MAX_NUM_DS_LOAD_BYTES
          maxLRVWB = int(maxNumDsLoadBytesB // state["ProblemType"]["MacDataTypeB"].numBytes())
          # Set maxLRVW to 32 for 6 bits float: use two load instructions b128(4 vgpr) and b64(2 vgpr) to mimic b192
          if isaInfoMap[isa].asmCaps["HasWMMA_f8f6f4"] and state["ProblemType"]["MacDataTypeB"].numBytes() == 0.75:
            maxLRVWB = 32
          if state["LocalReadVectorWidthB"] == -1:
            autoLRVWB = True
            if state["TransposeLDS"] or (state["MIInputPerThread"] * state["ProblemType"]["MacDataTypeB"].numBytes() > maxNumDsLoadBytesB):
              state["LocalReadVectorWidthB"] = maxLRVWB
            else:
              state["LocalReadVectorWidthB"] = min(state["MIInputPerThreadB"], maxLRVWB)
            if state["LocalReadVectorWidthB"] > maxLRVWB:
              raise RuntimeError("LocalReadVectorWidthB (%d) exceeds max %d (# bytes of lrvw > 32)" \
                                 % (state["LocalReadVectorWidthB"], maxLRVWB))
          else:
            if isaInfoMap[isa].asmCaps["HasWMMA_V3"]:
              if state["LocalReadVectorWidthB"] != maxLRVWB and state["TransposeLDS"]:
                reject(state, printRejectionReason, f"gfx1250 requires lrvwB == {maxLRVWB} for MacDataTypeB {state['ProblemType']['MacDataTypeB']}, actual value: {state['LocalReadVectorWidthB']}")
            # TODO: Find better conditons to filter gfx1250 solutions
            if state["ProblemType"]["Sparse"]:
              if state["LocalReadVectorWidthB"] * state["ProblemType"]["MacDataTypeB"].numBytes() > maxNumDsLoadBytesB:
                reject(state, printRejectionReason, "LocalReadVectorWidthB(%d) * BytePerMacDataTypeB(%s) > %d bytes." % (state["LocalReadVectorWidthB"], state["ProblemType"]["MacDataTypeB"].numBytes(), maxNumDsLoadBytesB))
            elif not state["ProblemType"]["Sparse"] and not state["UseF32XEmulation"] and not(state["ProblemType"]["MacDataTypeB"].is8bitFloat() and (state["MatrixInstK"] in [64, 128,])):
              if state["LocalReadVectorWidthB"] < state["MIInputPerThread"] and not state["LDSTrInst"] and not isaInfoMap[isa].asmCaps["HasWMMA_V3"]:
                reject(state, printRejectionReason, "LocalReadVectorWidthB < %u" %(state["MIInputPerThread"]))
            if state["LocalReadVectorWidthB"] > state["MIInputPerThread"] and not state["TransposeLDS"]:
              reject(state, printRejectionReason, "LocalReadVectorWidthB require Transpose LDS")

          if autoLRVWB:
            if state["LocalReadVectorWidthB"] // state["MIInputPerThreadB"] > 1:
              if (state["DepthU"] // state["MatrixInstK"] <= state["LocalReadVectorWidthB"] // state["MIInputPerThreadB"]):
                # if only have 1 iteration with wider local read, reduce LRVW to have better scheduling (at least 2 iterations)
                state["LocalReadVectorWidthB"] //= 2
            # See the HalfPLR A-side restriction above.
            if state["_HalfPLR"] & 0x02:
              state["LocalReadVectorWidthB"] = min(
                state["LocalReadVectorWidthB"], state["MIInputPerThreadB"])

          if autoLRVWA or autoLRVWB:
            wlrA = max(state["LocalReadVectorWidthA"] // state["MIInputPerThread"], 1)
            wlrB = max(state["LocalReadVectorWidthB"] // state["MIInputPerThread"], 1)
            if (wlrA > 1) or (wlrB > 1):
              padA, padB, padM, padMXSA, padMXSB = calcLdsPad(isaInfoMap)
              ldsBlockSizePerPadA = calcLdsBlockSizePerPad("A", state["LocalReadVectorWidthA"])
              ldsBlockSizePerPadB = calcLdsBlockSizePerPad("B", state["LocalReadVectorWidthB"])
              ldsBlockSizePerPadMXSA = calcLdsBlockSizePerPad("MXSA", state["LocalReadVectorWidthMXS"]) if state["ProblemType"]["MXBlockA"] else 0
              ldsBlockSizePerPadMXSB = calcLdsBlockSizePerPad("MXSB", state["LocalReadVectorWidthMXS"]) if state["ProblemType"]["MXBlockB"] else 0
              ldsBlockSizePerPadMetadata = calcLdsBlockSizePerPad("Metadata", 0)
              ldsBlockSizePerPadA = 0 if padA == 0 else ldsBlockSizePerPadA
              ldsBlockSizePerPadB = 0 if padB == 0 else ldsBlockSizePerPadB
              ldsBlockSizePerPadMXSA = 0 if padMXSA == 0 else ldsBlockSizePerPadMXSA
              ldsBlockSizePerPadMXSB = 0 if padMXSB == 0 else ldsBlockSizePerPadMXSB
              ldsBlockSizePerPadMetadata = 0 if padM == 0 else ldsBlockSizePerPadMetadata
              checkLdsBlockSizePerPadForTDM(ldsBlockSizePerPadA, ldsBlockSizePerPadB, ldsBlockSizePerPadMXSA, ldsBlockSizePerPadMXSB, ldsBlockSizePerPadMetadata)
              (ldsNumBytesA, ldsNumBytesAlignedA) = calcLdsNumBytesAB("A", padA, ldsBlockSizePerPadA)
              (ldsNumBytesB, ldsNumBytesAlignedB) = calcLdsNumBytesAB("B", padB, ldsBlockSizePerPadB)
              (ldsNumBytesMXSA, ldsNumBytesAlignedMXSA) = calcLdsNumBytesAB("MXSA", padMXSA, ldsBlockSizePerPadMXSA) if state["ProblemType"]["MXBlockA"] else (0, 0)
              (ldsNumBytesMXSB, ldsNumBytesAlignedMXSB) = calcLdsNumBytesAB("MXSB", padMXSB, ldsBlockSizePerPadMXSB) if state["ProblemType"]["MXBlockB"] else (0, 0)
              (ldsNumBytesMetadata, ldsNumBytesAlignedMetadata) = calcLdsNumBytesM()
              if (ldsNumBytesAlignedA + ldsNumBytesAlignedB) > state["MaxLDS"]:
                if wlrA > 1:
                  state["LocalReadVectorWidthA"] //= 2
                if wlrB > 1:
                  state["LocalReadVectorWidthB"] //= 2
            wlrA = max(state["LocalReadVectorWidthA"] // state["MIInputPerThreadA"], 1)
            wlrB = max(state["LocalReadVectorWidthB"] // state["MIInputPerThreadB"], 1)
            if wlrA > wlrB:
              state["LocalReadVectorWidthA"] = wlrB * state["MIInputPerThreadA"]
            if wlrA < wlrB:
              state["LocalReadVectorWidthB"] = wlrA * state["MIInputPerThreadB"]
          elif isaInfoMap[isa].asmCaps["HasWMMA_V3"]:
            lrBytesA = state["LocalReadVectorWidthA"] * state["ProblemType"]["MacDataTypeA"].numBytes()
            lrBytesB = state["LocalReadVectorWidthB"] * state["ProblemType"]["MacDataTypeB"].numBytes()
            if lrBytesA != lrBytesB:
              reject(state, printRejectionReason, f"gfx1250 requires LocalReadVectorWidthA/B to read the same bytes, actual: {lrBytesA:g}/{lrBytesB:g}")

          if state["ProblemType"]["Sparse"] == 1:
            state["LocalReadVectorWidthMetadata"] = state["LocalReadVectorWidthA"]
          elif state["ProblemType"]["Sparse"] == 2:
            state["LocalReadVectorWidthMetadata"] = state["LocalReadVectorWidthB"]

          if state["enableGLTrA"] or state["enableGLTrB"]:
            state["LocalReadVectorWidth"] = 8
            state["LocalReadVectorWidthA"] = 8
            state["LocalReadVectorWidthB"] = 8
        else:
          if state["UseDotInstruction"]:
            # dot2: LRVW should be equal to NumDotElements * InnerUnroll
            if state["LocalReadVectorWidth"] not in [-1, state["NumDotElements"] * state["InnerUnroll"]]:
              reject(state, printRejectionReason, "dot kernel requires LocalReadVectorWidth = NumDotElements(%u) * InnerUnroll(%u)" \
                % (state["NumDotElements"], state["InnerUnroll"]))
              return
            state["LocalReadVectorWidth"] = state["NumDotElements"] * state["InnerUnroll"]
            state["LocalReadVectorWidthA"] = state["NumDotElements"] * state["InnerUnroll"]
            state["LocalReadVectorWidthB"] = state["NumDotElements"] * state["InnerUnroll"]
          else: # mac
            if state["LocalReadVectorWidth"] == -1:
              state["LocalReadVectorWidth"] = state["VectorWidthA"]
            # With ScalarLoadB, B is never read from LDS: VectorWidthB only places the columns.
            if state["LocalReadVectorWidth"] != state["VectorWidthA"] or \
               (state["LocalReadVectorWidth"] != state["VectorWidthB"] and not state["ScalarLoadB"]):
              reject(state, printRejectionReason, "LocalReadVectorWidth must equal VectorWidthA/B for MAC kernels")
            if state["LocalReadVectorWidthA"] == -1:
              state["LocalReadVectorWidthA"] = state["VectorWidthA"]
            if state["LocalReadVectorWidthB"] == -1:
              state["LocalReadVectorWidthB"] = state["VectorWidthB"]


      def calLRVWFor950MX():
        # Determine if we need to infer LRVW. Returns True if,
        #   - state["LocalReadVectorWidth{tc}"] is -1, and,
        #   - state["ProblemType"]["MacDataType{tc}"] is not 6-bit float
        # If the LRVW is set by the user, validate the configuration and rejects if,
        #   - state["LocalReadVectorWidth{tc}"] * state["ProblemType"]["MacDataType{tc}"].numRegisters() < 1 if not sparse
        #   - state["LocalReadVectorWidth{tc}"] // 2 * state["ProblemType"]["MacDataType{tc}"].numRegisters() < 1 is sparse
        #   - state["LocalReadVectorWidth{tc}"] > state["MIInputPerThread"] and LDS is not transposed 
        def isAutoLRVW(tc) -> bool:
          autoLRVW = False
          if state[f"LocalReadVectorWidth{tc}"] != -1:
            tmplrvw = (state[f"LocalReadVectorWidth{tc}"] // 2) if state["ProblemType"]["Sparse"] else state[f"LocalReadVectorWidth{tc}"]
            if tmplrvw * state["ProblemType"][f"MacDataType{tc}"].numRegisters() < 1:
              reject(state, "LocalReadVectorWidth * dataRegister < 1")
            if state[f"LocalReadVectorWidth{tc}"] > state["MIInputPerThread"] and not state["TransposeLDS"]:
              reject(state, "LocalReadVectorWidth require Transpose LDS")
          else:
            if state["ProblemType"][f"MacDataType{tc}"].is6bitFloat():
              state[f"LocalReadVectorWidth{tc}"] = 32 if state[f"UnrollMajorLDS{tc}"] else 16
            else:
              autoLRVW = True
              if state["TransposeLDS"] and (not state[f"DirectToLds{tc}"]):
                state[f"LocalReadVectorWidth{tc}"] = int(16 // state["ProblemType"][f"MacDataType{tc}"].numBytes())
              else:
                if state["ProblemType"]["Sparse"] and state["MIInputPerThread"] * state["ProblemType"][f"MacDataType{tc}"].numBytes() > 16:
                  state[f"LocalReadVectorWidth{tc}"] = int(16 // state["ProblemType"][f"MacDataType{tc}"].numBytes())
                else:
                  state[f"LocalReadVectorWidth{tc}"] = state["MIInputPerThread"]
              if state[f"LocalReadVectorWidth{tc}"] // state["MIInputPerThread"] > 1:
                if (state["DepthU"] // state["MatrixInstK"] <= state[f"LocalReadVectorWidth{tc}"] // state["MIInputPerThread"]):
                  # if only have 1 iteration with wider local read, reduce LRVW to have better scheduling (at least 2 iterations)
                  state[f"LocalReadVectorWidth{tc}"] //= 2
          return autoLRVW

        if state["EnableMatrixInstruction"]:
          autoLRVWA = isAutoLRVW("A")
          autoLRVWB = isAutoLRVW("B")
          if autoLRVWA or autoLRVWB:
            wlrA = max(state["LocalReadVectorWidthA"] // state["MIInputPerThread"], 1)
            wlrB = max(state["LocalReadVectorWidthB"] // state["MIInputPerThread"], 1)

            if (wlrA > 1) or (wlrB > 1):
              padA, padB, padM = calcLdsPad(state["LocalReadVectorWidth"], isaInfoMap)
              ldsBlockSizePerPadA, ldsBlockSizePerPadB = calcLdsBlockSizePerPad(state["LocalReadVectorWidth"])
              ldsNumBytesA, ldsNumBytesAlignedA, ldsNumBytesB, ldsNumBytesAlignedB, ldsNumBytesMetadata, ldsNumBytesAlignedMetadata, \
              ldsNumBytesMXSA, ldsNumBytesAlignedMXSA, ldsNumBytesMXSB, ldsNumBytesAlignedMXSB \
                = calcLdsNumBytes(padA, ldsBlockSizePerPadA, padB, ldsBlockSizePerPadB)
              ldsNumBytes = ldsNumBytesAlignedA + ldsNumBytesAlignedB + \
                            ldsNumBytesAlignedMXSA + ldsNumBytesAlignedMXSB + \
                            ldsNumBytesAlignedMetadata 
              if ldsNumBytes > state["MaxLDS"]:
                if wlrA > 1:
                  state["LocalReadVectorWidthA"] //= 2
                if wlrB > 1:
                  state["LocalReadVectorWidthB"] //= 2

            wlrA = max(state["LocalReadVectorWidthA"] // state["MIInputPerThreadA"], 1)
            wlrB = max(state["LocalReadVectorWidthB"] // state["MIInputPerThreadB"], 1)
            if wlrA > wlrB:
              state["LocalReadVectorWidthA"] = wlrB * state["MIInputPerThreadA"]
            if wlrA < wlrB:
              state["LocalReadVectorWidthB"] = wlrA * state["MIInputPerThreadB"]

          if state["ProblemType"]["Sparse"] == 1:
            state["LocalReadVectorWidthMetadata"] = state["LocalReadVectorWidthA"]
          elif state["ProblemType"]["Sparse"] == 2:
            state["LocalReadVectorWidthMetadata"] = state["LocalReadVectorWidthB"]

          if state["ProblemType"]["MXBlockA"]:
            state["LocalReadVectorWidthMXSA"] = 1 # TODO: check if need to fomulization
          if state["ProblemType"]["MXBlockB"]:
            state["LocalReadVectorWidthMXSB"] = 1 # TODO: check if need to fomulization
        else:
          reject(state, printRejectionReason, "expecting MFMA for MX datatypes")
          return

      # Default LocalReadVectorWidth
      if isaInfoMap[isa].archCaps["UsesMxBlockLrvwCalc"] and (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]):
        calLRVWFor950MX()
      else:
        calLRVW()

      if not _validateMXBlock128Arch(state, isaInfoMap[isa].asmCaps, printRejectionReason):
        return

      if not _validateMXLocalReadWidth(
          state, isaInfoMap[isa].asmCaps, printRejectionReason):
        return

      if not _validateMXFreePhase(state, printRejectionReason):
        return

      # An explicitly wide local read cannot be reduced by the auto-width
      # derivation above. Reject it before getHalfPLRValuStr indexes beyond the
      # two active rotating groups. MIInputPerThread* is only derived for
      # matrix instruction kernels.
      if state["EnableMatrixInstruction"]:
        for tc in ("A", "B"):
          lrvw = state[f"LocalReadVectorWidth{tc}"]
          miInput = state[f"MIInputPerThread{tc}"]
          if state[f"HalfPLR{tc}"] and lrvw > miInput:
            reject(state, printRejectionReason,
                   f"HalfPLR{tc} does not support coalesced local reads "
                   f"(LocalReadVectorWidth{tc}={lrvw} > MIInputPerThread{tc}={miInput})")
            return

      def calcOptGRVW(lrvw: int, unrollMajorLDS: bool, datatype: DataType) -> int:
        # with UnrollMajorLDS, GRVW need to less or equal than LRVW to have conflict free LDS read with padding.
        optGRVW = lrvw if unrollMajorLDS else 4 / datatype.numRegisters()
        if optGRVW * datatype.numBytes() > 16 and not(isaInfoMap[isa].asmCaps["HasWMMA_f8f6f4"] and datatype.numBytes() == 0.75):
          optGRVW = int(16 // datatype.numBytes())
        return optGRVW

      genGRVWA = False
      genGRVWB = False
      # gfx1250 TDM swizzle (SwizzleTensor{A,B} + TDM + WMMA_V3): the operand is pre-swizzled in
      # global memory and DMA'd to LDS by TDM, then read compactly by ds_load_b128. It uses the
      # normal (non-swizzle) GRVW/read derivation and does NOT require DirectToVgpr, so it is
      # excluded from the DTV-swizzle special width, consistency reject, and DTV gate below. The
      # gfx942 DTV swizzle path (no TDM) is unaffected.
      hasWmmaV3     = isaInfoMap[isa].asmCaps["HasWMMA_V3"]
      swizzleAIsTDM = state["ProblemType"]["SwizzleTensorA"] and bool(state["TDMInst"] & 0x01) and hasWmmaV3
      swizzleBIsTDM = state["ProblemType"]["SwizzleTensorB"] and bool(state["TDMInst"] & 0x02) and hasWmmaV3
      # The swizzled-TDM read packs one 16-byte ds_load_b128 per lane-half (innerK = 16 / bpe), and the
      # host swizzle and kernel geometry are built and validated for F4 (as packed bytes) and 1-/2-byte
      # elements (F8/BF8, I8, F16, BF16). F6 (0.75B) does not fit the 16-byte K block.
      for tc, swizzleTcIsTDM in (("A", swizzleAIsTDM), ("B", swizzleBIsTDM)):
        if swizzleTcIsTDM and not state.get("UseSubtileImpl"):
          bpeTc = state["ProblemType"][f"DataType{tc}"].numBytes()
          if bpeTc not in (0.5, 1, 2):
            reject(state, printRejectionReason, f"SwizzleTensor{tc} with TDM supports F4 and 1-/2-byte data types only (got {bpeTc} bytes)")
            return
          # The host swizzle (client DataInitialization and the hipBLASLt user layout) blocks 16 free-dim rows
          # per nO tile. A taller WMMA operand (32x16x128 = two stacked 16x16x128: MatrixInstM for A,
          # MatrixInstN for B, which SourceSwap makes the 32-row one) reads two consecutive nO tiles. The
          # stacked read is implemented without LDSSegmentInterleave (see segment_interleave).
          miRows = state["MatrixInstM"] if tc == "A" else state["MatrixInstN"]
          if miRows not in (SWIZZLE_BLOCK_ROWS, 2 * SWIZZLE_BLOCK_ROWS):
            reject(state, printRejectionReason, f"SwizzleTensor{tc} with TDM requires a {SWIZZLE_BLOCK_ROWS}- or {2 * SWIZZLE_BLOCK_ROWS}-row WMMA {'M' if tc == 'A' else 'N'} (got {miRows})")
            return
          # StreamK starts a workgroup mid-tile in K at StreamKLocalStart * GlobalReadIncs; the swizzled-TDM
          # GlobalReadIncs already carry the MI-row factor (GSU.graIncrements), so no extra scaling is needed.
          # The swizzled read and host swizzle assume both operands are K-major (TN). Other layouts are
          # also caught by the generic TDM TileMajor rule today; reject here so that does not stay implicit.
          if not (state["ProblemType"]["TransposeA"] and not state["ProblemType"]["TransposeB"]):
            reject(state, printRejectionReason, f"SwizzleTensor{tc} with TDM supports TN only")
            return
          # LocalSplitU splits K across wave groups; the swizzled per-wave LDS read offsets do not
          # account for it (validates wrong, while the same non-swizzled kernel passes).
          if state["LocalSplitU"] > 1:
            reject(state, printRejectionReason, f"SwizzleTensor{tc} with TDM does not support LocalSplitU>1 (got {state['LocalSplitU']})")
            return
          # Sparse metadata/compressed-K handling is not threaded through the swizzled layout
          # (validates wrong, while the same non-swizzled kernel passes).
          if state["ProblemType"]["Sparse"]:
            reject(state, printRejectionReason, f"SwizzleTensor{tc} with TDM does not support Sparse")
            return
      # Default GlobalReadVectorWidthA
      if state["EnableMatrixInstruction"]:
        if state["GlobalReadVectorWidthA"] < 0:
          genGRVWA = True
          if state["GlobalReadVectorWidthA"] == -2:
            if state["MatrixInstBM"] == 1 and state["MIWaveTile"][0] == 1 and state["MIWaveGroup"][0] == 1 and state["ProblemType"]["TLUA"]:
              state["GlobalReadVectorWidthA"] = 1
            else:
              reject(state, printRejectionReason, "GRVWA=-2 is set for skinny MT")
          elif state["GlobalReadVectorWidthA"] == -1:
            if state["ProblemType"]["SwizzleTensorA"] and not swizzleAIsTDM:
              state["GlobalReadVectorWidthA"] = swizzleGeometry(state, "A")["laneSize"]
            elif state["ProblemType"]["DataTypeA"].is6bitFloat():
              state["GlobalReadVectorWidthA"] = 32	  
            elif state["enableGLTrA"]:
              state["GlobalReadVectorWidthA"] = 8
            else:
              optGRVW = calcOptGRVW(state["LocalReadVectorWidthA"], state["UnrollMajorLDSA"], state["ProblemType"]["DataTypeA"])
              curGRVW = 1
              state["GlobalReadVectorWidthA"] = int(curGRVW)
              while (curGRVW <= optGRVW):
                if (state["MacroTile0"]*state["_DepthUA"]//state["NumThreads"]) % curGRVW == 0:
                  state["GlobalReadVectorWidthA"] = int(curGRVW)
                curGRVW *= 2
        if state["ProblemType"]["MXBlockA"]:
          state["GlobalReadVectorWidthMXSA"] = max(state["MacroTile0"] * state["_DepthUMXSA"] // state["NumThreads"], 1)
          # workaround for DTL
          # use 32bit load for DTL if GlobalReadVectorWidthMXS is 8
          if state["DirectToLdsMXSA"] and state["GlobalReadVectorWidthMXSA"] == 8:
            state["GlobalReadVectorWidthMXSA"] = 4
      else:
        # dot2
        if state["UseDotInstruction"]:
          coalescedA = state["MacroTile0"] if state["ProblemType"]["TLUA"] else state["DepthU"]
          elementPerThread = state["MacroTile0"] * state["DepthU"] // state["NumThreads"]
          if state["GlobalReadVectorWidthA"] == -1:
            for tmpGRVW in [8,4,2,1]:
              if coalescedA % tmpGRVW == 0 and elementPerThread % tmpGRVW == 0:
                state["GlobalReadVectorWidthA"] = tmpGRVW
                break
          if coalescedA % state["GlobalReadVectorWidthA"] != 0 or elementPerThread % state["GlobalReadVectorWidthA"] != 0:
            reject(state, "dot2: non-valid GRVWA")
            return
          # TODO: support edge shiftptr to release this constraint.
          if state["ProblemType"]["TLUA"]:
            state["AssertFree0ElementMultiple"] = max(state["AssertFree0ElementMultiple"], state["GlobalReadVectorWidthA"])

      # Default GlobalReadVectorWidthB
      if state["EnableMatrixInstruction"]:
        if state["GlobalReadVectorWidthB"] < 0:
          genGRVWB = True
          if state["GlobalReadVectorWidthB"] == -2:
            if state["MatrixInstBN"] == 1 and state["MIWaveTile"][1] == 1 and state["MIWaveGroup"][1] == 1 and state["ProblemType"]["TLUB"]:
              state["GlobalReadVectorWidthB"] = 1
            else:
              reject(state, printRejectionReason, "GRVWB=-2 is set for skinny MT")
          elif state["GlobalReadVectorWidthB"] == -1:
            if state["ProblemType"]["SwizzleTensorB"] and not swizzleBIsTDM:
              state["GlobalReadVectorWidthB"] = swizzleGeometry(state, "B")["laneSize"]
            elif state["ProblemType"]["DataTypeB"].is6bitFloat():
              state["GlobalReadVectorWidthB"] = 32
            elif state["enableGLTrB"]:
              state["GlobalReadVectorWidthB"] = 8
            else:
              optGRVW = calcOptGRVW(state["LocalReadVectorWidthB"], state["UnrollMajorLDSB"], state["ProblemType"]["DataTypeB"])
              curGRVW = 1
              state["GlobalReadVectorWidthB"] = int(curGRVW)
              while (curGRVW <= optGRVW):
                if (state["MacroTile1"]*state["_DepthUB"]//state["NumThreads"]) % curGRVW == 0:
                  state["GlobalReadVectorWidthB"] = int(curGRVW)
                curGRVW *= 2
        if state["ProblemType"]["MXBlockB"]:
          state["GlobalReadVectorWidthMXSB"] = max(state["MacroTile1"] * state["_DepthUMXSB"] // state["NumThreads"], 1)
          # workaround for DTL
          # use 32bit load for DTL if GlobalReadVectorWidthMXS is 8
          if state["DirectToLdsMXSB"] and state["GlobalReadVectorWidthMXSB"] == 8:
            state["GlobalReadVectorWidthMXSB"] = 4
      else:
        # dot2
        if state["UseDotInstruction"]:
          coalescedB = state["MacroTile1"] if state["ProblemType"]["TLUB"] else state["DepthU"]
          elementPerThread = state["MacroTile1"] * state["DepthU"] // state["NumThreads"]
          if state["GlobalReadVectorWidthB"] == -1:
            for tmpGRVW in [8,4,2,1]:
              if coalescedB % tmpGRVW == 0 and elementPerThread % tmpGRVW == 0:
                state["GlobalReadVectorWidthB"] = tmpGRVW
                break
          if coalescedB % state["GlobalReadVectorWidthB"] != 0 or elementPerThread % state["GlobalReadVectorWidthB"] != 0:
            reject(state, "dot2: non-valid GRVWB")
            return
          # TODO: support edge shiftptr to release this constraint.
          if state["ProblemType"]["TLUB"]:
            state["AssertFree1ElementMultiple"] = max(state["AssertFree1ElementMultiple"], state["GlobalReadVectorWidthB"])

      if state["EnableMatrixInstruction"]:
        if state["ProblemType"]["MXBlockA"]:
          state["GlobalReadVectorWidthMXSA"] = max(state["MacroTile0"] * state["_DepthUMXSA"] // state["NumThreads"], 1)
          if state["ProblemType"]["TLUMXSA"]:
            state["GlobalReadVectorWidthMXSA"] = min(state["GlobalReadVectorWidthMXSA"], state["MacroTile0"])
          else:
            state["GlobalReadVectorWidthMXSA"] = min(state["GlobalReadVectorWidthMXSA"], state["_DepthUMXSA"])
          state["GlobalReadVectorWidthMXSA"] = min(state["GlobalReadVectorWidthMXSA"], 16)
        if state["ProblemType"]["MXBlockB"]:
          state["GlobalReadVectorWidthMXSB"] = max(state["MacroTile1"] * state["_DepthUMXSB"] // state["NumThreads"], 1)
          if state["ProblemType"]["TLUMXSB"]:
            state["GlobalReadVectorWidthMXSB"] = min(state["GlobalReadVectorWidthMXSB"], state["MacroTile1"])
          else:
            state["GlobalReadVectorWidthMXSB"] = min(state["GlobalReadVectorWidthMXSB"], state["_DepthUMXSB"])
          state["GlobalReadVectorWidthMXSB"] = min(state["GlobalReadVectorWidthMXSB"], 16)

      # The DepthU ceiling belongs to the subtile pre-shuffled global read, whose K
      # step rides in the MUBUF immediate. The classic swizzle path builds its step
      # differently and ships above the ceiling -- gfx942 F8 swizzle-A logic carries
      # DepthU 1024 -- so only ask on the subtile path.
      subtileSwizzled = isSubtileSwizzledTensor(state)

      # One lane reads exactly one swizzle row per load, so GRVW is pinned to the lane size.
      for tc in ("A", "B",):
        swizzleTcIsTDM = swizzleAIsTDM if tc == "A" else swizzleBIsTDM
        if state["ProblemType"][f"SwizzleTensor{tc}"] and not swizzleTcIsTDM:
          if not state["EnableMatrixInstruction"]:
            reject(state, printRejectionReason, f"Tensor {tc} swizzling supports MI only")
            continue
          if subtileSwizzled:
            rowsPerBlock = state["MatrixInstM"] if tc == "A" else state["MatrixInstN"]
            maxDepthU = swizzleTensorMaxDepthU(rowsPerBlock, state["ProblemType"][f"DataType{tc}"].numBytes())
            if state["DepthU"] > maxDepthU:
              reject(state, printRejectionReason, f"SwizzleTensor{tc} doesn't support DepthU {state['DepthU']} > {maxDepthU}")
              continue
          laneSize = swizzleGeometry(state, tc)["laneSize"]
          GRVW_TC = state[f"GlobalReadVectorWidth{tc}"]
          if GRVW_TC != laneSize:
            reject(state, printRejectionReason, f"SwizzleTensor{tc} doesn't support GRVW{tc} ({GRVW_TC}) != swizzle lane size ({laneSize})")

      # The rejects below guard the gfx1250 swizzled-TDM path only. The gfx942 DirectToVgpr swizzle
      # path (no TDM) keeps the rules it had before the TDM path existed: a LibraryLogic carries
      # swizzle-A kernels with VectorWidthA > 1 there, which must stay valid, and its rejects do not
      # return early, so one derivation still reports every violated rule (characterization tests
      # pin that multiset). The TDM-only rejects return at once.
      if state["ProblemType"]["SwizzleTensorA"]:
        # The subtile path has its own layout rules; these guard the DTV and swizzled-TDM paths.
        if not state["UseSubtileImpl"]:
          # VW>1 swizzle-A hits the same VWA-way LDS bank conflict as swizzle-B with VWB>1 (mOStride =
          # MI_M*DepthU is a multiple of the 256B bank cycle). Break it the same way: a 16B pad per
          # mO-tile, deposited through TDM iterate-mode. VW==1 stays unpadded and byte-identical.
          bpeA = state["ProblemType"]["DataTypeA"].numBytes()                # 0.5 for F4 (packed bytes)
          mOStrideBytes = int(SWIZZLE_BLOCK_ROWS * state["_DepthUA"] * bpeA)  # per-mO LDS tile size
          if swizzleAIsTDM and state["VectorWidthA"] > 1:
            state["LdsBlockSizePerPadA"] = mOStrideBytes
            state["LdsPadA"] = int(16 / bpeA)                                  # 16B = 4-bank shift (ds_load b128 width), in elements
            assert state["LdsPadA"] * bpeA == 16, "swizzled-TDM A pad must be 16 bytes"
            if mOStrideBytes > TDM_PAD_INTERVAL_LIMIT:                         # pad_interval covers a smaller block
              state["_TDMIterateModeA"] = True
              state["TDMIterateMode"] = state["TDMIterateMode"] | 1            # kernel naming (bit0 = A)
          elif swizzleAIsTDM:
            # Swizzle reads from a contiguous, unpadded LDS layout at fixed offsets; any LDS pad shifts
            # the data out from under those offsets. And the swizzle builds its own TDM descriptor.
            # An automatic (-1) pad therefore resolves to none; only an explicit pad is rejected.
            for padParam in ("LdsPadA", "LdsBlockSizePerPadA"):
              if state[padParam] == -1:
                state[padParam] = 0
            if state["LdsPadA"] != 0 or state["LdsBlockSizePerPadA"] != 0:
              reject(state, printRejectionReason, f"SwizzleTensorA requires LdsPadA==0 and LdsBlockSizePerPadA==0 (got {state['LdsPadA']}, {state['LdsBlockSizePerPadA']})")
              return
            if state.get("_TDMIterateModeA", False):
              reject(state, printRejectionReason, "SwizzleTensorA is incompatible with TDMIterateMode (A); swizzle uses its own TDM descriptor")
              return
          # The subtile global-read emitter walks the swizzled A layout itself, so it
          # does not need A staged through DirectToVgpr the way the classic path does.
          # gfx1250 swizzled-TDM stages A through LDS via tensor_load_to_lds instead.
          if not state["DirectToVgprA"] and not swizzleAIsTDM:
            reject(state, printRejectionReason, f"Tensor A swizzling requires DirectToVgprA")
        if not state["ProblemType"]["TransposeA"]:
          reject(state, printRejectionReason, f"Tensor A swizzling supports TN or TT only")

      if state["ProblemType"]["SwizzleTensorB"]:
        # The subtile path has its own layout rules; these guard the DTV and swizzled-TDM paths.
        if not state["UseSubtileImpl"]:
          # VectorWidthB>1 is supported: _localReadSwizzledTDM + lraTileAssignmentSwizzledTDM decompose the
          # VW-strided N into (nO,nI) so the swizzled read produces the VW-interleaved register layout the
          # WMMA/acc expect (which also lets the MXSB scale loads widen via the tileSpan). VWB must still
          # divide MIWaveTile[1] (enforced by the generic VW checks).
          # VW>1 swizzle-B hits a VWB-way LDS bank conflict: nOStride = MI_N*DepthU is a multiple of
          # the 256B/64-bank cycle, so a lane crossing into nO+1 aliases the nO lanes' banks. Break it
          # with a 16B (4-bank) pad per nO-tile. The single-descriptor pad_interval field caps at a
          # 1024B block, too small for the 4096B nO-tile, so apply the pad via TDM iterate-mode, which
          # supplies it through the per-iteration LDS write stride (lds_inc = LdsBlockSizePerPad +
          # LdsPad*bpe) and works for any block size. VW==1 stays unpadded (already conflict-free) and
          # byte-identical to before. See initTDMDescriptor / _localReadSwizzledTDM for the read match.
          bpeB = state["ProblemType"]["DataTypeB"].numBytes()                # 0.5 for F4 (packed bytes)
          nOStrideBytes = int(SWIZZLE_BLOCK_ROWS * state["_DepthUB"] * bpeB)  # per-nO LDS tile size
          if swizzleBIsTDM and state["VectorWidthB"] > 1:
            state["LdsBlockSizePerPadB"] = nOStrideBytes
            state["LdsPadB"] = int(16 / bpeB)                                  # 16B = 4-bank shift (ds_load b128 width), in elements
            assert state["LdsPadB"] * bpeB == 16, "swizzled-TDM B pad must be 16 bytes"
            if nOStrideBytes > TDM_PAD_INTERVAL_LIMIT:                         # pad_interval covers a smaller block
              state["_TDMIterateModeB"] = True
              state["TDMIterateMode"] = state["TDMIterateMode"] | 2            # kernel naming (bit1 = B)
          elif swizzleBIsTDM:
            # Swizzle reads from a contiguous, unpadded LDS layout at fixed offsets; any LDS pad shifts
            # the data out from under those offsets. And the swizzle builds its own TDM descriptor.
            # An automatic (-1) pad therefore resolves to none; only an explicit pad is rejected.
            for padParam in ("LdsPadB", "LdsBlockSizePerPadB"):
              if state[padParam] == -1:
                state[padParam] = 0
            if state["LdsPadB"] != 0 or state["LdsBlockSizePerPadB"] != 0:
              reject(state, printRejectionReason, f"SwizzleTensorB requires LdsPadB==0 and LdsBlockSizePerPadB==0 (got {state['LdsPadB']}, {state['LdsBlockSizePerPadB']})")
              return
            if state.get("_TDMIterateModeB", False):
              reject(state, printRejectionReason, "SwizzleTensorB is incompatible with TDMIterateMode (B); swizzle uses its own TDM descriptor")
              return
          # The subtile global-read emitter walks the swizzled B layout itself, so it
          # does not need B staged through DirectToVgpr the way the classic path does.
          # gfx1250 swizzled-TDM stages B through LDS via tensor_load_to_lds instead.
          if not state["DirectToVgprB"] and not swizzleBIsTDM:
            reject(state, printRejectionReason, f"Tensor B swizzling requires DirectToVgprB")
        if state["ProblemType"]["TransposeB"]:
          reject(state, printRejectionReason, f"Tensor B swizzling supports TN or NN only")

        # TODO- NN fails validation due to DTVB + Tail-Loop is not working correctly
        if not (state["ProblemType"]["TransposeA"] and not state["ProblemType"]["TransposeB"]):
          reject(state, printRejectionReason, f"Tensor B swizzling supports TN only")

      # Force GRVW the same when UnrollLoopSwapGlobalReadOrder = 1.
      if genGRVWA and state["UnrollLoopSwapGlobalReadOrder"] == 1:
        state["GlobalReadVectorWidthA"] = min(state["GlobalReadVectorWidthA"], state["GlobalReadVectorWidthB"])
      if genGRVWB and state["UnrollLoopSwapGlobalReadOrder"] == 1:
        state["GlobalReadVectorWidthB"] = min(state["GlobalReadVectorWidthA"], state["GlobalReadVectorWidthB"])

      # reject - VW too big
      if (state["VectorWidthA"] * state["ProblemType"]["MacDataTypeA"].numBytes()) > 16:
        reject(state, printRejectionReason, "VWA * MacDataTypeA.numBytes() > 16")
      # With ScalarLoadB, B is not read with vector loads: VectorWidthB is a scalar load width.
      if (state["VectorWidthB"] * state["ProblemType"]["MacDataTypeB"].numBytes()) > 16 and not state["ScalarLoadB"]:
        reject(state, printRejectionReason, "VWB * MacDataTypeB.numBytes() > 16")

      # reject - GRVW too big
      if (state["GlobalReadVectorWidthA"] * state["ProblemType"]["DataTypeA"].numBytes()) > 24:
        reject(state, printRejectionReason, "GRVWA * DataTypeA.numBytes() > 24")
      if (state["GlobalReadVectorWidthB"] * state["ProblemType"]["DataTypeB"].numBytes()) > 24:
        reject(state, printRejectionReason, "GRVWB * DataTypeB.numBytes() > 24")

      disableGNLC = False # Set to true to disable GNLC if needed
      if state["UseSgprForGRO"] == 1:
        disableGNLC = True
      isMixedPrec = (state["ProblemType"]["DataTypeA"].numBytes() != state["ProblemType"]["DataTypeB"].numBytes())
      if state["DirectToLds"] and state["LocalSplitU"] == 1 \
         and not isMixedPrec and not state["ProblemType"]["Sparse"] \
         and state["MatrixInstB"] == 1 \
         and not disableGNLC:

        for tc in ['A', 'B']:
          if state["DirectToLds%s"%tc]:
            # Check if we are requesting b64 loads for A/B - these are not compatible with DTL
            grwidth = state["GlobalReadVectorWidth%s"%tc] * state["ProblemType"]["DataType%s"%tc].numBytes()
            # Check that GR layout is the same as LDS layout for A/B
            sameLayout = state["ProblemType"]["TLU%s"%tc] != state["UnrollMajorLDS%s"%tc]
            state["UseGeneralizedNLCOne%s"%tc] = grwidth != 8 and sameLayout \
              and state["WaveSeparateGlobalRead%s"%tc] == 0 and not state["DirectToVgpr%s"%tc]
            # workaround: disable UseGeneralizedNLCOne for MXBlock (TODO: enable it for MXBlock)
            if state["ProblemType"]["MXBlock%s"%tc]:
              state["UseGeneralizedNLCOne%s"%tc] = False
          else:
            state["UseGeneralizedNLCOne%s"%tc] = False
        state["UseGeneralizedNLCOneMetadata"] = False
        state["_UseSgprForGRO"] = 0
      else:
        state["UseGeneralizedNLCOneA"] = False
        state["UseGeneralizedNLCOneB"] = False
        state["UseGeneralizedNLCOneMetadata"] = False

      ########################################
      # Search DepthU
      # Inputs:
      #  - depthU, userDepthU, state["LocalSplitU"], state["InnerUnroll"], state["MacroTile0/1"], state["GlobalReadVectorWidth"]
      #  - state["MatrixInstK"], ...
      # Outputs:
      #  - totalVectorsCoalescedA, totalVectorsCoalescedB, totalElementsPerpA, totalElementsPerpB, state["DepthU"]
      #######################################
      while True: # exit criteria at end
        validDepthU = True

        # handle global read vector width A
        if state["ProblemType"]["TLUA"]: # NT/NN
          totalElementsCoalescedA = state["MacroTileA"]
          totalElementsPerpA = state["_DepthUA"]
          if state["DirectToVgprA"]:
            totalElementsCoalescedA *= state["MIWaveGroup"][1]
        else: # TN/TT
          totalElementsCoalescedA = state["_DepthUA"]
          totalElementsPerpA = state["MacroTileA"]
          if state["DirectToVgprA"]:
            totalElementsPerpA *= state["MIWaveGroup"][1]

        if state["GlobalReadVectorWidthA"] > totalElementsCoalescedA:
          reject(state, printRejectionReason, f"GRVWA({state['GlobalReadVectorWidthA']}) > Coaleased({totalElementsCoalescedA})")

        totalElementsA = totalElementsCoalescedA * totalElementsPerpA

        tva = totalElementsA // state["GlobalReadVectorWidthA"]
        if not Solution.setGlobalReadVectorWidth(state, "A", tva, state["GlobalReadVectorWidthA"], printRejectionReason):
          validDepthU = False

        if state["EnableMatrixInstruction"] and state["GlobalReadVectorWidthA"]:
          partialA = state["ProblemType"]["TLUA"] and (state["AssertFree0ElementMultiple"] % state["GlobalReadVectorWidthA"] != 0)
          if partialA and not state["UseGeneralizedNLCOneA"]:
            limitBytes = 24 if state["ProblemType"]["DataType"].is6bitFloat else 16
            glvwAlimit = int(limitBytes / state["ProblemType"]["MacDataTypeA"].numBytes())
            if state["SourceSwap"]:
              matrixInstM = (state["MatrixInstM"] * state["MatrixInstBM"]) if (state["MatrixInstM"] == 4) else state["MatrixInstM"]
              glvwAlimit = matrixInstM * state["VectorWidthA"]
            else:
              matrixInstN = (state["MatrixInstN"] * state["MatrixInstBN"]) if (state["MatrixInstN"] == 4) else state["MatrixInstN"]
              glvwAlimit  = state["MIOutputVectorWidth"] * (state["WavefrontSize"] // matrixInstN)
            if state["ProblemType"]["MacDataTypeA"].numRegisters() == 0.25:
              glvwAlimit = max(glvwAlimit, 4)

            # reduce GLVA if GLVA larger than MIOVW
            if state["GlobalReadVectorWidthA"] > glvwAlimit:
              tva = totalElementsA // glvwAlimit
              if not Solution.setGlobalReadVectorWidth(state, "A", tva, glvwAlimit, printRejectionReason):
                validDepthU = False

        GlobalReadVectorWidthA = state["GlobalReadVectorWidthA"]
        totalVectorsCoalescedA = totalElementsCoalescedA // GlobalReadVectorWidthA

        # handle global read vector width MXSA
        if state["ProblemType"]["MXBlockA"] and not state["UseSubtileImpl"]:
          if state["ProblemType"]["TLUMXSA"]: # NT/NN
            totalElementsCoalescedMXSA = state["MacroTileMXSA"]
            totalElementsPerpMXSA = state["_DepthUMXSA"]
            if state["DirectToVgprMXSA"]:
              totalElementsCoalescedMXSA *= state["MIWaveGroup"][1]
          else: # TN/TT
            totalElementsCoalescedMXSA = state["_DepthUMXSA"]
            totalElementsPerpMXSA = state["MacroTileMXSA"]
            if state["DirectToVgprMXSA"]:
              totalElementsPerpMXSA *= state["MIWaveGroup"][1]

          totalElementsMXSA = totalElementsCoalescedMXSA * totalElementsPerpMXSA

          tvmxsa = totalElementsMXSA // state["GlobalReadVectorWidthMXSA"]
          if not Solution.setGlobalReadVectorWidth(state, "MXSA", tvmxsa, state["GlobalReadVectorWidthMXSA"], printRejectionReason):
            validDepthU = False

          GlobalReadVectorWidthMXSA = state["GlobalReadVectorWidthMXSA"]
          totalVectorsCoalescedMXSA = totalElementsCoalescedMXSA // GlobalReadVectorWidthMXSA

        # handle global read vector width B
        if state["ProblemType"]["TLUB"]: # NT/TT
          totalElementsCoalescedB = state["MacroTileB"]
          totalElementsPerpB = depthUB
          if state["DirectToVgprB"]:
            totalElementsCoalescedB *= state["MIWaveGroup"][0]
        else: # TN/NN
          totalElementsCoalescedB = depthUB
          totalElementsPerpB = state["MacroTileB"]
          if state["DirectToVgprB"]:
            totalElementsPerpB *= state["MIWaveGroup"][0]

        if state["GlobalReadVectorWidthB"] > totalElementsCoalescedB:
          reject(state, printRejectionReason, f"GRVWB({state['GlobalReadVectorWidthB']}) > Coaleased({totalElementsCoalescedB})")

        totalElementsB = totalElementsCoalescedB * totalElementsPerpB

        # handle global read vector width M
        if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
          if state["ProblemType"]["TLUMetadata"]:
            totalElementsCoalescedM = state["MacroTileMetadata"]
            totalElementsPerpM = depthUM
          else:
            totalElementsCoalescedM = depthUM
            totalElementsPerpM = state["MacroTileMetadata"]
          totalElementsM = totalElementsCoalescedM * totalElementsPerpM

        tvb = totalElementsB // state["GlobalReadVectorWidthB"]
        if not Solution.setGlobalReadVectorWidth(state, "B", tvb, state["GlobalReadVectorWidthB"], printRejectionReason):
          validDepthU = False

        if state["EnableMatrixInstruction"] and state["GlobalReadVectorWidthB"]:
          partialB = state["ProblemType"]["TLUB"] and (state["AssertFree1ElementMultiple"] % state["GlobalReadVectorWidthB"] != 0)
          if partialB and not state["UseGeneralizedNLCOneB"]:
            limitBytes = 24 if state["ProblemType"]["DataType"].is6bitFloat else 16
            glvwBlimit = int(limitBytes / state["ProblemType"]["MacDataTypeB"].numBytes())
            if state["SourceSwap"]:
              matrixInstM = (state["MatrixInstM"] * state["MatrixInstBM"]) if (state["MatrixInstM"] == 4) else state["MatrixInstM"]
              glvwBlimit  = state["MIOutputVectorWidth"] * (state["WavefrontSize"] // matrixInstM)
            else:  # use origin shiftptr for B
              matrixInstN = (state["MatrixInstN"] * state["MatrixInstBN"]) if (state["MatrixInstN"] == 4) else state["MatrixInstN"]
              glvwBlimit = matrixInstN * state["VectorWidthB"]
            if state["ProblemType"]["MacDataTypeB"].numRegisters() == 0.25:
              glvwBlimit = max(glvwBlimit, 4)

            # reduce GLVB if GLVB larger than MIOVW
            if state["GlobalReadVectorWidthB"] > glvwBlimit:
              tvb = totalElementsB // glvwBlimit
              if not Solution.setGlobalReadVectorWidth(state, "B", tvb, glvwBlimit, printRejectionReason):
                validDepthU = False

        GlobalReadVectorWidthB = state["GlobalReadVectorWidthB"]
        totalVectorsCoalescedB = totalElementsCoalescedB // GlobalReadVectorWidthB

        # handle global read vector width MXSB
        if state["ProblemType"]["MXBlockB"] and not state["UseSubtileImpl"]:
          if state["ProblemType"]["TLUMXSB"]: # NT/NN
            totalElementsCoalescedMXSB = state["MacroTileMXSB"]
            totalElementsPerpMXSB = state["_DepthUMXSB"]
            if state["DirectToVgprMXSB"]:
              totalElementsCoalescedMXSB *= state["MIWaveGroup"][1]
          else: # TN/TT
            totalElementsCoalescedMXSB = state["_DepthUMXSB"]
            totalElementsPerpMXSB = state["MacroTileMXSB"]
            if state["DirectToVgprMXSB"]:
              totalElementsPerpMXSB *= state["MIWaveGroup"][1]

          totalElementsMXSB = totalElementsCoalescedMXSB * totalElementsPerpMXSB

          tvmxsa = totalElementsMXSB // state["GlobalReadVectorWidthMXSB"]
          if not Solution.setGlobalReadVectorWidth(state, "MXSB", tvmxsa, state["GlobalReadVectorWidthMXSB"], printRejectionReason):
            validDepthU = False

          GlobalReadVectorWidthMXSB = state["GlobalReadVectorWidthMXSB"]
          totalVectorsCoalescedMXSB = totalElementsCoalescedMXSB // GlobalReadVectorWidthMXSB

         # handle global read vector width Metadata
        if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
          grvw = 1
          vw = 1
          if state["ProblemType"]["Sparse"] == 2:
            grvw = math.ceil(state["GlobalReadVectorWidthB"] / 4)
            vw = math.ceil(state["VectorWidthB"] / 4)
            if state["GlobalReadVectorWidthB"] % 4 != 0:
              reject(state, printRejectionReason, "Sparse B requires GRVWB %% 4 == 0, current GRVWB is %u"%state["GlobalReadVectorWidthB"])
              break
          else:
            grvw = math.ceil(state["GlobalReadVectorWidthA"] / 4)
            vw = math.ceil(state["VectorWidthA"] / 4)
            if state["GlobalReadVectorWidthA"] % 4 != 0:
              reject(state, printRejectionReason, "Sparse A requires GRVWA %% 4 == 0, current GRVWA is %u"%state["GlobalReadVectorWidthA"])
              break

          tvm = totalElementsM // grvw

          if tuning and (not Solution.setGlobalReadVectorWidth(state, "Metadata", tvm, grvw, printRejectionReason)):
            validDepthU = False

          if state["EnableMatrixInstruction"] and state["GlobalReadVectorWidthMetadata"]:
            partialM = True
            if state["ProblemType"]["Sparse"] == 2:
              partialM = state["ProblemType"]["TLUMetadata"] and (state["AssertFree1ElementMultiple"] % state["GlobalReadVectorWidthB"] != 0)
            else:
              partialM = state["ProblemType"]["TLUMetadata"] and (state["AssertFree0ElementMultiple"] % state["GlobalReadVectorWidthA"] != 0)

            if partialM:
              glvwMlimit = 16
              if state["SourceSwap"]:
                matrixInstM = (state["MatrixInstM"] * state["MatrixInstBM"]) if (state["MatrixInstM"] == 4) else state["MatrixInstM"]
                glvwMlimit = matrixInstM * vw
              else:
                if state["ProblemType"]["Sparse"] == 1:
                  matrixInstN = (state["MatrixInstN"] * state["MatrixInstBN"]) if (state["MatrixInstN"] == 4) else state["MatrixInstN"]
                  glvwMlimit  = state["MIOutputVectorWidth"] * (state["WavefrontSize"] // matrixInstN)

              # reduce GLVMetadata if GLVMetadata larger than MIOVW
              if tuning and (state["GlobalReadVectorWidthMetadata"] > glvwMlimit):
                tvm = totalElementsM // glvwMlimit
                if not Solution.setGlobalReadVectorWidth(state, "Metadata", tvm, glvwMlimit, printRejectionReason):
                  validDepthU = False

        if validDepthU and state["KernelLanguage"] == "Assembly":
          if isaInfoMap[state["ISA"]].archCaps["HasEccHalf"]:
            if state["ProblemType"]["DataType"].numRegisters() == 0.5 and (not state["ProblemType"]["HighPrecisionAccumulate"]) \
               and (not state["ProblemType"]["DataTypeA"].isSingle()) and (not state["ProblemType"]["DataTypeB"].isSingle()):
                if state["GlobalReadVectorWidthA"] == 1 or state["GlobalReadVectorWidthB"] == 1:
                  reject(state, printRejectionReason, "HalfEcc requires HPA if glvw = 1")
                  break

        if state["ProblemType"]["Sparse"] and state["DirectToVgprSparseMetadata"]:
          if state["VectorWidthA"] > 1 or state["VectorWidthB"] > 1 :
            reject(state, printRejectionReason, "Not implement DTVSM with VW>1")
            break

        extraComment = ""
        if validDepthU:
          if not state["ProblemType"]["TLUA"]:
            if depthUA < state["GlobalReadVectorWidthA"]:
              validDepthU = False

          if not state["ProblemType"]["TLUB"]:
            if depthUB < state["GlobalReadVectorWidthB"]:
              validDepthU = False

          if state["ProblemType"]["Sparse"] and (not state["DirectToVgprSparseMetadata"]):
            if not state["ProblemType"]["TLUMetadata"]:
              if depthUM < state["GlobalReadVectorWidthMetadata"]:
                validDepthU = False

          # swizzle
          if state["LocalSplitU"] > 1:
            if state["ProblemType"]["SwizzleTensorA"]:
              if depthUA < swizzleGeometry(state, "A")["swizzleK"] * state["LocalSplitU"]:
                validDepthU = False
                extraComment = ": DepthU(%u) < Min-DU for swizzleA + LSU(%u)"%(depthUA, state["LocalSplitU"])

            if state["ProblemType"]["SwizzleTensorB"]:
              if depthUB < swizzleGeometry(state, "B")["swizzleK"] * state["LocalSplitU"]:
                validDepthU = False
                extraComment = ": DepthU(%u) < Min-DU for swizzleB + LSU(%u)"%(depthUB, state["LocalSplitU"])

          # Subtile bypasses the 1024B pad_interval limit via iterate mode;
          # non-subtile TDM handles it earlier via _TDMIterateMode + VW halving.
        # this depthU is valid, done unless user wants to double (for TN)
        if validDepthU:
          state["DepthU"] = depthU
          break

        # this depthU not valid
        else:
          reject(state, printRejectionReason, "No valid DepthU found%s"%(extraComment))
          state["ValidDepthU"] = False
          break
      ########################################
      # end DepthU loop
      ########################################
      if state["Valid"]:
        break
      index[0] += 1
      if index[0] >= len(depthuList):
        break
    if not state["Valid"]:
      return
    assert(state["DepthU"]> 0)

    if state["_ScheduleIterAlg"] == 2:
      state["InnerUnroll"] = state["DepthU"] // state["MatrixInstK"]
      state["PrefetchLocalRead"] = 1
      #state["ExpandPointerSwap"] = 1 # EPS is adjusted in advance
      state["1LDSBuffer"] = 1
      print2("\nSet SIA=2, force PrefetchLocalRead=1, 1LDSBuffer=1")

    # Default GlobalStoreVectorWidth
    if state["StoreVectorWidth"] == -1:
      if state["SourceSwap"]:
        state["StoreVectorWidth"] = state["VectorWidthA"]
      else:
        if state["EnableMatrixInstruction"]:
          # Adjusting StoreVectorWidth for larger CGEMM register count
          if state["ProblemType"]["DestDataType"].isSingleComplex():
            state["StoreVectorWidth"] = 4 // state["ProblemType"]["DestDataType"].numRegisters()
          else:
            state["StoreVectorWidth"] = state["MIOutputVectorWidth"]
            if state["VectorWidthA"] * state["MIOutputVectorWidth"] <= 4 / state["ProblemType"]["DestDataType"].numRegisters():
              state["StoreVectorWidth"] = state["VectorWidthA"] * state["MIOutputVectorWidth"]
          # The classic LocalSplitU store hands each group a strided slice of
          # the output, so a thread's elements are not contiguous and the store
          # can only go one element at a time. The subtile path reduces to one
          # whole tile before storing (Subtile/SubtileLsu.emitLsuTileReduction)
          # and then takes the unsplit store, so it keeps the unsplit width.
          if state["LocalSplitU"] > 1 and not state["UseSubtileImpl"]:
            state["StoreVectorWidth"] = state["VectorWidthA"]
        else:
          state["StoreVectorWidth"] = state["VectorWidthA"]

    if state["GlobalSplitUAlgorithm"] == 'AtomicDest':
      # buffer_atomic_pk_add_bf16 has no single-element form, so a thread must
      # own its free0 elements in pairs. The divisibility check below turns an
      # incompatible VectorWidthA into a rejection.
      state["StoreVectorWidth"] = max(state["StoreVectorWidth"], 2)

    # On matrix-instruction kernels, a VectorWidth that is not a power of two
    # generates kernels that compute wrong results (seen on gfx1250 with 3, 5
    # and 6), and the store coordinate code multiplies by VectorWidthA with a
    # log2-based shift. The config validator still allows 3 and 6, and TDM
    # kernels whose LdsBlockSizePerPad is forced to 0 (F6/BF6) skip the pad
    # check that would otherwise reject them.
    if state["EnableMatrixInstruction"]:
      for tc in ("A", "B"):
        vw = state["VectorWidth%s" % tc]
        if vw < 1 or (vw & (vw - 1)) != 0:
          reject(state, printRejectionReason,
                 "VectorWidth%s %u is not a power of two" % (tc, vw))
          return

    # The epilogue load/store encoders and the halved edge-store widths in
    # NotLocalFullTileElements only handle power-of-two vector widths.
    svw = state["StoreVectorWidth"]
    if svw < 1 or (svw & (svw - 1)) != 0:
      reject(state, printRejectionReason,
             "StoreVectorWidth %u is not a power of two (VectorWidthA=%u)"
             % (svw, state["VectorWidthA"]))
      return

    if state.get("_WaveTileContiguousA") and state["EnableMatrixInstruction"]:
      nativeStoreWidth = state["VectorWidthA"] * (1 if state["SourceSwap"] else state["MIOutputVectorWidth"])
      if state["StoreVectorWidth"] > nativeStoreWidth:
        reject(state, printRejectionReason,
               "_WaveTileContiguousA requires StoreVectorWidth <= %u for direct stores; requested %u"
               % (nativeStoreWidth, state["StoreVectorWidth"]))
        return

    if state["EnableMatrixInstruction"] and not state["UseSubtileImpl"]:
      if state["SourceSwap"]:
        if ((state["VectorWidthA"] % state["StoreVectorWidth"]) != 0):
          reject(state, printRejectionReason, "MFMA SourceSwap mode doesn't support vwA(%u) with svw(%u)" % (state["VectorWidthA"], state["StoreVectorWidth"]))
          return
      else:
        if (((state["VectorWidthA"] * state["MIOutputVectorWidth"]) % state["StoreVectorWidth"]) != 0):
          reject(state, printRejectionReason, "MFMA non-SourceSwap mode doesn't support miovw(%u) with svw(%u)" % (state["VectorWidthA"]*state["MIOutputVectorWidth"], state["StoreVectorWidth"]))
          return

    # LocalSplitU too large?
    # dot2: every NumWaveSplitK threads compute the same element.
    numElementsPerWorkGroup = state["MacroTile0"]*state["MacroTile1"]*state["NumWaveSplitK"]

    if numElementsPerWorkGroup < state["NumThreads"]:
      reject(state, printRejectionReason, "NumElementsPerWorkGroup %u < NumThreads %u; reduce LocalSplitU" \
          % (numElementsPerWorkGroup, state["NumThreads"]))
      return

    state["NumElementsPerThread"] = numElementsPerWorkGroup // state["NumThreads"]
    state["GlobalWriteVectorWidth"] = min(state["VectorWidthA"], state["NumElementsPerThread"] )
    if state["NumElementsPerThread"] % state["GlobalWriteVectorWidth"] != 0:
      reject(state, printRejectionReason, "LSU NumElementsPerThread %u not divisible into GWVW %u" \
          % (state["NumElementsPerThread"], state["GlobalWriteVectorWidth"]))
      return
    state["NumGlobalWriteVectorsPerThread"] = state["NumElementsPerThread"] \
        // state["GlobalWriteVectorWidth"]


    # NumWaveSplitK requires BufferStore for thread masking in emitLdChange
    if state["NumWaveSplitK"] > 1:
      if not state["BufferStore"]:
        reject(state, printRejectionReason, "NumWaveSplitK > 1 requires BufferStore")
        return

    # SingleBuffer GSU workspace addressing not yet implemented for flat stores
    if not state["BufferStore"] and state["_GlobalAccumulation"] == "SingleBuffer":
      reject(state, printRejectionReason, "GlobalAccumulation SingleBuffer requires BufferStore")
      return

    # LocalSplitU but can't NumThreads%MacroTile doesn't support sideways store
    if state["LocalSplitU"] > 1:
      if not state["BufferStore"]:
        reject(state, printRejectionReason, "LocalSplitU > 1 requires BufferStore")
        return
      if not state["SourceSwap"] and not state["UseSubtileImpl"] \
          and state["StoreVectorWidth"] > state["VectorWidthA"]:
        reject(state, printRejectionReason, "LSU and non-SourceSwap doesn't support StoreVectorWidth(%u)>VWA(%u)." \
            % (state["StoreVectorWidth"], state["VectorWidthA"]))
        return
      if not (state["ProblemType"]["ComputeDataType"].isSingle() or state["ProblemType"]["ComputeDataType"].isInt32() or state["ProblemType"]["ComputeDataType"].isComplex()):
        reject(state, printRejectionReason, "TODO: LSU doesn't support ComputeDataType!=(single, Int32 or complex).")
        return
      if state["StoreRemapVectorWidth"] > 0:
        reject(state, printRejectionReason, "TODO: LSU doesn't support StoreRemapVectorWidth>0.")
        return
      # The sideways store layout (NumThreads*VWB/MT0 rows per step) only exists in the non-MFMA path;
      # the MFMA store derives coordinates from wave id / lane, so it does not need this.
      if not state["EnableMatrixInstruction"] and state["NumThreads"] % state["MacroTile0"] != 0:
        reject(state, printRejectionReason, "LocalSplitU but NumThreads=%u not divisible by MT0=%u for sideways store" \
            % (state["NumThreads"], state["MacroTile0"]))
        return
      if state["MacroTile0"]*state["MacroTile1"] % state["NumThreads"] != 0:
        reject(state, printRejectionReason, "LocalSplitU but MT0*MT1=%u elements doesn't divide into NumThreads=%u" \
            % (state["MacroTile0"]*state["MacroTile1"], state["NumThreads"]))
        return

    # GlobalSplitU doesn't work with some other things:
    if state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1:
      # added GSU support for DGEMM
      supported = \
        (state["ProblemType"]["DataType"].isSingle()) or \
        (state["ProblemType"]["DataType"].isDouble() and state["BufferStore"]) or \
        (state["ProblemType"]["DestDataType"].isInt32()) or \
        (state["GlobalSplitUAlgorithm"] == 'AtomicDest') or \
        (state["KernelLanguage"] == "Assembly" and
            (state["ProblemType"]["DataType"].isHalf() and not state["ProblemType"]["HighPrecisionAccumulate"]) or
            (state["_GlobalAccumulation"])
        )
      if not supported:
        reject(state, printRejectionReason, "GlobalSplitU only compatible with single or asm and (half or mixed) precision")
        return

    if state["ProblemType"]["DataType"].isHalf() and state["KernelLanguage"] == "Assembly":
      if (state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1) and (not state["_GlobalAccumulation"]):
        if state["AssertFree0ElementMultiple"] < 2:
          reject(state, printRejectionReason, "Assembly GSU half requires AF0EM>=2 (for atomics on edge tiles)")

        if state["EnableMatrixInstruction"] and isaInfoMap[isa].asmCaps['HasWMMA']:
          reject(state, printRejectionReason, "Half WMMA doesn't support single buffer GSU")
          return
    # dot2 limitation
    if state["UseDotInstruction"]:
      if state["EnableMatrixInstruction"]:
        reject(state, "dot inst is for mac kernel!")
      if not bufferLoad:
        reject(state, "dot2 kernel only support bufferLoad!")
      if not ((isaInfoMap[isa].asmCaps['v_dot2_f32_f16'] and state["ProblemType"]["DataType"].isHalf()) \
      or (isaInfoMap[isa].asmCaps['v_dot2_f32_bf16'] and state["ProblemType"]["DataType"].isBFloat16())) \
      and state["ProblemType"]["HighPrecisionAccumulate"]:
        reject(state, "dot2 kernel only support DataType fp16 or bf16 with HPA")
      if state["InnerUnroll"] not in [1,2,4]:
        reject(state, "dot2 kernel requires InnerUnroll = 1,2 or 4")
      if state["NumWaveSplitK"] not in [1,2,4,8,16,32,64]:
        reject(state, "Unsupported NumWaveSplitK value. Need to be power of 2 and does not exceed 64.")
      if state["_DepthUA"] % (state["LocalReadVectorWidthA"] * state["NumWaveSplitK"]) != 0:
        reject(state, "Non-valid DepthU for dot2 kernel, need to be multiple of (LocalReadVectorWidth * InnerUnroll * NumWaveSplitK) for atomics")
      if state["_DepthUB"] % (state["LocalReadVectorWidthB"] * state["NumWaveSplitK"]) != 0:
        reject(state, "Non-valid DepthU for dot2 kernel, need to be multiple of (LocalReadVectorWidth * InnerUnroll * NumWaveSplitK) for atomics")
      # TODO: Need to consider VectorWidth in LraTileAssignmentVALU
      if state["VectorWidthA"] != 1 or state["VectorWidthB"] != 1:
        reject(state, "dot2 kernel requires VectorWidth = 1")
      # TODO: Need to remap VGPR index
      if (state["ThreadTile0"] != 1 or state["ThreadTile1"] != 1) and state["InnerUnroll"] > 1:
        reject(state, "dot2 kernel does not support wider local read with ThreadTile > 1")
      if state["ScheduleLocalWrite"] != 1:
        reject(state, "dot2 kernel requires ScheduleLocalWrite = 1")
      if state["LocalSplitU"] != 1:
        reject(state, "dot2 kernel requires LocalSplitU = 1")
      if state["ProblemType"]["Sparse"]:
        reject(state, "dot2 kernel does not support sparse gemm")
      # TODO: Need to fix WS address calculation of MT<16x16 cases
      if state["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel":
        reject(state, "dot2 kernel does not support MBSK")

    if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
      state["NumLoadsCoalescedMetadata"] = 1

    if not Solution.setGlobalLoadTileDimClassic(state, "A", state["NumLoadsA"], \
        totalVectorsCoalescedA, totalElementsPerpA, state["_DepthUA"], printRejectionReason):
      return
    if state["ProblemType"]["MXBlockA"] and not state["UseSubtileImpl"]:
      if not Solution.setGlobalLoadTileDimClassic(state, "MXSA", state["NumLoadsMXSA"], \
          totalVectorsCoalescedMXSA, totalElementsPerpMXSA, state["_DepthUMXSA"], printRejectionReason):
        return
    if not Solution.setGlobalLoadTileDimClassic(state, "B", state["NumLoadsB"], \
        totalVectorsCoalescedB, totalElementsPerpB, state["_DepthUB"], printRejectionReason):
      return
    if state["ProblemType"]["MXBlockB"] and not state["UseSubtileImpl"]:
      if not Solution.setGlobalLoadTileDimClassic(state, "MXSB", state["NumLoadsMXSB"], \
          totalVectorsCoalescedMXSB, totalElementsPerpMXSB, state["_DepthUMXSB"], printRejectionReason):
        return

    if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
      if state["ProblemType"]["TLUMetadata"]:
        totalElementsCoalescedM = state["MacroTileMetadata"]
        totalElementsPerpM = depthUM
      else:
        totalElementsCoalescedM = depthUM
        totalElementsPerpM = state["MacroTileMetadata"]
      totalElementsM = totalElementsCoalescedM * totalElementsPerpM
      GlobalReadVectorWidthMetadata = state["GlobalReadVectorWidthMetadata"]
      totalVectorsCoalescedM = totalElementsCoalescedM // GlobalReadVectorWidthMetadata

      if tuning:
        # Try to enlarge GLVW for metadata
        bGlobalReadVectorWidthMetadata = state["GlobalReadVectorWidthMetadata"]
        glvwMlimit = 16

        if state["GlobalReadVectorWidthMetadata"] < glvwMlimit:
          if state["ProblemType"]["Sparse"] == 2:
            GlobalReadVectorWidth = min(state["GlobalReadVectorWidthMetadata"] * state["NumLoadsPerpendicularB"], depthUM, glvwMlimit) #sum all need read
            tvm = totalElementsM // GlobalReadVectorWidth
            if not Solution.setGlobalReadVectorWidth(state, "Metadata", tvm, GlobalReadVectorWidth, printRejectionReason):
              #fallback
              tvm = totalElementsM // bGlobalReadVectorWidthMetadata
              Solution.setGlobalReadVectorWidth(state, "Metadata", tvm, bGlobalReadVectorWidthMetadata, printRejectionReason)            
          else:
            GlobalReadVectorWidth = min(state["GlobalReadVectorWidthMetadata"] * state["NumLoadsPerpendicularA"], depthUM, glvwMlimit) #sum all need read
            tvm = totalElementsM // GlobalReadVectorWidth
            if not Solution.setGlobalReadVectorWidth(state, "Metadata", tvm, GlobalReadVectorWidth, printRejectionReason):
              #fallback
              tvm = totalElementsM // bGlobalReadVectorWidthMetadata
              Solution.setGlobalReadVectorWidth(state, "Metadata", tvm, bGlobalReadVectorWidthMetadata, printRejectionReason)

        GlobalReadVectorWidthMetadata = state["GlobalReadVectorWidthMetadata"]
        if GlobalReadVectorWidthMetadata == 0:
          GlobalReadVectorWidthMetadata = 1
        totalVectorsCoalescedM = totalElementsCoalescedM // GlobalReadVectorWidthMetadata
            
        if not Solution.setGlobalLoadTileDimClassic(state, "Metadata", state["NumLoadsMetadata"], \
            totalVectorsCoalescedM, totalElementsPerpM, depthUM, printRejectionReason):
          return

    # TODO
    if (0 and state["LSCA"] % state["GlobalReadVectorWidthA"] != 0):
      reject(state, printRejectionReason, "lsca % grvw != 0")
      return
    if (0 and state["LSPA"] % state["GlobalReadVectorWidthA"] != 0):
      reject(state, printRejectionReason, "lspa % grvw != 0")
      return
    if (0 and state["LSCB"] % state["GlobalReadVectorWidthB"] != 0):
      reject(state, printRejectionReason, "lscb % grvw != 0")
      return
    if (0 and state["LSPB"] % state["GlobalReadVectorWidthB"] != 0):
      reject(state, printRejectionReason, "lspb % grvw != 0")
      return

    state["LVCA"] = roundupRatio(state["LSCA"] , state["GlobalReadVectorWidthA"])
    state["LVPA"] = roundupRatio(state["LSPA"] , state["GlobalReadVectorWidthA"])

    if state["ProblemType"]["MXBlockA"]:
      state["LVCMXSA"] = roundupRatio(state["LSCMXSA"] , state["GlobalReadVectorWidthMXSA"])
      state["LVPMXSA"] = roundupRatio(state["LSPMXSA"] , state["GlobalReadVectorWidthMXSA"])

    state["LVCB"] = roundupRatio(state["LSCB"] , state["GlobalReadVectorWidthB"])
    state["LVPB"] = roundupRatio(state["LSPB"] , state["GlobalReadVectorWidthB"])

    if state["ProblemType"]["MXBlockB"]:
      state["LVCMXSB"] = roundupRatio(state["LSCMXSB"] , state["GlobalReadVectorWidthMXSB"])
      state["LVPMXSB"] = roundupRatio(state["LSPMXSB"] , state["GlobalReadVectorWidthMXSB"])

    if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
      state["LVCMetadata"] = roundupRatio(state["LSCMetadata"] , state["GlobalReadVectorWidthMetadata"])
      state["LVPMetadata"] = roundupRatio(state["LSPMetadata"] , state["GlobalReadVectorWidthMetadata"])

    for tc in ('A','B'):
      if problemType["TLU%s"%tc]:
        pos = problemType["IndexAssignments%s"%tc].index(problemType["Index01%s"%tc])
      else:
        pos = problemType["IndexAssignments%s"%tc].index(problemType["IndexUnroll"])

    # Some of these might become 0?
    if 0:
      print("info: ", pvar(state, "LVCA"), pvar(state, "LVPA"), \
            pvar(state, "LVCB"), pvar(state, "LVPB"))

    # lds buffer size for A, B
    if state["KernelLanguage"] == "Source" and \
       state["LdsPadA"] != state["LdsPadB"]:
      reject(state, printRejectionReason, "Source KernelLanguage only supports LdsPadA == LdsPadB")
      return

    if state.get("UseLoopModel", 0):
      _noRead = [tc for tc in ("A", "B")
                 if not (state["LDSTrInst"] or state["UnrollMajorLDS%s" % tc])]
      if _noRead:
        reject(state, printRejectionReason,
               "UseLoopModel: operand(s) %s have UnrollMajorLDS=0 and LDSTrInst=False, so the read "
               "leaf has no path for them (it implements the LDS-transpose and the general "
               "unroll-major reads only, #91).  A tile-major layout is not unroll-major -- pin "
               "LDSTrInst=True for it." % ("+".join(_noRead)))
        return
      # The metadata's own read path, on the same rule, but `UnrollMajorLDSMetadata` is derived
      # further down; the rest of it is checked beside that derivation.
      if state["ProblemType"]["Sparse"] and not state["enableTDMMetadata"]:
        reject(state, printRejectionReason,
               "UseLoopModel sparse requires the TDM metadata load; this kernel moves the "
               "metadata another way, which the read leaf has no path for")
        return
      # A DATA TENSOR ON THE TRANSPOSE PATH IS ALSO OUT OF SCOPE, and it is a SEPARATE fact from
      # `enableLDSTrMetadata`: a tile-major A turns `enableLDSTrA` on while the metadata's own
      # flag stays off (it needs `MetadataLayout`).  The read leaf refuses that pair, so without
      # this the solution is accepted here and then FAILS TO GENERATE -- a genfail, not a reject.
      _ldsTr = [tc for tc in ("A", "B")
                if state["ProblemType"]["Sparse"] and state["enableLDSTr%s" % tc]]
      if _ldsTr:
        reject(state, printRejectionReason,
               "UseLoopModel sparse supports the unroll-major read path only, but %s read(s) "
               "through the LDS transpose (enableLDSTr%s).  Use an unroll-major layout for the "
               "data tensors, or drop UseLoopModel."
               % ("+".join(_ldsTr), "+".join(_ldsTr)))
        return

    for _splitRule in (fusedRegionRejection, duSplitQuantumRejection):
      _splitReason = _splitRule(state)
      if _splitReason is not None:
        reject(state, printRejectionReason, _splitReason)
        return

    _disableUnsupportedRuntimeStaggerU(state)

    # PostLoopStoreInNll (PLSIN) eligibility. Delegated to a standalone helper so
    # the exact same gate also runs for already-derived solutions on the
    # early-return path above (pre-tuned logic-file kernels that predate PLSIN).
    Solution.assignPostLoopStoreInNll(state)

    # Determine if we can load directly-to-Vgpr
    # need to check after state["LocalReadVectorWidth"] = -1 is resolved
    if state["DirectToVgprA"]:
      if not Solution.isDirectToVgprDoable(state, 'A', printRejectionReason, isaInfoMap):
        return  # rejected
    if state["DirectToVgprB"]:
      if not Solution.isDirectToVgprDoable(state, 'B', printRejectionReason, isaInfoMap):
        return  # rejected

    ########################################
    # LDS
    ########################################

    if state["ProblemType"]["Sparse"]:
      transposeLDSMetadata = int(state["TransposeLDSMetadata"])
      if transposeLDSMetadata == -1:
        state["TransposeLDSMetadata"] = int(not state["ProblemType"]["TLUMetadata"])
      else:
        state["TransposeLDSMetadata"] = int(transposeLDSMetadata)

      state["UnrollMajorLDSMetadata"] = False if state["ProblemType"]["Sparse"] == 2 else True

      if not state["DirectToVgprSparseMetadata"]:
        state["UnrollMajorLDSMetadata"] = state["TransposeLDSMetadata"]

      # Basic UseLoopModel sparse support reads the UNROLL-MAJOR metadata image -- rows of
      # `_DepthUMetadata` bytes, the same shape as a data tensor's, which is what the read leaf
      # derives its stride from.  The transposed image interleaves its bytes differently.
      if state.get("UseLoopModel", False) and (
          state["enableLDSTrMetadata"] or not state["UnrollMajorLDSMetadata"]):
        reject(state, printRejectionReason,
               "UseLoopModel sparse supports the unroll-major metadata image only "
               "(enableLDSTrMetadata=%s, UnrollMajorLDSMetadata=%s); set TransposeLDSMetadata=1"
               % (state["enableLDSTrMetadata"], state["UnrollMajorLDSMetadata"]))
        return

    # Determine if we can load directly-to-LDS.
    # Transpose requires a trip through registers to perform the transpose so can't use DirectToLdsA
    # LDS loads always write 4 bytes apart so can use only 4-byte operations
    #   TODO - for doubles we need to add something special here?
    # The matrix must not require transposing since that is done by reading to VGPR and writing in different order
    # The LSC (load size coalesced) must load some multiple of 256 bytes since that is what each DirectToLds load provides
    # Note for these matrices LSC is same as MacroTile dim
    # MatrixInstruction rules:
    # DirectToLDS is supported for TLU=0  (make sure transposeLDS=1)
    # LDS (load size coalesced) * LSPA must load some multiple of 256 bytes.
    # No longer support loadX2/loadx4 .
    for tc in ['A', 'B']:
      tcmx = "MXS%s"%tc
      if state["UseSubtileImpl"] and state["ProblemType"]["MXBlock%s"%tc]:
        state["DirectToLds%s"%tcmx] = False
        state["LocalWriteUseSgpr%s"%tcmx] = False
      if state["DirectToLds%s"%tc]:
        isDtlDoable = Solution.isDirectToLdsDoable(state, tc, isaInfoMap, printRejectionReason)
        if (not state["DirectToVgpr%s"%tc]) and isDtlDoable:
          state["DirectToLds%s"%tc] = True
          state["LocalWriteUseSgpr%s"%tc] = True
          # MX case
          if state["ProblemType"]["MXBlock%s"%tc]:
            isDtlMxDoable = Solution.isDirectToLdsDoable(state, tcmx, isaInfoMap, printRejectionReason)
            state["DirectToLds%s"%tcmx] = isDtlMxDoable
            state["LocalWriteUseSgpr%s"%tcmx] = isDtlMxDoable
        else:
          state["DirectToLds%s"%tc] = False
          state["LocalWriteUseSgpr%s"%tc] = False
          # MX case
          if state["ProblemType"]["MXBlock%s"%tc]:
            state["DirectToLds%s"%tcmx] = False
          if not isDtlDoable:
            if state["UseGeneralizedNLCOne%s"%tc]:
              reject(state, printRejectionReason, "DirectToLds%s not doable, but GNLC%s enabled, rejecting"%(tc, tc))
    if state["ProblemType"]["Sparse"] and state["DirectToLdsMetadata"]:
      sparseTc = 'B' if state["ProblemType"]["Sparse"] == 2 else 'A'
      # DirectToLdsMetadata requires GRVWMetadata ∈ {4, 16} (dword/dwordx4), similar to isDirectToLdsDoable
      grvwm = state["GlobalReadVectorWidthMetadata"]
      grvwmCheck = (grvwm == 4) or (grvwm == 16 and isaInfoMap[state["ISA"]].asmCaps["HasDirectToLdsx4"])
      if state["DirectToLds%s"%sparseTc] and (not state["DirectToVgprSparseMetadata"]) and grvwmCheck:
        state["DirectToLdsMetadata"] = 1
        state["LocalWriteUseSgprMetadata"] = True
      else:
        state["DirectToLdsMetadata"] = 0
        state["LocalWriteUseSgprMetadata"] = False

    # Update parent variable so kernel display is accurate
    if state["DirectToLdsA"] and state["DirectToLdsB"]:
      state["DirectToLds"] = 1
    elif state["DirectToLdsA"]:
      state["DirectToLds"] = 2
    elif state["DirectToLdsB"]:
      state["DirectToLds"] = 3
    else:
      state["DirectToLds"] = 0
    if state["1LDSBuffer"] == -1 and state["DirectToLds"]:
      #1LDS buffer must be 0 for DirectToLdsA
      state["1LDSBuffer"] = 0
    # MX case.  `DirectToLdsMXS*` is only assigned for a side that HAS a scale, so a problem
    # carrying one on A alone compares the live side and leaves the absent one out.
    if (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]):
      # One-sided MX is handled on more than one wave only; one wave compares both pairs.
      oneWave = state["NumWaves"] <= 1
      if ((oneWave or state["ProblemType"]["MXBlockA"]) and state["DirectToLdsA"] != state["DirectToLdsMXSA"]) \
          or ((oneWave or state["ProblemType"]["MXBlockB"]) and state["DirectToLdsB"] != state["DirectToLdsMXSB"]):
          reject(state, printRejectionReason, "DirectToLdsA/B and DirectToLdsMXSA/B should match")
      if state["DirectToLdsA"] != state["DirectToLdsB"]:
          reject(state, printRejectionReason, "DirectToLdsA and DirectToLdsB should match")

    # does not work with UnrollLoopSwapGlobalReadOrder
    if (state["DirectToLds"] == 2 or state["DirectToLds"] == 3) and state["UnrollLoopSwapGlobalReadOrder"]:
      reject(state, printRejectionReason, "DirectToLdsA or B only does not supports UnrollLoopSwapGlobalReadOrder")
      return False

    # Re-check DTV + WaveGroup after DTL is confirmed
    if state["DirectToLds"]:
      if state["DirectToVgprA"] and state['MIWaveGroup'][1] > 1:
        reject(state, printRejectionReason, "DirectToLds + (DirectToVgprA + WaveGroups along N-Dim) is not supported yet")
        return False
      if state["DirectToVgprB"] and state['MIWaveGroup'][0] > 1:
        reject(state, printRejectionReason, "DirectToLds + (DirectToVgprB + WaveGroups along M-Dim) is not supported yet")
        return False

    wmmaV3 = isaInfoMap[isa].asmCaps["HasWMMA_V3"]
    if wmmaV3:
      # Todo: f64 needs to verify bank conflict.
      ldsPadChecks = {
        "MXSA": (bool(state["ProblemType"]["MXBlockA"]), True),
        "MXSB": (bool(state["ProblemType"]["MXBlockB"]), True),
        "A":    (True, state["enableTDMA"] or (state["EnableMatrixInstruction"] and not state["UnrollMajorLDSA"])),
        "B":    (True, state["enableTDMB"] or (state["EnableMatrixInstruction"] and not state["UnrollMajorLDSB"])),
      }
      for tc, (check, mustHaveBlk) in ldsPadChecks.items():
        if not check: continue
        pad = state[f"LdsPad{tc}"]
        blk = state[f"LdsBlockSizePerPad{tc}"]

        if pad != 0 and (pad == -1) != (blk == -1):
          reject(state, printRejectionReason,
                 f"Require LdsPad{tc} and LdsBlockSizePerPad{tc} "
                 f"to both be -1 (auto) or both explicit when LdsPad{tc} != 0; "
                 f"got LdsPad{tc}={pad}, LdsBlockSizePerPad{tc}={blk}.")
          return False

        if mustHaveBlk and pad != 0 and blk == 0:
          reject(state, printRejectionReason,
                 f"LdsPad{tc}={pad} with LdsBlockSizePerPad{tc}=0 is not "
                 f"supported here; set LdsBlockSizePerPad{tc} explicitly.")
          return False

    auto_LdsPadA = (state["LdsPadA"] == -1)
    auto_LdsPadB = (state["LdsPadB"] == -1)
    auto_LdsBlockSizePerPadA = (state["LdsBlockSizePerPadA"] == -1)
    auto_LdsBlockSizePerPadB = (state["LdsBlockSizePerPadB"] == -1)
    state["LdsBlockSizePerPadA"] = calcLdsBlockSizePerPad("A", state["LocalReadVectorWidthA"])
    state["LdsBlockSizePerPadB"] = calcLdsBlockSizePerPad("B", state["LocalReadVectorWidthB"])
    state["LdsBlockSizePerPadMXSA"] = calcLdsBlockSizePerPad("MXSA", state["LocalReadVectorWidthMXS"]) if state["ProblemType"]["MXBlockA"] else 0
    state["LdsBlockSizePerPadMXSB"] = calcLdsBlockSizePerPad("MXSB", state["LocalReadVectorWidthMXS"]) if state["ProblemType"]["MXBlockB"] else 0
    # Metadata has its own MacroTile/DepthU/bpe (byte-typed), so it cannot
    # reuse A's block size; calcLdsBlockSizePerPad("Metadata", ...) derives it
    # from Metadata's own dimensions instead (see calcMetadataLdsBlockSizePerPad).
    state["LdsBlockSizePerPadMetadata"] = calcLdsBlockSizePerPad("Metadata", 0)
    checkLdsBlockSizePerPadForTDM(state["LdsBlockSizePerPadA"], state["LdsBlockSizePerPadB"], state["LdsBlockSizePerPadMXSA"], state["LdsBlockSizePerPadMXSB"], state["LdsBlockSizePerPadMetadata"])

    if state["EnableMatrixInstruction"]:
      if state["LdsBlockSizePerPadA"] and not state["UseGeneralizedNLCOneA"]:
        if state["UnrollMajorLDSA"]:
          if state["LdsBlockSizePerPadA"] % int(state["_DepthUA"] * getLdsBpe("A")) != 0:
            reject(state, printRejectionReason, "reject: LdsBlockSizePerPadA %u %% depthU %u x bpeA != 0" % (state["LdsBlockSizePerPadA"],state["_DepthUA"]))
          if (state["LdsBlockSizePerPadA"] // (state["_DepthUA"] * state["ProblemType"]["MacDataTypeA"].numBytes())) % state["LSPA"] != 0 and \
              state["LSPA"] % (state["LdsBlockSizePerPadA"] // (state["_DepthUA"] * state["ProblemType"]["MacDataTypeA"].numBytes())) != 0:
            reject(state, printRejectionReason, "can't pad by addrVgpr or instOffset")

      if state["LdsBlockSizePerPadB"] and not state["UseGeneralizedNLCOneB"]:
        if state["UnrollMajorLDSB"]:
          if state["LdsBlockSizePerPadB"] % int(state["_DepthUB"] * getLdsBpe("B")) != 0:
            reject(state, printRejectionReason, "reject: LdsBlockSizePerPadB %u %% depthU %u x bpeB != 0" % (state["LdsBlockSizePerPadB"],state["_DepthUB"]))
          if (state["LdsBlockSizePerPadB"] // (state["_DepthUB"] * state["ProblemType"]["MacDataTypeB"].numBytes())) % state["LSPB"] != 0 and \
              state["LSPB"] % (state["LdsBlockSizePerPadB"] // (state["_DepthUB"] * state["ProblemType"]["MacDataTypeB"].numBytes())) != 0:
            reject(state, printRejectionReason, "can't pad by addrVgpr or instOffset")
    else:
      if not state["UseDotInstruction"] and (state["UnrollMajorLDSA"] or state["UnrollMajorLDSB"]):
        reject(state, printRejectionReason, "didn't support UnrollMajorLDS in VALU mode yet (except for dot2 kernel)")
      if state["LdsBlockSizePerPadA"] != 0 or state["LdsBlockSizePerPadB"] != 0:
        reject(state, printRejectionReason, "didn't support LdsBlockSizePerPad in VALU mode yet")

    def checkLdsBlockSizePerPad(tc):
      """
        Simulated to calculate the local write address and local write offset, to check the pad will be added correctly or not.

          Expected: (address + offset) // lbspp == (address // lbspp + offset // lbspp)

          # offset is an array, the amount is 'NLP x NLC x (grvw / width of ds write instruction)'
          # Assumed Wave ID is zero

        refer KernelWriterAssembly.lwaFirstOffset and KernelWriterAssembly.lwaTileAssignment  to come out the address (local write address).
        refer KereelWriterAssembly.localWriteDo and KereelWriteAssembly.calculateLdsWriteOffset to come out the offset (local write offset).
      """

      def caculateLdsWriteOffset(perp, para, sPerp, sPara, tlu, uMLds, bpe, tc, idx):
        mask = 0
        #print "tc ", tc, " perp ", perp, " para ", para, " sPerp ", sPerp, " sPara ", sPara
        lscaOffset = para * state["LSC%s"%tc]
        perp_masked = perp
        perp_rem = 0
        lspaOffset = perp_masked * state["LSP%s"%tc]
        rem = 0

        # Add component offset to interleave from different regs
        # and compute mysterious "i"
        assert(sPerp==0 or sPara==0)

        if tlu != uMLds:
          lspaOffset += sPerp & mask
          lscaOffset += sPara
          rem = (sPerp & ~mask)
        else:
          lscaOffset += sPara
          lspaOffset += sPerp
          rem = 0

        lds_stride = state["_DepthU%s"%tc] if uMLds else state["MacroTile%d"%idx]
        if tlu != uMLds:
          lspaOffset *= lds_stride
          lspaOffset += rem + perp_rem
        else:
          lscaOffset *= lds_stride
          lscaOffset += rem

        offsetElements = (lspaOffset + lscaOffset)
        offsetBytes = offsetElements * bpe
        return offsetBytes

      def caculateLdsWriteAddress(tc, idx, serial, tlu, uMLds, grvw, bpe):
        id = serial
        if state["WaveSeparateGlobalRead%s"%tc]:
          id = id % state["WavefrontSize"]

        q = id // state["LVC%s"%tc]
        r = id % state["LVC%s"%tc]

        #assumed wave id = 0
        if state["WaveSeparateGlobalRead%s"%tc] == 2:
          q *= state["NumLoadsPerpendicular%s"%tc]*state["NumThreads"]//state["WavefrontSize"]

        if tlu:
          t = r
          u = q
          t *= grvw
        else:
          t = q
          u = r
          u *= grvw

        address = 0
        if uMLds:
          address = (state["_DepthU%s"%tc] * t + u) * bpe
        else:
          address = (state["MacroTile%s"%tc] * u + t) * bpe

        return address

      def findValidWriteBlockWidth(nwcv, bpe, bpr):
        localWriteWidth = nwcv * bpe // bpr
        if localWriteWidth < 1:
          localWriteWidth = (1.0* nwcv * bpe )/bpr
        blockWidth = 0
        for bw in [8, 4, 2, 1, 0.5, 0.25]:
          if localWriteWidth >= bw:
            blockWidth = bw
            break
        if blockWidth == 0:
          reject(state, printRejectionReason,
                 "invalid local write block width "
                 "(nwcv=%s, bpe=%s, bpr=%s, localWriteWidth=%s). "
                 "This typically means TransposeLDS=0 is incompatible with the selected "
                 "DataType and MatrixInstruction (e.g. FP4 + [16,16,128] requires TransposeLDS=1)."
                 % (nwcv, bpe, bpr, localWriteWidth))

        return blockWidth

      def subCheckLdsBlockSizePerPad(tc, idx):
        lbspp = state["LdsBlockSizePerPad%s"%tc]
        bpe = state["ProblemType"]["MacDataType%s"%tc].numBytes()
        bpr = 4
        vw = state["GlobalReadVectorWidth%s"%tc]
        tlu = state["ProblemType"]["TLU%s"%tc]
        uMLds = state["UnrollMajorLDS%s"%tc]
        if tlu != uMLds: # NT no transpose
          wtc = False # Vector
          # writeCoal indicates writes should be done in the coal dim or else perp
          nwcv = vw
          nwpv = 1
        else: # TN yes transpose
          wtc = True
          nwcv = 1
          nwpv = vw

        blockWidth = findValidWriteBlockWidth(nwcv, bpe, bpr)
        if blockWidth == 0:
          # Solution already rejected in findValidWriteBlockWidth; bail out to
          # avoid ZeroDivisionError at "vw // nwcvpi" below.
          return False
        nwcvpi = int(blockWidth * bpr / bpe)

        serials = []
        if tlu != uMLds:
          serials = range(0, state["LVC%s"%tc])
        else:
          serials = [state["LVC%s"%tc] * q for q in range(0, max(1, state["NumThreads"] // state["LVC%s"%tc]))]

        for serial in serials:
          address = caculateLdsWriteAddress(tc, idx, serial, tlu, uMLds, vw, bpe)
          for perp in range(0, state["NumLoadsPerpendicular%s"%tc]):
            for para in range(0, state["NumLoadsCoalesced%s"%tc]):
              sPerp = 0
              sPara = 0
              for s in range(0, vw // nwcvpi):
                if tlu != uMLds:
                  if wtc:
                    sPerp = s
                else:
                  if wtc:
                    sPara = s
                offset = caculateLdsWriteOffset(perp, para, sPerp, sPara, tlu, uMLds, bpe, tc, idx)
                lLdsBlocks = (address + offset) // lbspp
                rLdsBlocks = address // lbspp + offset // lbspp
                if 0: #Debug
                  pad = state["LdsPad%s"%tc]
                  print(tc, serial, state["UnrollMajorLDS%s"%tc], perp, para, bpe, lbspp, address, offset, address // lbspp * pad * bpe, offset // lbspp * pad * bpe, lLdsBlocks, rLdsBlocks, address + offset + lLdsBlocks * pad * bpe, address + offset + rLdsBlocks * pad * bpe)
                if lLdsBlocks != rLdsBlocks:
                  return False
        return True

      if state["LdsBlockSizePerPad%s"%tc] != 0 and state["LdsPad%s"%tc] != 0:
        idx = 0 if tc == "A" else 1
        auto_LdsBlockSizePerPad = auto_LdsBlockSizePerPadA if tc == "A" else auto_LdsBlockSizePerPadB

        if not subCheckLdsBlockSizePerPad(tc, idx) and not state["UseGeneralizedNLCOne%s"%tc]:
          if auto_LdsBlockSizePerPad:
            printWarning("Padded address is inconsistent, set LdsBlockSizePerPad%s=0."%tc)
            state["LdsBlockSizePerPad%s"%tc] = 0
          else:
            reject(state, printRejectionReason, "%s's padded address is inconsistent"%tc)

    if not isCustomKernelConfig(state):
      checkLdsBlockSizePerPad("A")
      checkLdsBlockSizePerPad("B")

    # set NoLdsWriteCode if (DirectToVgpr or DirectToLds)A+B is enabled
    state["NoLdsWriteCode"] = False
    if (state["DirectToVgprA"] or state["DirectToLdsA"]) and (state["DirectToVgprB"] or state["DirectToLdsB"]) \
      and (not state["ProblemType"]["Sparse"] or state["DirectToLdsMetadata"] or state["DirectToVgprSparseMetadata"]):
      state["NoLdsWriteCode"] = True
      # MX case
      if state["ProblemType"]["MXBlockA"]:
        if not (state["DirectToVgprMXSA"] or state["DirectToLdsMXSA"]):
          state["NoLdsWriteCode"] = False
      if state["ProblemType"]["MXBlockB"]:
        if not (state["DirectToVgprMXSB"] or state["DirectToLdsMXSB"]):
          state["NoLdsWriteCode"] = False
    elif state["enableTDMA"] and state["enableTDMB"]:
      state["NoLdsWriteCode"] = True

    # Use64bShadowLimitMX for MX case only
    if not (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]):
      state["Use64bShadowLimitMX"] = False

    # enable scheduling GR (in LWcode for PGR2) over barrier sync
    if not state["EnableMatrixInstruction"]:
      # not valid for non MFMA case
      state["ScheduleGROverBarrier"] = 0
    else:
      numMFMA = state["MIWaveTile"][0] * state["MIWaveTile"][1] * (state["DepthU"] // (state["MatrixInstK"] * state["LocalSplitU"]))
      if state["ScheduleGROverBarrier"] == -1:
        # auto enable ScheduleGROverBarrier for PGR>=3
        # PGR2+tripleLDS case, manual enablement only
        state["ScheduleGROverBarrier"] = 0
        if state["PrefetchGlobalRead"] >= 3:
          # better to avoid applying this logic for smaller MT sizes
          # Set threshold as
          #  PGR3: MT128x64x64 with MT16x16x32x1 (with 4 waves)
          # threshold //= 2 for MI32
          thresholdMFMA = 128*64*64 / (16*16*32*4) # MI16x16x32x1 4waves
          if state["MatrixInstM"] == 32:
            thresholdMFMA //= 2
          if numMFMA >= thresholdMFMA:
            state["ScheduleGROverBarrier"] = 1
      if state["ScheduleGROverBarrier"]:
        # enable ScheduleGROverBarrier only for
        # - NoLdsWriteCode and not DTV, and
        # - PGR>=2, and
        # - PLR>=1
        # - small MT (detail below)
        if (not state["NoLdsWriteCode"]) or \
           (state["DirectToVgprA"] or state["DirectToVgprB"]) or \
           state["PrefetchGlobalRead"] < 2:
          state["ScheduleGROverBarrier"] = 0
        # disable this logic for very small MT sizes
        # Set threshold as MT64x64x64 with MT16x16x32x1 (with 4 waves)
        # threshold //= 2 for MI32
        thresholdMFMA = 64*64*64 / (16*16*32*4) # MI16x16x32x1 4waves
        if state["MatrixInstM"] == 32:
          thresholdMFMA //= 2
        if numMFMA < thresholdMFMA:
          state["ScheduleGROverBarrier"] = 0

    # number of minimum GR inc inst per MFMA
    # default 1
    # Set at least 2 for gfx950 + MI16 + smaller MT case
    # Set 3 for MX (number of GRInc is doubled)
    if state["MinGRIncPerMfma"] == -1:
      state["MinGRIncPerMfma"] = 1
      if isaInfoMap[isa].archCaps["TunesMinGRIncPerMfma"]:
        if state["EnableMatrixInstruction"] and state["MatrixInstM"] == 16 and state["MatrixInstB"] == 1:
          if numMFMA<=16 or (state["ProblemType"]["MXBlockA"] or state["ProblemType"]["MXBlockB"]):
            state["MinGRIncPerMfma"] = 3
          elif numMFMA<=32:
            state["MinGRIncPerMfma"] = 2

    # calculate ldsPad
    state["LdsPadA"], state["LdsPadB"], state["LdsPadMetadata"], state["LdsPadMXSA"], state["LdsPadMXSB"] = calcLdsPad(isaInfoMap)

    if state["GlobalReadVectorWidthA"] * state["ProblemType"]["MacDataTypeA"].numBytes() == 32 and state["LdsPadA"] == 16 // state["ProblemType"]["MacDataTypeA"].numBytes():
      if auto_LdsBlockSizePerPadA:
        state["LdsBlockSizePerPadA"] = 128
    assert(state["LdsPadA"] >= 0)

    if state["GlobalReadVectorWidthB"] * state["ProblemType"]["MacDataTypeB"].numBytes() == 32 and state["LdsPadB"] == 16 // state["ProblemType"]["MacDataTypeB"].numBytes():
      if auto_LdsBlockSizePerPadB:
        state["LdsBlockSizePerPadB"] = 128
    assert(state["LdsPadB"] >= 0)

    # In an unroll-major layout, ordinary LDS padding is relative to the whole
    # tensor, but every wave-separated TDM descriptor starts a new padding
    # phase at its equal component base.  Check each enabled TDM operand
    # independently: TN has two unroll-major operands, while NN/TT have one.
    # Keep the established equal split and disable an auto-selected pad only
    # when those two boundary sequences disagree.  Explicit pairs are rejected
    # instead of silently overridden.
    #
    # This runs before LDS sizing and segment-interleave selection, so those
    # paths consume the final pair.  Iterate mode is also supported: an auto
    # iterate bit becomes unnecessary when its auto padding is removed.
    for tc, tileIdx, autoPad, autoBlock in (
        ("A", 0, auto_LdsPadA, auto_LdsBlockSizePerPadA),
        ("B", 1, auto_LdsPadB, auto_LdsBlockSizePerPadB)):
      pad = state["LdsPad%s" % tc]
      block = state["LdsBlockSizePerPad%s" % tc]
      shouldCheckPaddingPhase = (
          state["TDMInst"] == 3
          and state["enableTDM%s" % tc]
          and state["NumWaves"] > 1
          and not state.get("UseSubtileImpl", False)
          and not state["TDMSplit%s" % tc]
          and state["UnrollMajorLDS%s" % tc]
          and pad != 0
          and block != 0)
      if not shouldCheckPaddingPhase:
        continue

      numComponents = state["NumWaves"] // 2
      # Mirror the equal row split used by the wave-separated descriptor.
      componentRows = state["MacroTile%d" % tileIdx] // numComponents
      componentBytes = int(componentRows * state["_DepthU%s" % tc]
                           * getLdsBpe(tc))

      paddingPhaseMismatch = False
      for component in range(1, numComponents):
        startPhase = (component * componentBytes) % block
        if (startPhase != 0
            and componentBytes > block - startPhase):
          paddingPhaseMismatch = True
          break
      if not paddingPhaseMismatch:
        continue

      # Iterate mode exists only to encode a non-zero block that is too
      # large for pad_interval.  Removing an auto pad also removes that need.
      isIterate = state.get("_TDMIterateMode%s" % tc, False)
      canDisableAutoPadding = (autoPad and autoBlock
                               and (not isIterate
                                    or autoTdmIterateMode))
      if not canDisableAutoPadding:
        reject(state, printRejectionReason,
               "Unroll-major wave-separated TDM %s equal components "
               "(%dB each) "
               "are not padding-phase-compatible with explicit "
               "LdsBlockSizePerPad%s=%dB; use no padding or a "
               "phase-compatible block"
               % (tc, componentBytes, tc, block))
        return

      state["LdsPad%s" % tc] = 0

    # Clear the pad block and its auto iterate bit together when padding resolves to zero.
    for tc, bit in (("A", 1), ("B", 2)):
      if state["LdsPad" + tc] != 0:
        continue
      state["LdsBlockSizePerPad" + tc] = 0
      iterateKey = "_TDMIterateMode" + tc
      if not state.get(iterateKey):
        continue
      if not autoTdmIterateMode:
        reject(state, printRejectionReason,
               f"TDMIterateMode set for {tc} but LdsBlockSizePerPad{tc}=0; "
               "iterate-mode needs a non-zero pad block.")
        return
      del state[iterateKey]
      state["TDMIterateMode"] &= ~bit

    if state["TDMInst"]:
      for tc in ['A', 'B']:
        if state["LdsPad%s"%tc] > 0 and state["LdsBlockSizePerPad%s"%tc] == 0:
          reject(state, printRejectionReason, f"TDM requires LdsBlockSizePerPad{tc} != 0 when LdsPad{tc} != 0")
          return

    def onSolverPath(tc):
      """Whether the solver models this operand's read.

      A K-major operand pads by max(GlobalReadVectorWidth, optPad) instead, so
      neither the solver's value set nor its read path applies to it.
      """
      return (wmmaV3 and not state["UnrollMajorLDS%s"%tc]
              and (state.get("enableTDM%s"%tc, False)
                   or state.get("enableLDSTr%s"%tc, False)))

    def ldsType(tc):
      """The type as the tensor sits in LDS. Same rule as getLdsBpe."""
      key = "DataType%s" if state["ConvertAfterDS"] else "MacDataType%s"
      return state["ProblemType"][key % tc]

    def ldsBpe(tc):
      """Bytes per element in LDS. LdsPad counts these."""
      return ldsType(tc).numBytes()

    def solverValidBlocks(tc, idx):
      """Blocks the read path can address, or None when it is not modelled.

      Same dispatch as calcLdsBlockSizePerPad, which resolved the block being
      checked.
      """
      dtype = ldsType(tc)
      ldstr = state.get("enableLDSTr%s"%tc, False)
      tdm = state.get("enableTDM%s"%tc, False)
      mt = state["MacroTile%d"%idx]
      miwt = state["MIWaveTile"][idx]
      miwg = state["MIWaveGroup"][idx]
      k = state["MatrixInstK"]
      (tdmComponentBytes, tdmNumComponents) = (
          tdmTileMajorComponentLayout(tc, mt))
      if dtype.numBytes() == 0.5 and ldstr:
        return get_fp4_valid_blocks(
            mt, miwt, miwg, k, tdm,
            tdmComponentBytes=tdmComponentBytes,
            tdmNumComponents=tdmNumComponents)
      if dtype.numBytes() == 1 and _usesFp8LdsConfig(dtype, state) and ldstr:
        return get_fp8_valid_blocks(
            mt, miwt, miwg, k, tdm,
            tdmComponentBytes=tdmComponentBytes,
            tdmNumComponents=tdmNumComponents)
      if dtype.numBytes() == 2 and ldstr:
        return get_fp16_valid_blocks(mt, miwg, state["MIInputPerThread"],
                                     state["LocalReadVectorWidth%s"%tc],
                                     miwt, state["VectorWidth%s"%tc], k, tdm,
                                     tdmComponentBytes=tdmComponentBytes,
                                     tdmNumComponents=tdmNumComponents)
      if dtype.numBytes() == 4 and tdm:
        return get_fp32_valid_blocks(mt, state["VectorWidth%s"%tc],
                                     state["LocalReadVectorWidth%s"%tc], miwg,
                                     state[f"MIInputPerThread{tc}"], miwt, k, tdm,
                                     state.get("UseF32XEmulation", False),
                                     tdmComponentBytes=tdmComponentBytes,
                                     tdmNumComponents=tdmNumComponents,
                                     lrvwTile=fp32LrvwTile(tc))
      return None

    def solverPadStepBytes(tc):
      """Least pad, in bytes, the modelled read path can take.

      A pad shifts every address past the first block, so it has to carry the
      load's own alignment. ds_load_tr16_b128 wants 16; the rest are covered by
      the even-dword step.
      """
      if ldsBpe(tc) == 2 and state.get("enableLDSTr%s"%tc, False):
        return B128_PAD_STEP_BYTES
      if ldsBpe(tc) == 4 and state.get("enableTDM%s"%tc, False):
        return max(LDS_PAD_STEP_BYTES, fp32_lds_read_bytes(fp32LrvwTile(tc)))
      return LDS_PAD_STEP_BYTES

    # A and B only: metadata has a formula of its own, and calcLdsPad already
    # holds it to the descriptor's dword granularity.
    for tc in ('A', 'B'):
      if not onSolverPath(tc):
        continue
      padBytes = int(state["LdsPad%s"%tc] * ldsBpe(tc))
      err = padBytes and ldsPadError(padBytes, solverPadStepBytes(tc))
      if err:
        reject(state, printRejectionReason,
               "LdsPad%s=%d: %s, which is what this read path takes"
               % (tc, state["LdsPad%s"%tc], err))
        return

    # The MX scale selector is a fixed lookup, not a search: it answers either
    # no padding or one pair, so a yaml can only name those two. gfx1250 only,
    # like the selector.
    if wmmaV3:
      for tc in ('MXSA', 'MXSB'):
        pair = (state["LdsPad%s"%tc], state["LdsBlockSizePerPad%s"%tc])
        if pair not in ((0, 0), (MXS_LDS_PAD_BYTES, MXS_LDS_BLOCK_BYTES)):
          reject(state, printRejectionReason,
                 "LdsPad%s=%d with LdsBlockSizePerPad%s=%d is not a pair the MX scale "
                 "layout offers; use (0, 0) or (%d, %d)"
                 % (tc, pair[0], tc, pair[1], MXS_LDS_PAD_BYTES, MXS_LDS_BLOCK_BYTES))
          return

    # The generator pads the base address and the ds offset apart and adds them,
    # which matches padding their sum only while both stay inside one block. A
    # pair that crosses a boundary comes out one pad short, so the search offers
    # only blocks no pair crosses. A yaml meets the same list.
    for tc, idx, autoBlk in (('A', 0, auto_LdsBlockSizePerPadA),
                             ('B', 1, auto_LdsBlockSizePerPadB)):
      if autoBlk or state["LdsBlockSizePerPad%s"%tc] == 0:
        continue
      if not onSolverPath(tc):
        continue
      blocks = solverValidBlocks(tc, idx)
      if blocks is not None and state["LdsBlockSizePerPad%s"%tc] not in blocks:
        reject(state, printRejectionReason,
               "LdsBlockSizePerPad%s=%d cannot be addressed for this tile; "
               "the padded base/offset or a wave-separated TDM component "
               "padding phase would disagree. "
               "Usable values here: %s"
               % (tc, state["LdsBlockSizePerPad%s"%tc], list(blocks)))
        return

    # Normalize lds block-size-per-pad fields to native Python int.
    assert(int(state["LdsBlockSizePerPadA"]) == state["LdsBlockSizePerPadA"])
    assert(int(state["LdsBlockSizePerPadB"]) == state["LdsBlockSizePerPadB"])
    assert(int(state["LdsBlockSizePerPadMetadata"]) == state["LdsBlockSizePerPadMetadata"])
    state["LdsBlockSizePerPadA"] = int(state["LdsBlockSizePerPadA"])
    state["LdsBlockSizePerPadB"] = int(state["LdsBlockSizePerPadB"])
    state["LdsBlockSizePerPadMetadata"] = int(state["LdsBlockSizePerPadMetadata"])

    # The iterate walk steps a whole tile_dim1 rows at a time, so a wave left with a
    # row count that is not a whole number of steps reads past the end of the tensor
    # on its last step. A wave's row count differs from the free size only by whole
    # multiples of MacroTile and of the rows one issueLoad covers, and the codegen
    # guard keeps the latter a whole number of steps -- so requiring the free size to
    # be a multiple of the step is enough to keep every wave on whole steps.
    #
    # Subtile builds its descriptors elsewhere, so it is not described by this.
    for tc, freeIdx in (("A", 0), ("B", 1)):
      if state["UseSubtileImpl"] or not state.get("_TDMIterateMode%s" % tc, False):
        continue
      # A swizzled-TDM operand iterates one MI-row tile at a time (see _emitSwizzleTdmIterateInit),
      # not tile_dim1 DepthU rows, and the host pads its free dimension to whole MI rows, so this
      # free-size multiple does not apply.
      if (state["ProblemType"]["SwizzleTensor%s" % tc]
          and bool(state["TDMInst"] & (0x01 if tc == "A" else 0x02))
          and isaInfoMap[isa].asmCaps["HasWMMA_V3"]):
        continue
      # tile_dim1 as the descriptor carries it: rows of DepthU input elements.
      bytesPerRow = int(round(state["DepthU"] * state["ProblemType"]["DataType%s" % tc].numBytes()))
      lbspp = state["LdsBlockSizePerPad%s" % tc]
      if bytesPerRow <= 0 or lbspp % bytesPerRow != 0:
        continue  # the codegen guard reports the real reason
      tileDim1 = lbspp // bytesPerRow
      if tileDim1 <= 1:
        continue
      mt = state["MacroTile%u" % freeIdx]
      if mt % tileDim1 != 0:
        reject(state, printRejectionReason,
               "TDM iterate %s: MacroTile%u(%u) is not a multiple of tile_dim1(%u)"
               % (tc, freeIdx, mt, tileDim1))
        return
      key = "AssertFree%uElementMultiple" % freeIdx
      state[key] = int(math.lcm(state[key], tileDim1))

    if (state["UnrollMajorLDSA"] or state["UnrollMajorLDSB"]) and (not state["EnableMatrixInstruction"]) and (not state["UseDotInstruction"]):
        reject(state, printRejectionReason, "UnrollMajorLDS Supports only in EnableMatrixInstruction=1 or dot2 kernel")

    (ldsNumBytesA, ldsNumBytesAlignedA) = calcLdsNumBytesAB("A", state["LdsPadA"], state["LdsBlockSizePerPadA"])
    (ldsNumBytesB, ldsNumBytesAlignedB) = calcLdsNumBytesAB("B", state["LdsPadB"], state["LdsBlockSizePerPadB"])
    (ldsNumBytesMXSA, ldsNumBytesAlignedMXSA) = calcLdsNumBytesAB("MXSA", state["LdsPadMXSA"], state["LdsBlockSizePerPadMXSA"]) if state["ProblemType"]["MXBlockA"] else (0, 0)
    (ldsNumBytesMXSB, ldsNumBytesAlignedMXSB) = calcLdsNumBytesAB("MXSB", state["LdsPadMXSB"], state["LdsBlockSizePerPadMXSB"]) if state["ProblemType"]["MXBlockB"] else (0, 0)
    (ldsNumBytesMetadata, ldsNumBytesAlignedMetadata) = calcLdsNumBytesM()

    state["LdsOffsetA_Blk"] = 0
    state["LdsOffsetB_Blk"] = 0
    state["LdsOffsetMXSA_Blk"] = 0
    state["LdsOffsetMXSB_Blk"] = 0
    state["LdsOffsetMetadata_Blk"] = 0

    # todo, can the alignment be a power of 2?
    state["LdsNumElementsAlignedA"] = int(ldsNumBytesAlignedA)
    state["LdsNumElementsAlignedMXSA"] = int(ldsNumBytesAlignedMXSA)
    state["LdsNumElementsAlignedB"] = int(ldsNumBytesAlignedB)
    state["LdsNumElementsAlignedMXSB"] = int(ldsNumBytesAlignedMXSB)
    state["LdsNumElementsAlignedMetadata"] = int(ldsNumBytesAlignedMetadata)

    state["LdsOffsetA"] = 0

    # Per-tensor PrefetchGlobalRead ("Decouple PGR").
    decouplePGR, pgrA, pgrB = pgrLevelsForTensors(state)
    numLdsBlkA = ldsBlocksForPgrLevel(pgrA)
    numLdsBlkB = ldsBlocksForPgrLevel(pgrB)
    # Divergent block counts take the owner-grouped LDS layout; equal counts keep
    # legacy's, which makes them byte-identical kernels.
    dcpDivergent = decouplePGR and numLdsBlkA != numLdsBlkB
    if clusterEnabled(state["ClusterDim"]) and dcpDivergent:
      reject(state, printRejectionReason,
             "PrefetchGlobalReadA/B: ClusterDim != [1, 1] is incompatible with "
             "divergent LDS block counts (A=%u, B=%u); use an equal pair"
             % (numLdsBlkA, numLdsBlkB))
      return
    if decouplePGR:
      if not tdmBothTensors(state):
        reject(state, printRejectionReason,
               "PrefetchGlobalReadA/B: decoupled prefetch requires TDMInst=3; "
               "got TDMInst=%u for PrefetchGlobalReadA=%u and PrefetchGlobalReadB=%u"
               % (state["TDMInst"], pgrA, pgrB))
        return
      # A mismatch means a later rule changed the scalar after the pin.
      pgrSkeleton = min(max(pgrA, pgrB), min(numLdsBlkA, numLdsBlkB))
      if state["PrefetchGlobalRead"] != pgrSkeleton:
        reject(state, printRejectionReason,
               "PrefetchGlobalReadA/B: PrefetchGlobalRead=%u does not match %u pinned "
               "by PGRA=%u (%u blocks) and PGRB=%u (%u blocks)"
               % (state["PrefetchGlobalRead"], pgrSkeleton, pgrA, numLdsBlkA,
                  pgrB, numLdsBlkB))
        return
      if state["ProblemType"]["Sparse"]:
        reject(state, printRejectionReason, "PrefetchGlobalReadA/B: Sparse is not supported")
        return
      if state["DirectToLdsA"] or state["DirectToLdsB"]:
        reject(state, printRejectionReason, "PrefetchGlobalReadA/B: DirectToLds is not supported")
        return
      if state["DirectToVgprA"] or state["DirectToVgprB"]:
        reject(state, printRejectionReason, "PrefetchGlobalReadA/B: DirectToVgpr is not supported")
        return
      if state["UseSubtileImpl"]:
        reject(state, printRejectionReason, "PrefetchGlobalReadA/B: UseSubtileImpl is not supported")
        return
      if state.get("PrefetchAcrossPersistent", 0):
        reject(state, printRejectionReason, "PrefetchGlobalReadA/B: PrefetchAcrossPersistent is "
               "not supported; its next-tile group over-fills the thin tensor")
        return
      if state["1LDSBuffer"] == 1 and max(numLdsBlkA, numLdsBlkB) > 1:
        reject(state, printRejectionReason, "PrefetchGlobalReadA/B: 1LDSBuffer=1 allows one LDS "
               "block per tensor, but PGRA=%u and PGRB=%u ask for %u and %u; use 1LDSBuffer=0"
               % (pgrA, pgrB, numLdsBlkA, numLdsBlkB))
        return
      if numLdsBlkA != numLdsBlkB:
        if isPersistent(state):
          reject(state, printRejectionReason,
                 "PrefetchGlobalReadA/B: divergent LDS blocks (A=%u, B=%u) give the two "
                 "groups different strides, so the persistent tail cannot normalize LDS to "
                 "buffer 0" % (numLdsBlkA, numLdsBlkB))
          return
        dcpUnsupported = divergentPairUnsupportedReason(state)
        if dcpUnsupported:
          reject(state, printRejectionReason,
                 "PrefetchGlobalReadA/B: divergent LDS blocks (A=%u, B=%u) need a "
                 "single-buffered fill slot: %s"
                 % (numLdsBlkA, numLdsBlkB, dcpUnsupported))
          return
        dcpGate = decoupledThickGateRelaxation(state)
        if dcpGate is not None and dcpGate.mechanism == DCP_THICK_GATE_TEXT and \
           not state["_StinkyTofuOptLevel"]:
          reject(state, printRejectionReason,
                 "PrefetchGlobalReadA/B: the %s grouping relaxes the thick tensor's gate in "
                 "the emitted text, which needs _StinkyTofuOptLevel=3; ScheduleIterAlg=%u "
                 "derives %u. Use ScheduleIterAlg=4"
                 % (tdmGroupingName(state), state["ScheduleIterAlg"],
                    state["_StinkyTofuOptLevel"]))
          return
      if decoupledOneBlockBoth(state):
        reject(state, printRejectionReason,
               "PrefetchGlobalReadA/B: PGRA=%u and PGRB=%u leave both tensors on one LDS "
               "block; raise one to 2" % (pgrA, pgrB))
        return

    # check for auto DtlPlusLdsBuf
    if state["DtlPlusLdsBuf"] == -1:
      if state["PrefetchGlobalRead"] > 2:
        state["DtlPlusLdsBuf"] = 1
      else:
        state["DtlPlusLdsBuf"] = 0
    # disable DtlPlusLdsBuf if not applicable
    if state["DtlPlusLdsBuf"]:
      # DTLA + DTLB only
      if not(state["DirectToLdsA"] and state["DirectToLdsB"]):
        state["DtlPlusLdsBuf"] = 0
      # PGR>=2 only
      if state["PrefetchGlobalRead"] < 2:
        state["DtlPlusLdsBuf"] = 0
      # SIA==3 only
      if state["_ScheduleIterAlg"] != 3:
        state["DtlPlusLdsBuf"] = 0
      # restrict feature combinations
      if state["DtlPlusLdsBuf"]:
        # force 1LDSBuffer = 0
        state["1LDSBuffer"] = 0

    # disable TDMPlusLdsBuf if not applicable. TDMPlusLdsBuf asks for PGR+1 (3) LDS
    # buffers for PGR2 without requiring DirectToLds. -1 (auto) is still unresolved
    # after this block; it is settled by the MaxLDS check further below.
    if state["TDMPlusLdsBuf"] != 0:
      if not (state["enableTDMA"] and state["enableTDMB"]) or state["PrefetchGlobalRead"] != 2:
        state["TDMPlusLdsBuf"] = 0
      # PAP saves and restores the TDM LDS bank through a single bit in
      # SkPrefetchPrimed, which cannot name three buffers. PAP implies StreamK==3,
      # so plain StreamK keeps the extra buffer and only PAP falls back to two.
      if state["PrefetchAcrossPersistent"]:
        state["TDMPlusLdsBuf"] = 0
      if state["_ScheduleIterAlg"] != 0:
        if  state["TDMPlusLdsBuf"] == 1:
          reject(state, printRejectionReason, "TDMPlusLdsBuf is not supported with ScheduleIterAlg != 0")
          return
        state["TDMPlusLdsBuf"] = 0
      # The third buffer needs something that orders the ring across waves. UseLoopModel models
      # a ring of any depth; on the legacy path the GIR frame contract orders it where
      # girFrameSupports holds. Memory tokens name a fixed buffer and cannot, so every other
      # kernel keeps 2 buffers, as library logic that selected a triple kernel expects. -1 is
      # truthy here, so leaving an uncovered auto unresolved would take a buffer nothing asked for.
      if not state.get("UseLoopModel", False) and not girFrameSupports(state, decouplePGR):
        state["TDMPlusLdsBuf"] = 0
      # FlipNegate cannot use the third buffer (_wmmaHiPrecRejectReason): auto keeps two.
      if state["TDMPlusLdsBuf"] == -1 and state["WmmaHiPrec"] == "FlipNegate":
        state["TDMPlusLdsBuf"] = 0
      # Keep two buffers for explicit interleave and the auto WTCA trial.
      autoWTCA = state["LDSSegmentInterleave"] == -1 and state.get("_WaveTileContiguousA", False)
      if (state["TDMPlusLdsBuf"] == -1 and not state.get("UseLoopModel", False)
          and (state["LDSSegmentInterleave"] in (1, 2) or autoWTCA)):
        state["TDMPlusLdsBuf"] = 0

    if decouplePGR and state["1LDSBuffer"] == -1:
      # Resolve before a later rule can force 1LDSBuffer=1 over the per-tensor layout.
      state["1LDSBuffer"] = 0

    # Here, 1LDSBuffer == -1 is not resolved yet.
    # (cannot move 1LDSBuffer==-1 resolution code above because of referring ldsNumBytesAB)
    # Assuming larger buffer here
    numLdsBlk = 1 if state["1LDSBuffer"] == 1 else 2
    if state["PrefetchGlobalRead"] >= 3:
      # PGR>=3, number of LDS Block is set to PGR
      numLdsBlk = state["PrefetchGlobalRead"]
      # force 1LDSBuffer = 0
      state["1LDSBuffer"] = 0
    if state["PrefetchGlobalRead"] >= 2 and state["DtlPlusLdsBuf"]:
      # PGR>=2 + DtlPlusLdsBuf case, try to allocate PGR+1 LDSBlk to schedule GR over barrier
      numLdsBlk = state["PrefetchGlobalRead"] + 1
    if state["PrefetchGlobalRead"] == 2 and state["TDMPlusLdsBuf"]:
      # PGR2 + TDMPlusLdsBuf case, allocate PGR+1 (3) LDSBlk to schedule GR over barrier
      # (same as DtlPlusLdsBuf but without the DirectToLds requirement)
      numLdsBlk = state["PrefetchGlobalRead"] + 1
    elif decouplePGR and not dcpDivergent and state["PrefetchGlobalRead"]:
      # TDM has no VGPR staging buffer, so the per-tensor block count is the count.
      numLdsBlk = numLdsBlkA
    if dcpDivergent:
      # The owner-grouped layout replaces the single shared buffer.
      state["1LDSBuffer"] = 0

    def setLdsOffsets(offsetBlk, numLdsBlk, ldsNumBytesB):
      if numLdsBlk <= 1:
        # 1LDSBuffer case, use 2 to calculate ldsNumBytesAB
        numLdsBlk = 2
      state["LdsOffsetA_Blk"] = offsetBlk
      state["LdsOffsetMXSA_Blk"] = state["LdsOffsetA_Blk"] + state["LdsNumElementsAlignedA"]
      state["LdsOffsetMXSB_Blk"] = state["LdsOffsetMXSA_Blk"] + state["LdsNumElementsAlignedMXSA"]
      state["LdsOffsetMetadata_Blk"] = state["LdsOffsetMXSB_Blk"] + state["LdsNumElementsAlignedMXSB"]
      state["LdsOffsetB_Blk"] = state["LdsOffsetMetadata_Blk"] + state["LdsNumElementsAlignedMetadata"]
      ldsNumBytesAB = (numLdsBlk - 2) * offsetBlk + state["LdsOffsetB_Blk"] + ldsNumBytesB
      return ldsNumBytesAB

    def setLdsOffsetsDecoupled(ldsNumBytesB):
      # nBlkA x [A|MXSA] with stride blkA, then nBlkB x [MXSB|B] with stride blkB.
      # Sparse is rejected for decoupled PGR, so there is no metadata segment.
      # Packed, with no power-of-two round-up: legacy padded for the xor swap.
      nBlkA = numLdsBlkA
      nBlkB = numLdsBlkB
      spanA = state["LdsOffsetA"] + state["LdsNumElementsAlignedA"] + state["LdsNumElementsAlignedMXSA"]
      blkA = spanA
      baseB = nBlkA * blkA
      offBinB = state["LdsNumElementsAlignedMXSB"]
      blkB = offBinB + ldsNumBytesAlignedB
      state["LdsOffsetMXSB"] = baseB
      state["LdsOffsetB"] = baseB + offBinB
      state["LdsOffsetBlkA"] = blkA
      state["LdsOffsetBlkB"] = blkB
      # No metadata segment: drop the legacy offset pointing into the A group.
      state.pop("LdsOffsetMetadata", None)
      # A one-block group has no valid second base; omit the key so misuse fails.
      for _key, _base, _stride, _copies in (
          ("LdsOffsetMXSA_Blk",     state["LdsOffsetMXSA"],     blkA, nBlkA),
          ("LdsOffsetMXSB_Blk",     state["LdsOffsetMXSB"],     blkB, nBlkB),
          ("LdsOffsetB_Blk",        state["LdsOffsetB"],        blkB, nBlkB)):
        if _copies >= 2:
          state[_key] = _base + _stride
        else:
          state.pop(_key, None)
      # LdsOffsetA_Blk stays legacy's whole-block swap stride for the consumers
      # that still read it; telling the two groups apart needs LdsOffsetBlkA/B.
      state["LdsOffsetA_Blk"] = blkB if nBlkB > 1 else blkA
      # Tail uses the unaligned B size, matching the legacy total's convention.
      lastB = baseB + (nBlkB - 1) * blkB + offBinB + ldsNumBytesB
      return max(lastB, nBlkA * blkA)

    state["ldsNumBytesA"] = ldsNumBytesA
    state["ldsNumBytesB"] = ldsNumBytesB
    state["ldsNumBytesMXSA"] = ldsNumBytesMXSA
    state["ldsNumBytesMXSB"] = ldsNumBytesMXSB
    state["ldsNumBytesMetadata"] = ldsNumBytesMetadata

    state["LdsOffsetA"] = 0
    state["LdsOffsetMXSA"] = state["LdsOffsetA"] + state["LdsNumElementsAlignedA"]
    state["LdsOffsetMXSB"] = state["LdsOffsetMXSA"] + state["LdsNumElementsAlignedMXSA"]
    state["LdsOffsetMetadata"] = state["LdsOffsetMXSB"] + state["LdsNumElementsAlignedMXSB"]
    state["LdsOffsetB"] = state["LdsOffsetMetadata"] + state["LdsNumElementsAlignedMetadata"]
    _oneLdsBufAtEval = state["1LDSBuffer"]   # may still be -1 (auto) here; resolved to 0/1 below
    _segRes = segIntEval(state)
    _segApplicable = _segRes["applicable"]                   # resolved below
    state["LDSSegInterleaveOffsets"] = _segRes["offsets"]    # consumed by emit sites when applied
    _segAligned = _segRes["applicable"] and _segRes["aligned"]
    _segReason = _segRes["reason"]                           # why not applied (may change if budget disables aligned)
    # Keep dcpDivergent local: serializing it would change every solution's key set.
    # KernelWriterAssembly._dcpDivergent re-derives it from PGRA/PGRB.
    if dcpDivergent:
      # Segment interleave is not combined with the owner-grouped layout yet.
      _segApplicable = False
      _segAligned = False
      _segReason = "not supported with PrefetchGlobalReadA/B"
      ldsNumBytesAB = setLdsOffsetsDecoupled(ldsNumBytesB)
      # Packed layout has no power-of-two swap stride, so force StoreSwapAddr.
      state["StoreSwapAddr"] = True
    elif state["PrefetchGlobalRead"]:
      offsetBlk = state["LdsOffsetB"] + ldsNumBytesAlignedB
      # Aligned interleave grows the per-buffer block; keep it only if it still double-buffers
      # within MaxLDS, else disable (a too-tight forced kernel is rejected below, not run baseline).
      # Contiguous A/B use the paired-buffer budget checked below.
      if _segAligned and not (state.get("_WaveTileContiguousA") or state.get("_WaveTileContiguousB")):
        _ok, _inflated = segAlignedBudget(_segRes["blockSpan"], numLdsBlk, offsetBlk, state["MaxLDS"])
        if _ok:
          offsetBlk = _inflated   # already a power of two -> roundup below is a no-op
        else:
          _segApplicable = False
          _segAligned = False
          _segReason = "aligned needs more LDS than MaxLDS"
      roundupOffsetBlk = int(2**(math.ceil(math.log(offsetBlk, 2)))) if offsetBlk > 0 else 0

      if not isaInfoMap[isa].asmCaps["HasWMMA"]:
        state["StoreSwapAddr"] = (state["PrefetchGlobalRead"] == 2) and \
          (state["1LDSBuffer"] == 0) and numLdsBlk == 2 and \
          (offsetBlk + roundupOffsetBlk) > state["MaxLDS"]
      else:
        state["StoreSwapAddr"] = offsetBlk > 0 and (state["1LDSBuffer"] != 1) and \
          (offsetBlk + int(2**(math.ceil(math.log(offsetBlk, 2)))) > state["MaxLDS"])

      if offsetBlk > 0 and not state["StoreSwapAddr"] and not state["UseSubtileImpl"] and numLdsBlk == 2:
        # Rounds offsetBlk to a power of two to enable inlining {s,v}_xor constants for swapping offsets
        # skip ceiling to nearest power of two for numLdsBlk>=3
        offsetBlk = roundupOffsetBlk

      ldsNumBytesAB = setLdsOffsets(offsetBlk, numLdsBlk, ldsNumBytesB)
      if _segAligned:
        # setLdsOffsets assumes an [A|B] span, but aligned spreads A1 a segment further,
        # so reserve the real per-buffer span (max() never shrinks the baseline).
        ldsNumBytesAB = max(ldsNumBytesAB, (numLdsBlk - 1) * offsetBlk + _segRes["blockSpan"])
      # decrement numLdsBlk for DtlPlusLdsBuf if it exceeds MaxLDS
      # PGR 2 case, reject kernel (need to use StoreSwapAddr in that case)
      if state["DtlPlusLdsBuf"] and ldsNumBytesAB > state["MaxLDS"]:
        numLdsBlk -= 1
        # continue with original logic for PGR2 + numLdsBlk==2
        if state["PrefetchGlobalRead"] == 2:
          if  (offsetBlk + roundupOffsetBlk) > state["MaxLDS"]:
            state["StoreSwapAddr"] = True
          else:
            offsetBlk = roundupOffsetBlk
        # re-calculate LDS size with numLdsBlk==2
        ldsNumBytesAB = setLdsOffsets(offsetBlk, numLdsBlk, ldsNumBytesB)
        # unset DtlPlusLdsBuf
        state["DtlPlusLdsBuf"] = 0
      if state["TDMPlusLdsBuf"] == -1:
        if ldsNumBytesAB > state["MaxLDS"]:
          numLdsBlk -= 1
          # continue with original logic for PGR2 + numLdsBlk==2, mimic the original StoreSwapAddr logic
          # The power-of-two rounding above is skipped for numLdsBlk>=3, so it has to
          # happen here: at 2 buffers without StoreSwapAddr the swap is an xor by
          # LdsOffsetA_Blk, which is only correct for a power of two.
          if offsetBlk > 0 and (state["1LDSBuffer"] != 1) and \
              (offsetBlk + int(2**(math.ceil(math.log(offsetBlk, 2)))) > state["MaxLDS"]):
            state["StoreSwapAddr"] = True
          else:
            offsetBlk = roundupOffsetBlk
          # re-calculate LDS size with numLdsBlk==2
          ldsNumBytesAB = setLdsOffsets(offsetBlk, numLdsBlk, ldsNumBytesB)
          # unset TDMPlusLdsBuf
          state["TDMPlusLdsBuf"] = 0
        else:
          state["TDMPlusLdsBuf"] = 1
    else:
      ldsNumBytesAB = state["LdsOffsetB"] + ldsNumBytesB
    state["NumLdsBlk"] = numLdsBlk
    # 3+ LDS buffers rebuild LocalReadAddr from one LocalReadAddrOrig, which the
    # per-vector 2D MXS phase addresses do not have.
    if numLdsBlk >= 3:
      for mxTc in ("MXSA", "MXSB"):
        if state["ProblemType"]["MXBlock%s" % mxTc[-1]] and mxFreePhase(state, mxTc):
          reject(state, printRejectionReason,
                 "%s 2D workgroup phase (MacroTile not aligned to MXBlockFree) does not support "
                 "%u LDS buffers" % (mxTc, numLdsBlk))
          return

    if state.get("UseLoopModel", False) and state["PrefetchGlobalRead"] > numLdsBlk:
      reject(state, printRejectionReason,
             "UseLoopModel requires the LDS ring to be at least as deep as the prefetch: "
             "PrefetchGlobalRead=%d > NumLdsBlk=%d, so the prologue's chunk %d overwrites the "
             "buffer chunk 0 is still waiting to be read from (paper 2.4 S >= delta).  TDM writes "
             "LDS directly, so unlike the G2L path these two depths are the same quantity."
             % (state["PrefetchGlobalRead"], numLdsBlk, numLdsBlk))
      return

    # Defer resolving if the oracle only blocked on an unresolved 1LDSBuffer(-1) (resolved later, then re-evaluated).
    _segRequested = state["LDSSegmentInterleave"]
    _segEnabled = 2 if _segRequested == 2 else 1
    _segDeferForBuf = _oneLdsBufAtEval == -1 and _segReason == "needs 1LDSBuffer==0"
    if not _segDeferForBuf:
      # Preserve the selected priority for naming and solution round trips.
      state["LDSSegmentInterleave"] = _segEnabled if _segApplicable else 0
      if _segRequested in (1, 2) and not _segApplicable:
        reject(state, printRejectionReason, "LDSSegmentInterleave=%d requested but not applicable: %s" % (_segRequested, _segReason))

    # lds buffer size for reduction
    # if User want to control the LDS usage, we may open this para in the future
    ldsNumBytesReduction = state["LocalSplitU"] * state["MacroTile0"] * state["MacroTile1"] * int(state["ProblemType"]["ComputeDataType"].numBytes()) if state["LocalSplitU"] > 1 else 0
    state["LocalSplitUReuseLDS"] = 1
    state["LdsOffsetLSU"] = 0
    if ldsNumBytesReduction > state["MaxLDS"]:
      state["LocalSplitUReuseLDS"] = math.ceil(ldsNumBytesReduction / state["MaxLDS"])
      # reserve all the LDS to LSU.
      ldsNumBytesReduction = state["MaxLDS"]

    # lds max occupancy
    # MaxOccupancy counts workgroups per CU (CDNA) / per WGP (RDNA), so the floor must divide
    # the same pool getOccupancy does: gfx11 shares one 128 KB pool per WGP (2x DeviceLDS).
    ldsPoolOccupancy = (2 if isaInfoMap[isa].archCaps["SharesLdsPoolAcrossWGP"] else 1) * isaInfoMap[isa].archCaps["DeviceLDS"]
    ldsSizeOccupancy = ldsPoolOccupancy // state["MaxOccupancy"]
    ldsNumBytesOccupancy = ldsSizeOccupancy


    if state["EnableMatrixInstruction"]:
      if state["DirectToLds"] and state["1LDSBuffer"]:
        reject(state, printRejectionReason, "1LDSBuffer must be 0 for directToLds")

    if state["1LDSBuffer"] == -1:
      if ldsNumBytesAB  <= max(ldsSizeOccupancy,32768) or \
          (state["ProblemType"]["ComputeDataType"].numBytes() * state["MacroTile0"] * state["MacroTile1"] > 32768*4 and \
            not (ldsNumBytesAB > isaInfoMap[isa].archCaps["DeviceLDS"])):
        state["1LDSBuffer"] = 0
      else:
        state["1LDSBuffer"] = 1

    if _segDeferForBuf:
      # Re-evaluate after 1LDSBuffer resolves. Non-TDMSplit tight layouts still need the paired
      # eligibility and capacity checks below. An aligned result needs LDS not reserved above,
      # so a forced request is rejected rather than run as baseline.
      _segRes2 = segIntEval(state)
      if _segRes2["applicable"] and not _segRes2["aligned"]:
        state["LDSSegInterleaveOffsets"] = _segRes2["offsets"]
        state["LDSSegmentInterleave"] = _segEnabled
      else:
        state["LDSSegmentInterleave"] = 0
        if _segRequested in (1, 2):
          _segReason2 = "aligned needs LDS reserved before 1LDSBuffer resolution" \
            if _segRes2["applicable"] else _segRes2["reason"]
          reject(state, printRejectionReason, "LDSSegmentInterleave=%d requested but not applicable: %s" % (_segRequested, _segReason2))

    # AFTER both resolution points, so the final value is the one tested.  LDSSI's components
    # partition the FREE axis, so it can only express a free-axis split; a DU split's regions are
    # K-ranges inside a component and the segment stride is not their step.
    _splitReason = segmentInterleaveSplitRejection(state)
    if _splitReason is not None:
      reject(state, printRejectionReason, _splitReason)
      return

    if state["1LDSBuffer"]:
      if not state["PrefetchGlobalRead"]:
        reject(state, printRejectionReason, "PGR=0 already use 1 LDS buffer only")
      # Should be able to support as long as NO scheduleLocalWrite
      if (not state["_ScheduleIterAlg"] == 2) and (not state["_ScheduleIterAlg"] == 3) and (state["ScheduleLocalWrite"]):
        reject(state, printRejectionReason, "1LDSBuffer only support SIA2 or SIA3, or SIA1 without SLW")
      state["LdsOffsetA"] = 0
      state["LdsOffsetMXSA"] = state["LdsOffsetA"] + state["LdsNumElementsAlignedA"]
      state["LdsOffsetB"] = state["LdsOffsetMXSA"] + state["LdsNumElementsAlignedMXSA"]
      state["LdsOffsetMXSB"] = state["LdsOffsetB"] + state["LdsNumElementsAlignedB"]
      state["LdsOffsetMetadata"] = state["LdsOffsetMXSB"] + state["LdsNumElementsAlignedMXSB"]
      ldsNumBytesAB = state["LdsOffsetMetadata"] + ldsNumBytesMetadata
      state["StoreSwapAddr"] = False

    # HalfPLR disables pointer expansion; resolve this before choosing the paired
    # layout so rotation on/off uses the same buffering policy.
    if state["_HalfPLR"]:
      state["ExpandPointerSwap"] = False

    # Resolve paired placement before LDS occupancy, epilogue reuse and MaxLDS checks.
    if state["LDSSegmentBRotate"]:
      _bRotReason = segBRotateReason(state)
      if _bRotReason is not None:
        reject(state, printRejectionReason, "LDSSegmentBRotate: %s" % _bRotReason)
        return
    if state.get("LDSSegmentARotate"):
      _aRotReason = segARotateReason(state)
      if _aRotReason is not None:
        reject(state, printRejectionReason, "LDSSegmentARotate: %s" % _aRotReason)
        return
    # Derivation expands the TDMSplit shorthand into TDMSplitA/B and leaves the scalar in place.
    # Either spelling is a split; the paired layout does not support one.
    _tdmSplit = bool(state.get("TDMSplit")) or TDMSplit.any_split(state)
    # Tight layouts pair each component's ping/pong buffers when supported. Persistent
    # kernels retain their existing unpaired interleave if pairing is unavailable;
    # those that cannot afford the swap-mask SGPRs skip the attempt entirely.
    _pairedCapacityExceeded = False
    if state["LDSSegmentInterleave"] in (1, 2) and not _tdmSplit and (not _segAligned or state.get("_WaveTileContiguousA") or state.get("_WaveTileContiguousB")) \
        and not (isPersistent(state) and segPersistentKeepsUnpaired(state)):
      if state["LDSSegInterleaveOffsets"].get("rotateAB"):
        _pairedReason = "the LDSSegmentARotate layout is aligned only"
      else:
        _pairedReason = None if state["LDSSegmentBRotate"] else segPairedReason(state)
      if _pairedReason is None:
        _pairedOffsets = segPairedOffsets(state)
        _pairedCapacityExceeded = _pairedOffsets is None
        _pairedReason = "layout exceeds MaxLDS" if _pairedOffsets is None else segPairedLayoutReason(state, _pairedOffsets)
      if _pairedReason is None:
        state["LDSSegInterleaveOffsets"] = _pairedOffsets
        state["StoreSwapAddr"] = True
        ldsNumBytesAB = _pairedOffsets["pairedUsedBytes"]
      elif state["LDSSegmentBRotate"] or state.get("LDSSegmentARotate") or _segRequested == 2 or (_segRequested == 1 and not isPersistent(state)):
        # WTCB always requires pairing, including on persistent kernels.
        _parameter = "LDSSegmentBRotate" if state["LDSSegmentBRotate"] else \
          "LDSSegmentARotate" if state.get("LDSSegmentARotate") else f"LDSSegmentInterleave={_segRequested}"
        if _pairedCapacityExceeded:
          state["ValidDepthU"] = False  # A smaller DepthU may fit the paired buffers.
        reject(state, printRejectionReason, "%s requires paired LDS placement: %s" % (_parameter, _pairedReason))
        return
      elif not isPersistent(state):
        # Non-persistent auto mode disables interleave when pairing fails. Persistent
        # kernels keep the unpaired interleave offsets, swaps and byte count above.
        state["LDSSegmentInterleave"] = 0
    # Contiguous A/B skip the aligned unpaired buffer-stride reservation above.
    # Reject both a failed pairing attempt and persistent paths that skip it.
    if (state.get("_WaveTileContiguousA") or state.get("_WaveTileContiguousB")) and state["LDSSegmentInterleave"] in (1, 2) \
        and not state["LDSSegInterleaveOffsets"].get("pairedBuffers"):
      if _pairedCapacityExceeded:
        state["ValidDepthU"] = False
      reject(state, printRejectionReason,
             "_WaveTileContiguous%s with LDSSegmentInterleave requires paired LDS buffers; "
             "unpaired fallback is not supported" % ("B" if state.get("_WaveTileContiguousB") else "A"))
      return
    # Likewise tight B rotation, which persistent MX kernels with shadow init reach unpaired.
    if state["LDSSegmentBRotate"] and not _segAligned \
        and not state["LDSSegInterleaveOffsets"].get("pairedBuffers"):
      reject(state, printRejectionReason,
             "LDSSegmentBRotate on a tight layout requires paired LDS buffers; "
             "persistent MX kernels need ForceDisableShadowInit")
      return
    if state["LDSSegmentInterleave"] == 0 and not _tdmSplit:
      state["LDSSegInterleaveOffsets"] = {}

    # lds size is the greater of the two
    if layoutInfo is not None:
      layoutInfo["ldsBytesAB"] = ldsNumBytesAB
    ldsNumBytes = max(ldsNumBytesAB, ldsNumBytesReduction, ldsNumBytesOccupancy)
    # With PAP the next tile's prefetched A/B banks are live while the epilogue
    # runs, so the LocalSplitU reduction scratch, which otherwise starts at LDS 0,
    # is placed after every compute bank instead of overlapping them.
    if state["PrefetchAcrossPersistent"] and state["LocalSplitU"] > 1:
      if state["LocalSplitUReuseLDS"] > 1:
        reject(state, printRejectionReason,
               "PrefetchAcrossPersistent with LocalSplitU needs the whole reduction in LDS (LocalSplitUReuseLDS=%u)"
               % state["LocalSplitUReuseLDS"])
        return
      state["LdsOffsetLSU"] = int(math.ceil(ldsNumBytesAB / 16) * 16)
      ldsNumBytes = max(state["LdsOffsetLSU"] + ldsNumBytesReduction, ldsNumBytesOccupancy)

    if state["NumElementsPerBatchStore"] == -1:
      if ldsNumBytes > 32768 or \
          state["ProblemType"]["ComputeDataType"].numBytes() * state["MacroTile0"] * state["MacroTile1"] > 32768*4:
        state["NumElementsPerBatchStore"] = 0
        state["StorePriorityOpt"] = False
        state["StoreSyncOpt"] = 0
        state["GroupLoadStore"] = False
      else:
        state["NumElementsPerBatchStore"] = 16 if not state["ProblemType"]["DataType"].numBytes() == 8 else 1

    # Mbsk prefetch optimization
    if state["_GlobalAccumulation"] != 'MultipleBufferSingleKernel' and state["AdaptiveGemmGSUA"] == 0:
        state["MbskPrefetchMethod"] = 0
    elif state["MbskPrefetchMethod"] == -1:
      numStoreElements = state["NumElementsPerThread"] // state["StoreVectorWidth"]
      state["MbskPrefetchMethod"] = 1 if numStoreElements >= 4 else 0
    if state["MbskPrefetchMethod"] == 1:
      state["NumMbskPrefetchElements"] = 16
      storeRegs = state["StoreVectorWidth"] * state["ProblemType"]["ComputeDataType"].numRegisters()
      # exceed 16*4 = 64 VPGRs
      if storeRegs > 4:
        state["NumMbskPrefetchElements"] //= storeRegs // 4
      if state["NumElementsPerBatchStore"] == 0 or state["NumElementsPerBatchStore"] > state["NumMbskPrefetchElements"]:
          state["NumElementsPerBatchStore"] = state["NumMbskPrefetchElements"]

    if state["StoreRemapVectorWidth"] == -1:
      state["StoreRemapVectorWidth"] = _resolveStoreRemapVectorWidth(state)

      if not state["SourceSwap"]:
        if not state["StoreRemapVectorWidth"]:
          reject(state, printRejectionReason, "reject to reduce number of kernels")
        elif state["VectorWidthA"] > 1:
          reject(state, printRejectionReason, "reject to reduce number of kernels")

    # GuaranteeNoPartial
    # UseSubtileImpl does its own edge masking (see Components/Subtile), so mark
    # loads non-partial to skip the classic graShift path.
    if state["ProblemType"]["TLUA"] and not state["UseSubtileImpl"]:
      state["GuaranteeNoPartialA"] = state["AssertFree0ElementMultiple"]%state["GlobalReadVectorWidthA"]==0
    else:
      state["GuaranteeNoPartialA"] = True

    if state["ProblemType"]["TLUB"] and not state["UseSubtileImpl"]:
      state["GuaranteeNoPartialB"] = state["AssertFree1ElementMultiple"]%state["GlobalReadVectorWidthB"]==0
    else:
      state["GuaranteeNoPartialB"] = True

    state["GuaranteeNoPartialMetadata"] = False if state["ProblemType"]["Sparse"] else True

    # GuaranteeNoPartial skips graShift (KernelWriter.py, "global read addresses: shift")
    # and permits _UseSgprForGRO, both on the assumption that BufferLoad gives a
    # hardware bounds check. global_load_tr has no num_records field, so that
    # assumption does not hold for it: the free-dim overhang then reads past the
    # tensor (page fault), and the dropped soffset in chooseGlobalRead's tr branch
    # makes every transpose load address the same element (wrong results).
    # Reachable only by tuning with AssertFree{0,1}ElementMultiple >= GRVW; no
    # shipped solution does. Reject rather than mis-generate.
    for tc in ("A", "B"):
      if state["enableGLTr%s"%tc] and state["GuaranteeNoPartial%s"%tc]:
        reject(state, printRejectionReason, "enableGLTr%s with GuaranteeNoPartial%s: "
               "global_load_tr has no hardware bounds check, so AssertFree%uElementMultiple "
               "must not remove graShift"%(tc, tc, 0 if tc == "A" else 1))
        return

    if state["StoreRemapVectorWidth"]:
      if state["SourceSwap"]:
        reject(state, printRejectionReason, "SourceSwap not compatible with StoreRemap")
        return
      if state["VectorWidthA"] > 1 or state["VectorWidthB"] > 1:
        reject(state, printRejectionReason, "VW>1 not compatible with StoreRemap")
        return

    # Sparse problem
    if state["ProblemType"]["Sparse"]:
      if state["DirectToLdsA"] or state["DirectToLdsB"] or state["DirectToLdsMetadata"]:
        if state["ExpandPointerSwap"]:
          reject(state, printRejectionReason, "Sparse + DirectToLds + ExpandPointerSwap=1 currently unsupported")
          return False
        if state["PrefetchGlobalRead"] == 1:
          reject(state, printRejectionReason, "Sparse + DirectToLds + PrefetchGlobalRead=1 currently unsupported")
          return False

      # if state["PrefetchGlobalRead"] and not state["ExpandPointerSwap"]:
      #   reject(state, printRejectionReason, "Sparse A kernel only support PGR with EPS=1.")
      #   return
      if not isaInfoMap[isa].asmCaps["HasSWMMAC"] and state["EnableMatrixInstruction"] and state["MIArchVgpr"]:
        reject(state, printRejectionReason, "Current ISA does not support MIArchVgpr in Sparse kernels.")
        return
      state["AssertSummationElementMultiple"] = 8

    # check if need to use lds init Acc vgprs
    state["LdsInitCVgprs"] = False
    if isaInfoMap[isa].archCaps["HasAccCD"] and \
         state["EnableMatrixInstruction"] and state["StorePriorityOpt"] and \
         state["ProblemType"]["DataType"].isDouble():
      state["LdsInitCVgprs"] = True

    # Resolve InitCIterWmma (-1=auto, 0=disable, 1=force enable).
    autoInitCIterWmma = state["EnableMatrixInstruction"] and not state["LdsInitCVgprs"] \
                        and not state["ForceUnrollSubIter"] \
                        and not state["ProblemType"]["DataType"].isComplex() \
                        and not state["ProblemType"]["Sparse"] \
                        and state["ProblemType"]["NumIndicesSummation"] == 1 \
                        and isaInfoMap[isa].asmCaps.get("HasWMMA_AccImmZero", False)
    if state["InitCIterWmma"] == -1:
      state["InitCIterWmma"] = 1 if autoInitCIterWmma else 0
    elif state["InitCIterWmma"] == 1 and not autoInitCIterWmma:
      reject(state, printRejectionReason,
             "InitCIterWmma=1 requires EnableMatrixInstruction/HasWMMA_AccImmZero, single summation index, and not LdsInitCVgprs/ForceUnrollSubIter/Complex/Sparse")
      return

    if state["WmmaHiPrec"]:
      hiPrecReason = _wmmaHiPrecRejectReason(state)
      if hiPrecReason:
        reject(state, printRejectionReason, "WmmaHiPrec: %s" % hiPrecReason)
        return

    # force MIArchVgpr when using WMMA
    if state["EnableMatrixInstruction"] and isaInfoMap[isa].asmCaps["HasWMMA"]:
      state["MIArchVgpr"] = True

    if state["MIArchVgpr"]:
      if not state["EnableMatrixInstruction"]:
        reject(state, printRejectionReason, "MIArchVgpr only support for MatrixInstruction")
        return

      if isaInfoMap[isa].asmCaps["HasMFMA"]:
        if not (state["ProblemType"]["ComputeDataType"].isDouble() or \
                state["ProblemType"]["ComputeDataType"].isSingle() or \
                (state["ProblemType"]["ComputeDataType"].isHalf() and state["ProblemType"]["HighPrecisionAccumulate"]) or \
                state["ProblemType"]["ComputeDataType"].isInt32() or \
                state["ProblemType"]["ComputeDataType"].isComplex()):
          reject(state, printRejectionReason, "MIArchVgpr now only support fp64, fp64c, fp32, fp32c, fp16, int8 MatrixInstruction.")
          return

    #check not support cases and calculate lds resources
    ldsNumBytesRemapC = 0
    if state["StoreRemapVectorWidth"]:
      if not state["EnableMatrixInstruction"]:
        reject(state, printRejectionReason, "storeRemap only support MatrixInstruction kernel")
        return
      if ((state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1) and (state["_GlobalAccumulation"] != 'MultipleBuffer' or state["_GlobalAccumulation"] == 'MultipleBufferSingleKernel')) or \
        ((state["GlobalSplitU"] == 1 or state["GlobalSplitU"] == -1) and state["_GlobalAccumulation"] == 'SingleBuffer'):
        reject(state, printRejectionReason, "storeRemap doesn't support GlobalSplitU yet, except GSU algorithm 2")
        return
      if packedC0 or packedC1:
        reject(state, printRejectionReason, "storeRemap doesn't support packedC0 and packedC1 yet")
        return
      if state["MatrixInstBN"] > 1 and state["MatrixInstN"] == 4:
        reject(state, printRejectionReason, "storeRemap doesn't support MI4x4 multi blocks in N direction yet")
        return
      if not math.log(state["MacroTile0"],2).is_integer():
        reject(state, printRejectionReason, "storeRemap only supports power-of-2 MT0")
        # TODO - this return should be here, but this is a hotfix,
        # Somehow we have a "Validation Failed" kernel in rocBLAS now (SRVW=4 and MT0=96) and this will stop the whole building process
        # Actions: 1. Hotfix, comment out this "return" temporarily for that invalidated kernel
        #          2. Remove / replace that invalidated kernel
        #          3. Put back this return
        #          4. How to design a better way to prevent from invalid kernel in rocBLAS?
        # return

      storeInstMinWidth = 1 # minimum dwordx1
      storeInstMaxWidth = 4 # maximum dwordx4
      srMinVw = max(storeInstMinWidth, int(storeInstMinWidth/state["ProblemType"]["DestDataType"].numRegisters()))
      numReg  = max(state["ProblemType"]["DestDataType"].numRegisters(), state["ProblemType"]["ComputeDataType"].numRegisters())

      srMaxVw = int(storeInstMaxWidth/numReg)
      # FIXME: Add StoreRemapVectorWidthGSU and StoreRemapVectorWidthNonGSU
      while srMaxVw < state["StoreRemapVectorWidth"]:
        state["StoreRemapVectorWidth"] = state["StoreRemapVectorWidth"] // 2
      if srMinVw > state["StoreRemapVectorWidth"] or srMaxVw < state["StoreRemapVectorWidth"]:
        reject(state, printRejectionReason, "StoreRemapVectorWidth %u is not allowed for this data type" % state["StoreRemapVectorWidth"])
        return

      if state["StoreRemapVectorWidth"] * state["WavefrontSize"] < state["MacroTile0"]:
        reject(state, printRejectionReason, "storeRemap: Per wave single global write instruction doesn't enough to write one M column." + \
               " Please use larger StoreRemapVectorWidth.")
        return
      if (state["MacroTile0"]*state["MatrixInstN"])//state["MIWaveGroup"][0] < state["StoreRemapVectorWidth"]*state["WavefrontSize"]:
        reject(state, printRejectionReason, "storeRemap: number elements of lds less than per wave per local read elements." + \
               " Please use smaller StoreRemapVectorWidth.")
        return
      ldsRemapPad = max(state["StoreRemapVectorWidth"],state["MIOutputVectorWidth"])
      ldsNumBytesRemapC = (state["MacroTile0"]+ldsRemapPad)* state["MatrixInstN"] * state["MIWaveGroup"][1]


      computeBytes = state["ProblemType"]["ComputeDataType"].numBytes()
      multiplierGSU = computeBytes
      if state["ProblemType"]["DestDataType"].numBytes() > state["ProblemType"]["DataType"].numBytes():
        # Determine ratio of output to input element size.
        # SRVW remaps output so we need to scale up resources.
        multiplier = state["ProblemType"]["DestDataType"].numBytes()
      else:
        multiplier = state["ProblemType"]["DataType"].numBytes()

      ldsNumBytesRemapCNonGSU = int(ldsNumBytesRemapC * multiplier)
      ldsNumBytesRemapCGSU    = int(ldsNumBytesRemapC * multiplierGSU)
      ldsNumBytesRemapC       = int(ldsNumBytesRemapC * max(multiplier, multiplierGSU))


      #print("ldsNumBytesRemapC=%u" % ldsNumBytesRemapC)

      # if LDS is bound by RemapC (SRVW), then 1LDSBuffer actually doesn't help in SIA3
      # since LDS usage couldn't be reduced
      if state["1LDSBuffer"] and (state["_ScheduleIterAlg"] == 3) and (ldsNumBytes < ldsNumBytesRemapC):
        # TODO- Remove this DataType test condition,
        # Currently we do this test is just because we don't want to affect existing logic in rocBLAS
        if state["ProblemType"]["DataType"].isInt8():
          reject(state, printRejectionReason, "LDS usage is bound be StoreRemap, thus 1LDSBuffer wouldn't have any help. Skip.")
          return

      ldsNumBytes = max(ldsNumBytes, ldsNumBytesRemapC)

    state["LdsOffsetBias"] = 0  # TODO: ldsBiasOffset = ldsNumBytesAB
    state["LdsOffsetBiasNonGSU"] = 0
    state["LdsOffsetBiasGSU"] = 0

    # TODO: Should change name to LdsOffsetEpilogue or something.
    if state["StoreRemapVectorWidth"]:
      state["LdsOffsetBiasNonGSU"] = ldsNumBytesRemapCNonGSU
      state["LdsOffsetBiasGSU"] = ldsNumBytesRemapCGSU
      state["LdsOffsetBias"] = ldsNumBytesRemapC

    # Calcualte the correct LDS usages
    def calcEpilogueTurns(factorDims: List) -> int:
      maxTurn = 0
      divisor = state["SubGroup0"] * state["SubGroup1"]
      for d in factorDims:
        turn = math.ceil(state["MacroTile%d"%d] / divisor)
        maxTurn = max(maxTurn, turn)
      return maxTurn

    # Calc the required LDS
    vecDT = VectorDataTypes()
    biasDim = state["ProblemType"]["UseBias"]
    savDim = scaleAlphaVectorMode(state["ProblemType"]["UseScaleAlphaVec"])
    sAB = state["ProblemType"]["UseScaleAB"] == "Vector"
    # Calc LDS for Bias
    maxTurn = 0
    if biasDim == 1:
      maxTurn = calcEpilogueTurns([0])
    elif biasDim == 2:
      maxTurn = calcEpilogueTurns([1])
    elif biasDim == 3:
      maxTurn = calcEpilogueTurns([0, 1])
    vecDT.bias(0).turn = maxTurn
    vecDT.bias(1).turn = maxTurn

    # Calc LDS for SAV
    maxTurn = 0
    if savDim == 1:
      maxTurn = calcEpilogueTurns([0])
    elif savDim == 2:
      maxTurn = calcEpilogueTurns([1])
    elif savDim == 3:
      maxTurn = calcEpilogueTurns([0, 1])
    vecDT.scaleAlpha(0).turn = maxTurn
    vecDT.scaleAlpha(1).turn = maxTurn

    # Calc LDS for ScaleA, ScaleB
    if sAB:
      vecDT.scaleA.turn = calcEpilogueTurns([0])
      vecDT.scaleB.turn = calcEpilogueTurns([1])

    epilogueSize = 0
    # Bias
    if state["ProblemType"]["UseBias"]:
      # Currently all offsets starts from 0
      if state["ProblemType"]["Gradient"]:
        if state["ProblemType"]["BiasSrc"] == "A":
          tile01 = state["ProblemType"]["Index01A"]
        elif state["ProblemType"]["BiasSrc"] == "B":
          tile01 = state["ProblemType"]["Index01B"]
        elif state["ProblemType"]["BiasSrc"] == "D":
          tile01 = -1
        else:
          assert 0 and "Unsupported tile01 for bias lds calculation."
        # Don't need to calculate lds bias
        if tile01 > -1:
          maxKId = state["WavefrontSize"] // ((state["MatrixInstM"] if (tile01 == 0) else state["MatrixInstN"]) * state["MatrixInstB"])
          # SumUnroll.storeSumLDS writes one ComputeDataType sum per bias element
          # and K group in each LocalSplitU group. BiasDataTypeList is for the output.
          epilogueSize = max(epilogueSize, int(state["MacroTile%d"%tile01] * maxKId * state["LocalSplitU"] * state["ProblemType"]["ComputeDataType"].numBytes()))
      else:
        epilogueSize = int(state["NumThreads"] * state["ProblemType"]["ComputeDataType"].numBytes() * vecDT.bias(0).turn)
    # Calculate max ldsNumBytes for other epilogues
    if state["ProblemType"]["UseScaleAlphaVec"]:
      epilogueSize += int(state["NumThreads"] * state["ProblemType"]["ComputeDataType"].numBytes() * vecDT.scaleAlpha(0).turn)
    if state["ProblemType"]["UseScaleAB"] == "Vector":
      epilogueSize += int(state["NumThreads"] * state["ProblemType"]["ComputeDataType"].numBytes() * (vecDT.scaleA.turn + vecDT.scaleB.turn))
    state.pop("_BiasSumAfterLSU", None)
    if state["ProblemType"]["UseBias"] and state["ProblemType"]["Gradient"] \
       and state["ProblemType"]["BiasSrc"] in ("A", "B"):
      biasOffset = max(state["LdsOffsetBias"], state["LdsOffsetLSU"])
      if state["LocalSplitU"] > 1:
        # Use disjoint scratch areas if they fit. Otherwise keep the bias
        # sums in registers until the reduction finishes using its scratch.
        reductionEnd = state["LdsOffsetLSU"] + ldsNumBytesReduction
        afterReduction = max(biasOffset, roundUpToNearestMultiple(reductionEnd, 16))
        if afterReduction + epilogueSize <= state["MaxLDS"]:
          biasOffset = afterReduction
        else:
          if state["UseSubtileImpl"]:
            reject(state, printRejectionReason, "Subtile LocalSplitU cannot defer the bias-gradient LDS stores.")
            return
          state["_BiasSumAfterLSU"] = True
      # The sums are stored before the runtime GlobalSplitU branch selects an epilogue.
      state["LdsOffsetBias"] = biasOffset
      state["LdsOffsetBiasNonGSU"] = biasOffset
      state["LdsOffsetBiasGSU"] = biasOffset
    # Classic persistent TDM epilogues reuse LDS for vectors. Without PAP,
    # a tile-end rendezvous lets compute reuse that storage. With PAP, the
    # successor's compute data is already live during the epilogue, so the
    # vectors need storage outside every compute bank.
    state["_PersistentVectorEpilogueLds"] = bool(
      epilogueSize and isPersistent(state) and state["enableTDMA"] and state["enableTDMB"]
      and not state["UseSubtileImpl"] and not state["StoreRemapVectorWidth"]
      and not state["ProblemType"]["Gradient"])
    state["_SeparateEpilogueLds"] = bool(
      state["_PersistentVectorEpilogueLds"] and state["PrefetchAcrossPersistent"])
    if state["_SeparateEpilogueLds"]:
      # Prefer the unused tail of compute bank 0 (below bank 1's power-of-two
      # stride) so the scratch does not grow LDS; else append after all banks.
      epilogueOffset = papBankGapEpilogueOffset(state, epilogueSize)
      if epilogueOffset is None:
        epilogueOffset = int(math.ceil(ldsNumBytes / 16) * 16)
      state["LdsOffsetBias"] = epilogueOffset
      state["LdsOffsetBiasNonGSU"] = epilogueOffset
      state["LdsOffsetBiasGSU"] = epilogueOffset
    # The TDM block stages the D tile from a 256-byte boundary after the LDS that is live while it is
    # written, the vectors, which every store batch reads. The tile lies over the main-loop buffers: every
    # wave is done with them before the tile is staged, and tdmStoreRejectReason rejects
    # PrefetchAcrossPersistent, whose next tile's loads would write them during the epilogue.
    ldsAmaxDBytes = 0
    if state["ProblemType"]["OutputAmaxD"]:
      # used in reduce inter wave
      # 4 data * half_wave_num * amax bytePerE
      num_workItems = state["NumThreads"]
      half_wave_size = state["WavefrontSize"] // 2
      amaxBPE = int(state["ProblemType"]["DataTypeAmaxD"].numBytes())
      ldsAmaxDBytes = 4 * (num_workItems // half_wave_size) * amaxBPE
    # _TDMStoreLdsPad, the pad of the staged D tile, is fixed at codegen and no parameter sets it: the first pad of
    # tdmStoreLdsPads, stepping down that list while the padded tile alone takes the kernel past MaxLDS, so the pad never
    # rejects a kernel that fits without one. Only TDMStoreInst kernels carry it; readers default it to 0.
    state.pop("_TDMStoreLdsPad", None)
    tdmStorePads = tdmStoreLdsPads(state)
    if state["TDMStoreInst"]:
      state["_TDMStoreLdsPad"] = tdmStorePads[0]
    tdmStoreBytes = tdmStoreLdsBytes(state)
    assert not (tdmStoreBytes and state["PrefetchAcrossPersistent"])
    liveEnd = state["LdsOffsetBias"] + epilogueSize if epilogueSize else 0
    state["_TDMStoreLdsOffset"] = int(math.ceil(liveEnd / 256) * 256) if tdmStoreBytes else 0
    assert not tdmStoreBytes or state["_TDMStoreLdsOffset"] >= liveEnd
    for pad in tdmStorePads[1:]:
      if state["_TDMStoreLdsOffset"] + tdmStoreBytes + ldsAmaxDBytes <= state["MaxLDS"]:
        break
      state["_TDMStoreLdsPad"] = pad
      tdmStoreBytes = tdmStoreLdsBytes(state)
    ldsNumBytes = max(ldsNumBytes, state["LdsOffsetBias"] + epilogueSize, state["_TDMStoreLdsOffset"] + tdmStoreBytes)

    state["LdsBytesNoAmax"] = ldsNumBytes
    ldsNumBytes += ldsAmaxDBytes

    if state.get("_WaveTileContiguousA") or state.get("_WaveTileContiguousB"):
      contiguousTc = "A" if state.get("_WaveTileContiguousA") else "B"
      contiguousIdx = 0 if contiguousTc == "A" else 1
      pt = state["ProblemType"]
      if (pt["Gradient"] and pt["UseBias"] and pt["BiasSrc"] in ("A", "B")
          and (state["UseLoopModel"] or state["HalfPLR" + pt["BiasSrc"]])):
        reject(state, printRejectionReason,
               f"WTC{contiguousTc} bias gradient requires UseLoopModel=False "
               f"and HalfPLR disabled for BiasSrc={pt['BiasSrc']}")
        return
      supported = (isaInfoMap[isa].archCaps["UsesWaveTileContiguousAMapping"]
                   and segContiguousMISupported(state)
                   and state["WavefrontSize"] == 32 and state["MIWaveGroup"] == [2, 2]
                   and state["MIArchVgpr"] and state["LocalSplitU"] == 1
                   and state["TDMInst"] == 3 and not _tdmSplit and not state.get("TDMFuse")
                   and state["UnrollMajorLDSA"] and state["UnrollMajorLDSB"]
                   and not state["LDSTrInst"] and not pt["Sparse"]
                   and not state["StoreRemapVectorWidth"]
                   and not state.get("UseSubtileImpl"))
      if pt.get("MXBlock" + contiguousTc):
        scaleTc = "MXS" + contiguousTc
        width = state["VectorWidth" + scaleTc]
        # LRA and DS immediates apply padding separately; their phases must agree.
        scaleBlock = state["LdsBlockSizePerPad" + scaleTc]
        if scaleBlock and state["LdsPad" + scaleTc]:
          matrixDim = state["MatrixInstM"] if contiguousIdx == 0 else state["MatrixInstN"]
          scaleUnit = state["MatrixInstK"] // pt["MXBlock" + contiguousTc]
          scaleTile = matrixDim * scaleUnit
          laneBytes = width * scaleUnit
          vectors = state["MIWaveTile"][contiguousIdx] // width
          tileSpan = matrixDim == state["WavefrontSize"] // 2 and vectors >= 2 and vectors % 2 == 0
          groupTiles = width * (2 if tileSpan else 1)
          # A lane's row group must not straddle a separately padded DS offset.
          supported &= (scaleTile > 0 and (scaleTile % scaleBlock == 0 or scaleBlock % scaleTile == 0)
                        and (laneBytes % scaleBlock == 0 or scaleBlock % laneBytes == 0)
                        and scaleTile * groupTiles % scaleBlock == 0
                        and scaleTile * state["MIWaveTile"][contiguousIdx] % scaleBlock == 0)
        supported &= (state["MXScaleFormat"] == "InMemorySwizzle"
                      and pt.get("MXBlockFree" + contiguousTc, 1) == 1
                      and not state.get("DirectToVgpr" + scaleTc))
      if not supported:
        reject(state, printRejectionReason, "_WaveTileContiguous%s: unsupported read/store layout or padding phase" % contiguousTc)
        return

    state["LdsNumBytes"] = ldsNumBytes
    if state["_SeparateEpilogueLds"]:
      overlap = separateEpilogueLdsOverlap(state, epilogueSize)
      if overlap:
        reject(state, printRejectionReason, overlap)
        return
    if layoutInfo is not None:
      layoutInfo["ldsBytes"] = ldsNumBytes
    ldsSize = ldsNumBytes
    if ldsSize > state["MaxLDS"]:
      ldsWhy = ""
      if tdmStoreBytes:
        ldsWhy = "; TDMStoreInst stages a %u-byte D tile from LDS offset %u" % (tdmStoreBytes, state["_TDMStoreLdsOffset"])
      reject(state, printRejectionReason, "Kernel Uses %u > %u bytes of LDS%s" % ( ldsSize, state["MaxLDS"], ldsWhy))
      state["ValidDepthU"] = False
      state[Solution.DCP_LDS_CAPACITY_REFUSED] = ldsSize
      return

    # LoopUnroll  = DepthU / LocalSplitU
    if "LocalSplitU" in state:
      state["LoopUnroll"] = state["DepthU"] // state["LocalSplitU"]
    if state["LoopUnroll"] * state["LocalSplitU"] != state["DepthU"]:
      state["Valid"] = False
    if state["KernelLanguage"] != "Assembly" and state["InnerUnroll"] != 1:
      reject(state, printRejectionReason, "InnerUnroll only supported on assembly")
    state["LoopUnroll"] //= state["InnerUnroll"]

    if 0:
      print("info: ", pvar(state, "LoopUnroll"), " LDS Stats:", pvar(state, "LdsOffsetA"), pvar(state, "LdsOffsetB"))
      print("info: ", pvar(state["ProblemType"], "TLUA"), \
          pvar(state, "NumLoadsCoalescedA"), pvar(state, "NumLoadsPerpendicularA"), \
          pvar(state, "LSCA"), pvar(state, "LSPA"))
      print("info:", pvar(state["ProblemType"], "TLUB"), \
          pvar(state, "NumLoadsCoalescedB"), pvar(state, "NumLoadsPerpendicularB"), \
          pvar(state, "LSCB"), pvar(state, "LSPB"))

    state["LoopIters"] = state["LoopUnroll"]
    if state["EnableMatrixInstruction"]:
      state["LoopIters"] //= state["MatrixInstK"]
    elif state["UseDotInstruction"]:
      # dot2
      state["LoopIters"] //= (state["NumDotElements"] * state["NumWaveSplitK"])

    if state["LoopIters"] < 1:
      reject(state, printRejectionReason, "LoopIters need to greater than 0")
      return
    if state["_HalfPLR"] and state["LoopIters"] == 1:
      reject(state, printRejectionReason, "HalfPLR only supports LoopIters > 1")
      return

    # Reject SIA3 + PLR>0 + PGR2 + BufferLoad=0 when LoopIters <= 1.
    # With flat addressing the prefetch scheduling duplicates a load.
    # BufferLoad=1 is unaffected because SRD-based offsets avoid the duplication.
    if not state["BufferLoad"] \
       and state["ScheduleIterAlg"] == 3 and state["PrefetchLocalRead"] > 0 \
       and state["PrefetchGlobalRead"] == 2 and state["LoopIters"] <= 1:
      reject(state, printRejectionReason, "BufferLoad=0 with ScheduleIterAlg=3, PrefetchLocalRead and PrefetchGlobalRead=2 requires LoopIters > 1")
      return

    # Since we use PLR >= LoopIters for allocating numberOfIters vgprBuffer for a while
    # we need to support both PLR >= LoopIters and CLR parameter for solutions in rocBLAS
    if state["ClusterLocalRead"] and state["PrefetchLocalRead"] >= state["LoopIters"] \
            and not state["_ScheduleIterAlg"] == 2 and not state["ForceUnrollSubIter"] \
            and not state.get("_DualPeriodMXFP8") \
            and not state.get("UseLoopModel", False):
      # Reject configuration: DTV enabled on one side is incompatible with PLR = 0
      if state["DirectToVgprA"] ^ state["DirectToVgprB"]:
        reject(state, printRejectionReason, "DirectToVgpr does not work with PrefetchLocalRead(%u) >= LoopIters(%u)"%(state["PrefetchLocalRead"], state["LoopIters"]))
        return
      state["ClusterLocalRead"] = 0
      state["PrefetchLocalRead"] = 0
    if deriveLoopModelDepthUParameters(state, printRejectionReason, isaInfoMap[isa].asmCaps):
      return
    if not state["EnableMatrixInstruction"]:
      state["ClusterLocalRead"] = 0
      # dot2: allow PLR=1
      if state["UseDotInstruction"]:
        state["PrefetchLocalRead"] = min(state["PrefetchLocalRead"], state["LoopIters"]-1)
        if state["LoopIters"] % (state["PrefetchLocalRead"]+1) != 0:
          reject(state, "dot2 kernel does not support LoopIters(%u) %% (PLR+1)(%u) != 0" % (state["LoopIters"], state["PrefetchLocalRead"]+1))

    for reason, stop in localReadPrefetchRejections(state, isaInfoMap[isa].asmCaps["HasWMMA_V3"]):
      reject(state, printRejectionReason, reason)
      if stop:
        return

    # Only the gfx1250 MX scale-VGPR interleave reads MXScaleVgprInterleaveExtraVgpr.
    if state["MXScaleVgprInterleaveExtraVgpr"] and not (
        state["ISA"][:2] == (12, 5) and state["ProblemType"]["MXBlockA"] and state["ProblemType"]["MXBlockB"]):
      reject(state, printRejectionReason, "MXScaleVgprInterleaveExtraVgpr requires gfx1250 with MX scales on both A and B")
      return

    if state["PrefetchGL2"] == 0:
      state["PrefetchGL2Inc64Bit"] = False
      state["PrefetchGL2SAddr"] = False
    if state["PrefetchGL2"] > 0:
      if not isaInfoMap[isa].asmCaps["HasGlobalPrefetch"]:
        reject(state, printRejectionReason, "ISA %s does not support global prefetch" % isa)
        return
      # TODO: support staggerU if needed
      _disableRuntimeStaggerU(state)
      # A cluster's workgroups cooperate on one folded prefetch footprint, taking
      # their slot from WorkGroup{i} % ClusterDim (Components/GL2Prefetch.py), so
      # they have to agree on the K chunk. The cluster owns ClusterDim[1]
      # consecutive raw y values, and the default mapping makes the group the
      # fast axis of that y (GSUSumIdx = wg1 % GSU), which spreads peers across
      # chunks and folds their divided WorkGroup1 onto fewer tiles. Round-robin
      # makes it the slow axis instead (GSUSumIdx = wg1 / NumWorkGroups1) so a
      # cluster shares one group and spans distinct tiles. Force it whenever a
      # cluster is live rather than keying off the tuned GlobalSplitU, since
      # SupportUserGSU is left on above and GSU can arrive at runtime; both
      # branches are always emitted and picked off the GSU sgpr, so this only
      # moves the host-side default and is inert at GSU<=1.
      # Residual: a cluster straddling a tilesN boundary still splits across two
      # groups, the same perf-only boundary-cluster caveat GL2Prefetch.init notes
      # for padded WGs -- the prefetch only warms cache, so a coverage gap costs
      # bandwidth, never correctness.
      if state["ClusterDim"] != [1, 1]:
        state["GlobalSplitUWorkGroupMappingRoundRobin"] = True
      # 256 bytes is not multiple of 6 bits, causing math calculations errors
      if state["ProblemType"]["DataTypeA"].is6bitFloat() or state["ProblemType"]["DataTypeB"].is6bitFloat():
        reject(state, printRejectionReason, "PrefetchGL2 does not support 6-bit float")
        return
      if isPersistent(state) and not hasStaticAssignment(state):
        reject(state, printRejectionReason, "PrefetchGL2 with persistent execution requires WorkAssignment=StaticGrid")
        return
      # General batch is supported on StridedBatched SupportUserArgs kernels,
      # where ArgType == 3 selects it at runtime. StridedBatched=False is not.
      if state["ProblemType"]["Batched"] and not state["ProblemType"]["StridedBatched"]:
        reject(state, printRejectionReason, "PrefetchGL2 does not support StridedBatched=False")
        return
      if state["ProblemType"]["Sparse"]:
        if state["DirectToVgprSparseMetadata"]:
          reject(state, printRejectionReason, "PrefetchGL2 with Sparse requires DirectToVgprSparseMetadata=0 (TDM metadata path)")
          return
      

    # # reject conditions with lower performance
    # if state["ScheduleIterAlg"] == 2 and \
    # (state["ExpandPointerSwap"] != 1 or state["LoopIters"] != 1 or state["ScheduleGlobalRead"] != 1):
    #   reject(state, printRejectionReason, "ScheduleIterAlg 2 only work with EPS1_SGR1, LoopIter=1")

    # reject for PGR>=3
    if state["PrefetchGlobalRead"] >= 3:
      # DTLA + DTLB only
      if not(state["DirectToLdsA"] and state["DirectToLdsB"]):
        reject(state, printRejectionReason, "PrefetchGlobalRead>=3 Supports only DirectToLdsA and DirectToLdsB")
      # does not work with PLR=0
      if state["PrefetchLocalRead"] == 0:
        reject(state, printRejectionReason, "PrefetchGlobalRead>=3 Supports only PrefetchLocalRead >= 1")
      # support SIA==3 only
      if state["_ScheduleIterAlg"] != 3:
        reject(state, printRejectionReason, "PrefetchGlobalRead>=3 Supports only ScheduleIterAlg == 3")
      # TODO: enable PGR>=3 for Sparse
      if state["ProblemType"]["Sparse"]:
        reject(state, printRejectionReason, "PrefetchGlobalRead>=3 + Sparse is not supported yet")
    if state["TransposeLDS"] == 1:
      if not state["EnableMatrixInstruction"]:
        reject(state, printRejectionReason, "TransposeLds Supports only in MatrixInstruction=1")
      if state["ProblemType"]["TLUA"] and state["ProblemType"]["TLUB"]:
          # TODO: Now in rocBLAS, lot of logic yamls are Type=NT and TLDS=1? Why aren't they rejected and how to get rid of them?
          reject(state, printRejectionReason, "TransposeLds requires TLUA=0 or TLUB=0")

    # HalfPLR forces ClusterLocalRead=0. That has to land before the wider
    # local-read check below, which treats ClusterLocalRead as a legal way to
    # support LocalReadVectorWidth > MIInputPerThread.
    if state["_HalfPLR"]:
      state["ClusterLocalRead"] = 0
      setPerOperandUnderLoopModel(state, "ClusterLocalRead", 0)
      state["SuppressNoLoadLoop"] = True
      if state.get("PrefetchAcrossPersistent", 0):
        if not isPersistentDataParallel(state):
          reject(state, printRejectionReason, "HalfPLR + PrefetchAcrossPersistent requires DataParallel/StaticGrid")
          return
      # The subtile main loop ignores SuppressNoLoadLoop, which HalfPLR forces;
      # the HalfPLR tail fixup lives only in the legacy calculateLoopNumIter path.
      if state["UseSubtileImpl"]:
        reject(state, printRejectionReason, "HalfPLR is not supported with UseSubtileImpl (subtile main loop does not honor SuppressNoLoadLoop)")
        return
      if state["PrefetchLocalRead"] != 1:
        reject(state, printRejectionReason, "Need to set PrefetchLocalRead = 1 as it shares some common logic with HalfPLR")
        return
      if state["PrefetchGlobalRead"] == 0:
        reject(state, printRejectionReason, "HalfPLR only supports PGR > 0")
        return
      if not (state["enableTDMA"] and state["enableTDMB"]):
        reject(state, printRejectionReason, "HalfPLR only supports TDMInst")
        return
      if (state["HalfPLRA"] and (state["MIWaveTileA"] % 2 != 0)) or \
        (state["HalfPLRB"] and (state["MIWaveTileB"] % 2 != 0)):
        reject(state, printRejectionReason, "HalfPLR does not support odd WaveTile")
        return
      if not state["EnableMatrixInstruction"]:
        reject(state, printRejectionReason, "Currently HalfPLR only supports MatrixInstruction")
        return
      if state["_ScheduleIterAlg"] != 0:
        reject(state, printRejectionReason, "Currently HalfPLR only supports SIA = 0 or 4")
        return
      # SIA=4 is remapped to _ScheduleIterAlg=0 + _StinkyTofuOptLevel=3, so both
      # SIA=0 and SIA=4 pass the check above. On StreamK, HalfPLR requires the
      # StinkyTofu backend (SIA=4); plain SIA=0 is only allowed for non-StreamK.
      if isPersistent(state) and state["ScheduleIterAlg"] != 4:
        reject(state, printRejectionReason, "HalfPLR with persistence requires ScheduleIterAlg = 4 (StinkyTofu)")
        return
      if (state["HalfPLRA"] and not (state["UnrollMajorLDSA"] or state["enableLDSTrA"])) or \
        (state["HalfPLRB"] and not (state["UnrollMajorLDSB"] or state["enableLDSTrB"])):
        reject(state, printRejectionReason, "Currently HalfPLR does not support packing (need UnrollMajorLDS or use LDSTrInst)")
        return
      if state["InnerUnroll"] != 1:
        reject(state, printRejectionReason, "Currently HalfPLR only supports InnerUnroll = 1")
        return
      if state["ConvertAfterDS"]:
        reject(state, printRejectionReason, "Currently HalfPLR does not support ConvertAfterDS")
        return
      if state["UseF32XEmulation"]:
        reject(state, printRejectionReason, "Currently HalfPLR does not support UseF32XEmulation")
        return

    # The even iteration reads for itself and for the odd one, so the unroll iterations have
    # to pair up inside one LDS buffer, and the shift that builds the pair has to survive the
    # LDS padding. Four cases do not:
    #
    # - ForceUnrollSubIter is a different layout altogether: KernelWriter redefines LoopIters
    #   as numSubTiles**2 and pins numVgprBuffer to 1, so every sub-iteration shares a single
    #   ds_read buffer and the even/odd buffer hand-off this relies on does not exist. Gate on
    #   the flag, not on LoopIters -- the LoopIters visible here is the pre-subiter value.
    # - An odd LoopIters leaves the last iteration of a pass without a partner: its read would
    #   reach past the end of the buffer into the other half of the double buffer, and the
    #   parity flips on every pass.
    # - The lane shift that makes the high VGPR hold the next iteration is added to the
    #   unpadded lane offset, so it only lands on that iteration's real address when the LDS
    #   padding divides an unroll iteration. LraTileAssignment owns that formula.
    # - InnerUnroll > 1 packs InnerUnroll SWMMACs into one unroll iteration, but that lane
    #   shift is one SWMMAC's worth of K (iterKRows), not InnerUnroll of them. The odd
    #   iteration reads the high VGPR for the same iui, so with InnerUnroll=2 it would get
    #   K+64/K+128 instead of K+128/K+192. Measured on gfx1250 (DepthU 256, InnerUnroll 2,
    #   PrefetchLocalRead 0): every result miscompared at both ClusterLocalRead settings.
    #
    # Fall back to one read per iteration rather than rejecting: the kernel is still valid,
    # just not wider.
    #
    # This block sits here rather than next to where widerLDSTrMetadata is computed because
    # ClusterLocalRead is not final until the HalfPLR block just above.
    if state["widerLDSTrMetadata"]:
      # Imported here, not at module scope: Components imports SolutionStructs.
      from ..Components.LraTileAssignment import LraTileAssignmentTransposedMFMAB8
      # The metadata VALU buffer advances once per iteration PAIR (see
      # KernelWriter.metadataBufferIdx). Pass k runs emitted loop copy (k % loopCopies) and
      # wants buffer (k * pairsPerPass) % P, so one static mapping per copy exists exactly
      # when (loopCopies * pairsPerPass) % P == 0. Mirrors KernelWriter.metadataPairBuffers.
      #
      # Every condition below falls back to one metadata read per iteration instead of
      # rejecting: the kernel is still valid that way, just not wider.
      numVgprBuffer = state["LoopIters"] if state["ClusterLocalRead"] else state["PrefetchLocalRead"] + 1
      # ClusterLocalRead hoists every read of the pass, so it needs one buffer per pair;
      # otherwise PrefetchLocalRead's single look-ahead needs at most two.
      pairBuffers = (max(1, numVgprBuffer // 2) if state["ClusterLocalRead"]
                     else min(numVgprBuffer, 2)) if numVgprBuffer > 0 else 0
      pairsPerPass = state["LoopIters"] // 2
      loopCopies = 3 if state["HalfPLR"] else 2 if state["ExpandPointerSwap"] else 1
      if state["ForceUnrollSubIter"] or state["InnerUnroll"] != 1 \
          or state["LoopIters"] % 2 != 0 or pairBuffers <= 0 \
          or not LraTileAssignmentTransposedMFMAB8.widerMetadataPadFits(state):
        state["widerLDSTrMetadata"] = 0
      elif state["PrefetchLocalRead"] > 0 and pairBuffers < 2:
        # A single pair buffer would be overwritten by the look-ahead read while still live.
        state["widerLDSTrMetadata"] = 0
      elif state.get("UseLoopModel", False):
        # The loop model owns the Valu rings: sizeLoopModelValu writes its own buffer count
        # back over numVgprBufferMetadata, so the macro emission would stop agreeing with
        # the index mfmaIter computes from metadataPairBuffers. It also neutralises HalfPLR
        # (_HalfPLR == 0) and can raise the emitted loop copy count on its own
        # (loopModelSteadyBlocks), and the pair rotation is derived from both.
        #
        # Unreachable while the loop model's own sparse rule stands: it reads the
        # unroll-major metadata image and rejects enableLDSTrMetadata outright, which wider
        # requires. Kept anyway, and cheaply -- that rule is about the read leaf's stride,
        # not about the pair rotation, so it could be lifted by work that knows nothing of
        # this, and the three mismatches above would then be silent wrong answers rather
        # than a build failure.
        state["widerLDSTrMetadata"] = 0
      elif (loopCopies * pairsPerPass) % pairBuffers != 0:
        # The natural buffer count does not close the rotation. Rather than grow the loop body
        # to lcm(loopCopies, pairBuffers) copies, give the metadata side its own count
        # P = loopCopies (KernelWriter.metadataPairBuffers): (loopCopies * pairsPerPass) % P
        # is then 0 by construction and the body is emitted exactly as often as it already is.
        # HalfPLR already emits three copies and ExpandPointerSwap two.
        if loopCopies < 2:
          # Closing it with a single natural copy would mean emitting the unrolled loop twice
          # so the copy index could carry the parity. Measured on gfx1250 at MIWaveTile 8x8 /
          # DepthU 128, that costs more than the halved metadata read saves, because the
          # doubled loop body pressures the instruction cache. Not worth it; the same shape is
          # served by HalfPLR (three copies already) or by DepthU >= 4 * MatrixInstK (no extra
          # copies at all).
          state["widerLDSTrMetadata"] = 0

      if state["widerLDSTrMetadata"]:
        # Iteration u issues the read for iteration u + PLR (odd targets issue none). That
        # read lands (PLR + 1) // 2 pairs past the oldest pair still live at u -- for odd u,
        # the pair whose high VGPR u has yet to consume -- so all of those pairs need
        # distinct buffers: (PLR + 1) // 2 < P. With P = 2 that admits PLR <= 2; at PLR = 3,
        # iteration 1 writes iteration 4's metadata over the buffer iteration 1 is about to
        # read. Measured on gfx1250 at LoopIters 4 (P = 2), PLR = 3 forced wider miscompared
        # on every result with ClusterLocalRead both 0 and 1. P is the count
        # KernelWriter.metadataPairBuffers settles on, including the P = loopCopies override
        # above.
        metadataPairBuffers = pairBuffers if (loopCopies * pairsPerPass) % pairBuffers == 0 else loopCopies
        if (state["PrefetchLocalRead"] + 1) // 2 >= metadataPairBuffers:
          state["widerLDSTrMetadata"] = 0

    if state["EnableMatrixInstruction"]:
      # enable widerLocalRead
      if state["LocalReadVectorWidthA"] > state["MIInputPerThreadA"]:
        # wider localRead support 2 types
        # 1. prefetch all lds to register
        # 2. using larger InnerUnroll
        if not (state["PrefetchLocalRead"] >= state["LoopIters"] and state["InnerUnroll"] == 1) and \
            not state["ClusterLocalRead"] and \
            not state["InnerUnroll"] >= state["LocalReadVectorWidthA"] // state["MIInputPerThreadA"]:
          reject(state, printRejectionReason, "wider localRead only support ClusterLocalRead or (InnerUnroll > WiderLocalReadxN)")
      if state["LocalReadVectorWidthB"] > state["MIInputPerThreadB"]:
        # wider localRead support 2 types
        # 1. prefetch all lds to register
        # 2. using larger InnerUnroll
        if not (state["PrefetchLocalRead"] >= state["LoopIters"] and state["InnerUnroll"] == 1) and \
            not state["ClusterLocalRead"] and \
            not state["InnerUnroll"] >= state["LocalReadVectorWidthB"] // state["MIInputPerThreadB"]:
          reject(state, printRejectionReason, "wider localRead only support ClusterLocalRead or (InnerUnroll > WiderLocalReadxN)")

    if state["GlobalReadPerMfma"] > 1 and state["PrefetchGlobalRead"] >= 2:
      reject(state, printRejectionReason, "GlobalReadPerMfma need to be 1 if PGR>=2")

    if state["UseInstOffsetForGRO"] == -1:
      state["UseInstOffsetForGRO"] = 1 if state["DirectToLds"] else 0

    state["ULSGRODoubleG2L"] = 0
    if state["UnrollLoopSwapGlobalReadOrder"] == 1:
      bpeA       = state["ProblemType"]["DataType"].numBytes()
      bpr         = 4
      numVgprG2LA = roundUp((state["NumLoadsCoalescedA"] * state["NumLoadsPerpendicularA"] * \
        state["GlobalReadVectorWidthA"] * bpeA) / (float)(bpr))
      numVgprG2LB = roundUp((state["NumLoadsCoalescedB"] * state["NumLoadsPerpendicularB"] * \
        state["GlobalReadVectorWidthB"] * bpeA) / (float)(bpr))
      if numVgprG2LA % 2 == 1 or numVgprG2LB % 2 == 1:
        reject(state, printRejectionReason, "G2LA/B vgpr has bubble inside. Cannot use UnrollLoopSwapGlobalReadOrder=1.")
      if state["GlobalReadVectorWidthA"] != state["GlobalReadVectorWidthB"]:
        # TODO: Add a configuration to schedule better.
        state["ULSGRODoubleG2L"] = 1
      minGRVW = min(state["GlobalReadVectorWidthA"], state["GlobalReadVectorWidthB"])
      if minGRVW * bpeA < 4:
        # G2LA/B vgpr index will jump.
        state["ULSGRODoubleG2L"] = 1
      if state["ExpandPointerSwap"] == 1:
        reject(state, printRejectionReason, "ExpandPointerSwap need to be 0 if UnrollLoopSwapGlobalReadOrder")
      if state["PrefetchGlobalRead"] < 2:
        reject(state, printRejectionReason, "PrefetchGlobalRead need to be >=2 if UnrollLoopSwapGlobalReadOrder")
      if state["ProblemType"]["DataTypeA"].numBytes() != state["ProblemType"]["DataTypeB"].numBytes():
        reject(state, printRejectionReason, "UnrollLoopSwapGlobalReadOrder doesn't support mixed precision.")
      if state["ProblemType"]["MXBlockA"] and (not state["DirectToLdsMXSA"]) or state["ProblemType"]["MXBlockB"] and (not state["DirectToLdsMXSB"]):
        reject(state, printRejectionReason, "UnrollLoopSwapGlobalReadOrder doesn't support MX + non DTL")

    if state["ExpandPointerSwap"] == 1 and state["LDSTrInst"]:
      reject(state, printRejectionReason, "LDSTrInst + ExpandPointerSwap not supported")

    # The unrolled pointer-swap loop leaves a seam that moves memory ahead of the fence, and
    # GirFencePlacementPass aborts on it.
    if state["ExpandPointerSwap"] == 1 and state.get("UseLoopModel"):
      reject(state, printRejectionReason, "UseLoopModel not supported with ExpandPointerSwap")

    if not _validateMXFreePhaseReadOffset(state, printRejectionReason):
      return

    # guard against out of bounds reads
    # None: don't guard against ou
    # ShiftPtr: shift read pointers to be in bounds, then unshift registers (source & assembly),
    # ShiftPtr does not support very small problem dims < global load vector width since the shift
    # would move outside the array bounds.
    # If GLVW==1 or Assert*ElementMultiple for the coalesced dim is > GRVW, then shifting is not
    # necessary and the shift/unshift code will not be generated
    state["EdgeType"] = "ShiftPtr" # Use ShiftPtr by default
    if state["enableTDMA"] and state["enableTDMB"]:
      state["EdgeType"] = "None"

    # Precise bounds check uses the "num_records" field in the buffer to
    # precisely detect when we are inbounds or not.  Only a one-dimensional
    # check is used since this is faster and also for computation we only
    # need to ensure that none of the loads fault.  threads which are
    # computing bogus sections of the C tile will later be ignored.
    # precise checking only works when all elements of the load are in-bounds
    # since if the vload crosses boundary we ignore all components not just the
    # ones that are OOB. See comments for groOffsetInMacroTile in KernelWriterAssembly.py
    #
    # So check for the cases where the unroll loop can
    # generate partial loads here and reject PBC solutions:
    # For non-TLU the free dim is in perp dim - should always be TRUE?  TODO

    #--
    # ShiftPtr can't use UseSgprForGRO since it needs to modify the VGPR pointers
    if bufferLoad and state["_UseSgprForGRO"] and state["EdgeType"]=="ShiftPtr":
      if not state["GuaranteeNoPartialA"] or not state["GuaranteeNoPartialB"] or not state["GuaranteeNoPartialMetadata"]:
        state["_UseSgprForGRO"] = False
        #reject(state, printRejectionReason, "PBC with wide load has insufficient overlap guarantees- try GRVW=1 or adding appropriate Assert*ElementMultiple")


    if state["EnableMatrixInstruction"]:
      cont1 = not state["GuaranteeNoPartialB"]
      cont2 = ((state["MatrixInstN"] % state["GlobalReadVectorWidthB"]) != 0)
      if cont1 and cont2:
        reject(state, printRejectionReason, "MatrixInstN %u %% GlobalReadVectorWidthB %u must be 0" % \
          (state["MatrixInstN"], state["GlobalReadVectorWidthB"]))
    else: # mac
      # if not bufferLoad or not state["GuaranteeNoPartialA"]:
      # Restrict GRVW/VW combos so shift-ptr logic will work.
      # gfx11 dot2 with K-contiguous operands reads along K and never shifts pointers.
      gfx11Dot = state["UseDotInstruction"] and state["ISA"][0] == 11
      dotNoShiftA = gfx11Dot and not state["ProblemType"]["TLUA"]
      dotNoShiftB = gfx11Dot and not state["ProblemType"]["TLUB"]
      if state["GlobalReadVectorWidthA"] > 1 and not dotNoShiftA \
          and state["GlobalReadVectorWidthA"] != state["VectorWidthA"]:
          reject(state, printRejectionReason, "GlobalReadVectorWidthA %u must be == VectorWidthA %u or == 1" % \
                  (state["GlobalReadVectorWidthA"], state["VectorWidthA"]))
      if state["GlobalReadVectorWidthB"] > 1 and not dotNoShiftB \
          and state["GlobalReadVectorWidthB"] != state["VectorWidthB"]:
          reject(state, printRejectionReason, "GlobalReadVectorWidthB %u must be == VectorWidthB %u or == 1" % \
                  (state["GlobalReadVectorWidthB"], state["VectorWidthB"]))

    # Use SGPR to store an offset from GlobalReadOffsetA+0.
    # (as opposed to using dedicated VGPR for each GRO
    # Requires preciseBounds check since we rely on the buffer bounds check, not
    # individual vector registers doing bounds compares.

    if state["_UseSgprForGRO"] == 1 and (state["ProblemType"]["SwizzleTensorA"] or state["ProblemType"]["SwizzleTensorB"]):
      reject(state, printRejectionReason, "UseSgprForGRO for Swizzle is not supported")

    if state["_UseSgprForGRO"] == -1:
      # Don't use SGPR if it looks like we might not have enough - better to leave PBC enabled even if we have to use VGPR
      # 40 is based on current SGPR usage, this may need to be tuned in the future:
      numLoadsA = state["NumLoadsCoalescedA"]*state["NumLoadsPerpendicularA"]
      numLoadsB = state["NumLoadsCoalescedB"]*state["NumLoadsPerpendicularB"]
      numLoadMXSA = state["NumLoadsCoalescedMXSA"]*state["NumLoadsPerpendicularMXSA"] if state["ProblemType"]["MXBlockA"] else 0
      numLoadMXSB = state["NumLoadsCoalescedMXSB"]*state["NumLoadsPerpendicularMXSB"] if state["ProblemType"]["MXBlockB"] else 0
      numLoadsM = 0
      if state["ProblemType"]["Sparse"] and not state["DirectToVgprSparseMetadata"]:
        numLoadsM = state["NumLoadsCoalescedMetadata"]*state["NumLoadsPerpendicularMetadata"]
      if (numLoadsA + numLoadsB + numLoadsM + numLoadMXSA + numLoadMXSB  > 35) or state["ProblemType"]["SwizzleTensorA"] or state["ProblemType"]["SwizzleTensorB"]:
        #print "info: Disabling UseSgprForGRO since predicting too many SGPR will be used"
        state["_UseSgprForGRO"] = 0
      else:
        state["_UseSgprForGRO"] = 1

    if packedC0 and not state["GuaranteeNoPartialA"]:
      reject(state, printRejectionReason, "packedC0 requires GuaranteeNoPartialA")
    if packedC1 and not state["GuaranteeNoPartialB"]:
      reject(state, printRejectionReason, "packedC1 requires GuaranteeNoPartialB")

    if packedC0 or packedC1:
      state["_UseSgprForGRO"] = 0

      if state["EdgeType"] != "ShiftPtr":
        reject(state, printRejectionReason, "Packed dims requires EdgeType==ShiftPtr")
      if state["KernelLanguage"] == "Assembly":
        if not bufferLoad:
          reject(state, printRejectionReason, "Packed dims for Assembly requires BufferLoad")

    if packedC0: # VectorWidth must not span tensor dim
      if state["KernelLanguage"] == "Source":
        if state["AssertFree0ElementMultiple"]<state["VectorWidthA"]:
          reject(state, printRejectionReason, "packedC0 Source requires AF0EM>=VectorWidth (for loads and stores)")
      else:
        if state["AssertFree0ElementMultiple"]<state["VectorWidthA"]\
          or state["AssertFree0ElementMultiple"] == 1:
            if state["VectorStore"] <= 0:
              state["_VectorStore"] = 0
            else:
              reject(state, printRejectionReason, "packedC0 Assembly requires AF0EM>=VectorWidth or not VectorStore (for stores)")

    tdmStoreReject = tdmStoreVectorRejectReason(state)
    if tdmStoreReject:
      reject(state, printRejectionReason, tdmStoreReject)
      return

    # NonTemporalGate -1 (auto): `nt` evicts a line after its first L2 request, so use it only when
    # every Gate dtype reads a full cache line per request. Otherwise, and without Gate, resolve to 0.
    if state["NonTemporalGate"] == -1:
      full = False
      asmCaps = isaInfoMap[isa].asmCaps
      if state["ProblemType"]["UseGateResidual"] and state["EnableMatrixInstruction"] \
          and asmCaps["HasNTModifier"] and not asmCaps.get("HasTHModifier", False):
        gateList = state["ProblemType"]["GateResidualDataTypeList"] or [state["ProblemType"]["DestDataType"]]
        lineBytes = isaInfoMap[isa].archCaps["CacheLineBytes"]
        # Same effective MFMA dimensions as ComputeStoreVgprsMFMA(Swap).
        miT = min(state["MatrixInstM"], state["MatrixInstN"])
        miM = state["MatrixInstM"] * state["MatrixInstBM"] if state["MatrixInstM"] == 4 else miT
        miN = state["MatrixInstN"] * state["MatrixInstBN"] if state["MatrixInstN"] == 4 else miT
        lanes = miM if state["SourceSwap"] else state["WavefrontSize"] // miN
        svw = state["StoreVectorWidth"] if state["_VectorStore"] else 1
        # SourceSwap lanes are VectorWidthA elements apart, so a smaller store width leaves gaps.
        full = not (state["SourceSwap"] and svw < state["VectorWidthA"])
        for gate in gateList:
          laneBytes = svw * gate.numBytes()
          if min(lineBytes, lanes * laneBytes) * min(1, 16 / laneBytes) < lineBytes:
            full = False
      state["NonTemporalGate"] = 4 if full else 0

    # -1 means "take the scalar", and LoopModel's Registers.calculate already resolved the pair
    # on its own path; settling it leaves no -1 for a later reader -- or a name -- to carry.
    # ONLY ON THAT PATH. Off it nothing reads the pair, the name collapses an equal pair onto
    # the scalar anyway, and writing a value here would manufacture one the solution never
    # stated -- which a re-derivation then reads back as if it had been stated.
    if state.get("UseLoopModel", False):
      for _perOperand in ("PrefetchLocalRead", "ClusterLocalRead"):
        for _side in ("A", "B"):
          _stated = state.get(_perOperand + _side)
          if _stated is None or int(_stated) == -1:
            state[_perOperand + _side] = state[_perOperand]

    # The bool spells only an equal 0/1 pair; any other pair has no scalar form and is named
    # per operand instead, so the scalar is simply false there.
    _splitA = int(state.get("TDMSplitA", 0) or 0)
    _splitB = int(state.get("TDMSplitB", 0) or 0)
    state["TDMSplit"] = bool(_splitA) if (_splitA == _splitB and _splitA in (0, 1)) else False

    state["_PrefetchAcrossPersistentEnabled"] = bool(state["PrefetchAcrossPersistent"])
    Solution.assignStreamKDynamicSupportParams(state, isaInfoMap)
    state["AssignedDerivedParameters"] = True

    # Set E
    if state["ProblemType"]["UseE"]:
      if (state["_GlobalAccumulation"] == 'SingleBuffer') and (state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1):
        reject(state, printRejectionReason, "GlobalSplitU > 1 only compatible with MultipleBuffer")
      if len(state["PackedC1IndicesX"]) > 1:
        reject(state, printRejectionReason, "Use E does not support len(PackedC1IndicesX) > 1.")
      if not state["BufferStore"]:
        reject(state, printRejectionReason, "Use E only supports BufferStore due to no suppress no store.")
      if state["StoreRemapVectorWidth"] and (state["GlobalSplitU"] == 1 or state["GlobalSplitU"] == -1 or isPersistent(state)):
        reject(state, printRejectionReason, "Use E does not support StoreRemapVectorWidth if GSU == 1 or with a persistent TileProcessingStrategy.")
      if state["GroupLoadStore"]:
        reject(state, printRejectionReason, "Use E does not support GroupLoadStore.")

    # Activation
    # Function call is set to false if GSU != 1 or Activation is not fused or ActivationType is not All.
    if not (state["ActivationFused"] and state["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']) \
      and state["ActivationFuncCall"]:
      state["ActivationFuncCall"] = False

    if state["ActivationAlt"]:
      reject(state, printRejectionReason, "Currently does not accept ActivationAlt.")

    # Bias reduction
    if state["ProblemType"]["UseBias"] and state["ProblemType"]["Gradient"]:
      if (state["_GlobalAccumulation"] == 'SingleBuffer') and (state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1):
        reject(state, printRejectionReason, "GlobalSplitU > 1 only compatible with MultipleBuffer for bias reduction")
      if len(state["PackedC1IndicesX"]) > 1:
        reject(state, printRejectionReason, "Bias reduction does not support len(PackedC1IndicesX) > 1.")
      if not state["BufferStore"]:
        reject(state, printRejectionReason, "Bias reduction only supports BufferStore due to no suppress no store.")
      if state["StoreRemapVectorWidth"] and (state["GlobalSplitU"] == 1 or state["GlobalSplitU"] == -1):
        reject(state, printRejectionReason, "Bias reduction does not support StoreRemapVectorWidth if GSU == 1.")
      if state["GroupLoadStore"]:
        reject(state, printRejectionReason, "Bias reduction does not support GroupLoadStore.")

    # Bias and ScaleAlphaVec
    if state["ProblemType"]["UseBias"] != 0 and state["ProblemType"]["UseScaleAlphaVec"] != 0 and state["ProblemType"]["UseBias"] != scaleAlphaVectorMode(state["ProblemType"]["UseScaleAlphaVec"]):
      reject(state, printRejectionReason, "When both UseBias and UseScaleAlphaVec are enabled then UseBias and UseScaleAlphaVec must have same settings.")

    # ScaleAB or ScaleABVec
    if state["ProblemType"]["DataTypeA"] != state["ProblemType"]["MacDataTypeA"] and \
      state["ProblemType"]["DataTypeB"] != state["ProblemType"]["MacDataTypeB"] and \
      state["ProblemType"]["UseScaleAB"] == "Vector":
      reject(state, "Currently does not support using scaleABVec if DataTypeA != MacDataTypeA and DataTypeB != MacDataTypeB.")

    if state["ProblemType"]["UseScaleAB"] and state["OptNoLoadLoop"]:
      # Hard to check alpha == 1.0 directly
      # Turn off ONLL for now
      # TODO: support ONLL if necessary
      state["OptNoLoadLoop"] = 0

    # PostLoopStoreInNll fuses the final D store INTO the No-Load Loop, so it is
    # meaningless (and codegen-fatal) without an NLL. The subtile emit path builds
    # a structural NLL whenever PrefetchGlobalRead >= 1 (see build_nll) and never
    # reads OptNoLoadLoop -- that flag only controls the classic (non-subtile) NLL
    # and is force-disabled by UseScaleAB above (5602). So gate PLSIN on the actual
    # structural-NLL condition (PGR >= 1) rather than OptNoLoadLoop; this keeps PLSIN
    # eligible for UseScaleAB subtile kernels (their scaleA*scaleB is applied via the
    # fused store's alpha fold, see buildSubtileFusedStore) while still opting out any
    # kernel that genuinely has no NLL. The main gate above already enforces PGR >= 1,
    # so this is a defensive re-check.
    if state["PostLoopStoreInNll"] and state["PrefetchGlobalRead"] < 1:
      state["PostLoopStoreInNll"] = False

    # if state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1:
    #   if state["ProblemType"]["SupportUserArgs"] and state["_GlobalAccumulation"] != 'MultipleBufferSingleKernel':
    #     reject(state, printRejectionReason, "Currently SupportUserArgs does not support GSU > 1.")

    if state["_GlobalAccumulation"] == 'MultipleBufferSingleKernel':
      if state["NumElementsPerBatchStore"] == 1:
        reject(state, printRejectionReason, "too many store at MultipleBufferSingleKernel direct reject")
      if state["ProblemType"]["UseScaleCD"]:
        reject(state, printRejectionReason, "MultipleBufferSingleKernel not support UseScaleCD yet")
      if state["ProblemType"]["UseE"]:
        reject(state, printRejectionReason, "MultipleBufferSingleKernel not support UseE yet")
      if state["ProblemType"]["BiasSrc"] != "D":
        reject(state, printRejectionReason, "MultipleBufferSingleKernel not support BiasSrc not D yet")
      if state["ProblemType"]["DataType"].isDouble():
        reject(state, printRejectionReason, "MultipleBufferSingleKernel not support " + str(state["ProblemType"]["DataType"])  + " yet")

    #Need to force disabling PreloadKernArgs if compiler does not support
    #Can not just reject the solution since the user library may find any solutions
    if state["PreloadKernArgs"]:
      if (not supportsUserSgprKernargPreload(rocmVersion) or \
          not (isa == (9, 0, 10) or isa[:2] == (9, 4) or isa == (9, 5, 0) or isa == (12, 5, 0) or isa == (12, 5, 1))):
        #print("Force to Disable PreloadKernArgs since this hipcc version doesn't support",)
        state["PreloadKernArgs"] = False

    # change negative ExtraLatencyForLR to 0 for non DirectToVgpr
    if state["ExtraLatencyForLR"] < 0 and not (state["DirectToVgprA"] or state["DirectToVgprB"]):
      state["ExtraLatencyForLR"] = 0

    # The loop model covers StaticGrid persistent loops (clustered or not): plain and
    # TDM NLL PrefetchAcrossPersistent for DataParallel and StreamK, plus
    # ReuseAcrossPersistent and combined PAP + RAP for DataParallel (RAP needs whole
    # tiles, checked below). A StreamK work unit is a shorter run of the same loop: the
    # scaffold sets its start address and iteration count. Spatial-cluster multicast
    # masks, cluster barriers, phantom tiles, and PAP cluster handoffs live in the
    # scaffold and InsertClusterBarrierPass outside the loop model. Only dynamic work
    # queues remain unsupported.
    if isPersistent(state) and state.get("UseLoopModel"):
      _unsupported = \
        "a persistent kernel without StaticGrid" if not hasStaticAssignment(state) else \
        "PrefetchAcrossPersistent with TDMSplit" \
          if state["PrefetchAcrossPersistent"] and TDMSplit.any_split(state) else \
        "PrefetchAcrossPersistent with SuppressNoLoadLoop" \
          if (state["PrefetchAcrossPersistent"] and state["SuppressNoLoadLoop"]
              and not state["ReuseAcrossPersistent"]) else None
      if _unsupported:
        reject(state, printRejectionReason, f"UseLoopModel not supported with {_unsupported}")
        return

    # ReuseAcrossPersistent holds A (and its MX scales) for the whole K extent in
    # VGPRs across persistent iterations, so every tile after the first reuses
    # them instead of reloading. That is only sound when every tile a workgroup
    # visits reads the same A. The solution-independent half of that contract is
    # checked here; the problem-size half (single M-tile, no N edge, exact K) is
    # enforced by the runtime predicates emitted in
    # Contractions.ProblemPredicate.CompoundPredicates.
    #
    # This block is the only place the solution-independent half is checked.
    # Codegen reads kernel["ReuseAcrossPersistent"] directly, the way it reads
    # kernel["HalfPLR"], so a precondition that is not rejected here reaches the
    # emitters as a kernel that claims RAP without being able to honour it.
    if state["ReuseAcrossPersistent"]:
      # What RAP needs is the persistent loop, which StreamK 3 with DP-only tiles
      # supplies on its own. PrefetchAcrossPersistent is an independent
      # optimisation layered on the same loop, so RAP does not require it; the
      # emitters that touch PAP state ask for it separately.
      if not isPersistentDataParallel(state):
        reject(state, printRejectionReason, "ReuseAcrossPersistent requires DataParallel/StaticGrid")
        return
      # Held for RAP's own sake, but until now it arrived by way of the PAP
      # requirement above: RAP needs a prefetch to silence in the trailing
      # sections. Shadowed today -- RAP also requires TDM below, and Stream-K
      # with TDMInst 3 already bounds PrefetchGlobalRead to 1 or 2 before this
      # runs -- so it is insurance against that gate moving, not a live check.
      if state["PrefetchGlobalRead"] < 1:
        reject(state, printRejectionReason, "ReuseAcrossPersistent requires PrefetchGlobalRead >= 1")
        return
      # Even waves move A/MXSA and odd waves move B/MXSB through one aliased
      # descriptor set, which is what lets RAP silence A's transfers per parity.
      if not (state["enableTDMA"] and state["enableTDMB"] and state["NumWaves"] > 1):
        reject(state, printRejectionReason, "ReuseAcrossPersistent requires wave-separated TDM (TDMInst = 3 and NumWaves > 1)")
        return
      # The RAP null writes that parity assumption into the kernel: it zeroes the
      # even waves of a descriptor set's enable word
      # (KernelWriterAssembly.rapNullResidentTdmDescriptor), once per set
      # owner. RAP holds both A and its scale resident, so both have to be
      # silenced. TDMFuse=0 gives each its own set on exactly the even waves and
      # both are, and without MX scales TDMFuse 1-3 give A and B a set each on
      # every wave, which the null's every-wave arm handles. With MX scales a
      # scale shares its data tensor's set, so one owner carries both and the
      # single null cannot cover them: TDMFuse=1 seats A on the even waves but
      # leaves MXSA on the odd ones, TDMFuse=2 seats A on the low half of a block
      # set so half of it survives, and TDMFuse=3 leaves A on every wave with
      # MXSA on B's set, which this null never writes. A resident tensor that
      # goes on loading moves data into an LDS buffer the reuse copy does not
      # read, so the row is refused rather than left to waste the bandwidth.
      if state.get("TDMFuse", 0) and not tdmPairOnEveryWave(state, "A", "B"):
        reject(state, printRejectionReason,
               "ReuseAcrossPersistent is not implemented with TDMFuse=%d and MX scales on %s: it "
               "silences the even waves of one descriptor set per owner, which covers A and its "
               "scale for TDMFuse=0, and A and B for TDMFuse 1-3 without MX scales, where each "
               "rides every wave of a set of its own. Under the %s grouping a scale shares a data "
               "tensor's set, so the null cannot silence every resident member and the ones it "
               "misses keep loading into an LDS buffer the reuse copy never reads. Use TDMFuse=0, "
               "put the MX scales on neither tensor, or use ReuseAcrossPersistent=0"
               % (state["TDMFuse"],
                  " and ".join(tdmLiveScales(state)),
                  tdmGroupingName(state)))
        return
      if state["InnerUnroll"] != 1:
        reject(state, printRejectionReason, "ReuseAcrossPersistent requires InnerUnroll = 1")
        return
      # The resident operand: 1 holds A, 2 holds B (see ValidParameters).
      from ..LoopModel.theta import rap_min_resident_ktiles, rap_resident_side
      tc = rap_resident_side(state["ReuseAcrossPersistent"])
      if state["DirectToVgpr%s" % tc] or state.get("DirectToVgprMXS%s" % tc, False):
        reject(state, printRejectionReason, "ReuseAcrossPersistent is not supported with DirectToVgpr on %s" % tc)
        return
      if state["ExpandPointerSwap"]:
        reject(state, printRejectionReason, "ReuseAcrossPersistent requires ExpandPointerSwap = 0")
        return
      if state.get("UseSubtileImpl", False):
        reject(state, printRejectionReason, "ReuseAcrossPersistent is not implemented for the subtile path")
        return
      # HalfPLR shrinks the streamed ring, and the resident ring holds every k-tile, so
      # there is nothing to halve on that side. Off the loop model it also overrides the
      # resident growth and aborts in the backend. Rejected on both paths.
      if state["HalfPLR"]:
        reject(state, printRejectionReason, "ReuseAcrossPersistent does not support HalfPLR")
        return
      if tc == "B":
        # Silencing the resident transfers relies on the per-parity aliased set,
        # which only TDMFuse 0 gives B; the fused groupings keep B in its own set.
        if state.get("TDMFuse", 0) != 0:
          reject(state, printRejectionReason, "ReuseAcrossPersistent = 2 requires TDMFuse = 0")
          return
        # Sparse metadata travels with the sparse operand and is not part of the
        # resident block.
        if state["ProblemType"]["Sparse"]:
          reject(state, printRejectionReason, "ReuseAcrossPersistent = 2 does not support Sparse")
          return
        # A 2D B scale whose MacroTile1 neither divides nor is a multiple of its
        # tile takes the workgroup phase (mxPhaseLraFixup), which has not been
        # verified on a resident scale block -- on either side; RAP 1 has the
        # same gap for A.
        freeB = state["ProblemType"]["MXBlockFreeB"]
        if freeB > 1 and state["MacroTile1"] % freeB and freeB % state["MacroTile1"]:
          reject(state, printRejectionReason, "ReuseAcrossPersistent = 2 does not support a 2D B scale with a workgroup phase")
          return
      # The entry guard repeats DefaultWGM's remap to learn which M-tile a tile
      # reads, and the phased tile walk derives its period from that remap.
      # SpaceFillingCurveWalk is DefaultWGM's sibling,
      # selected at codegen by len(SpaceFillingAlgo), and redefines the field: with
      # SFC the WGM kernarg carries packed per-level grid dims rather than a WGM
      # value. Rejecting the compile-time list is enough, because which algorithm
      # gets emitted is baked into the assembly; only the WGM *value* arrives from
      # a runtime field.
      if len(state["SpaceFillingAlgo"]):
        reject(state, printRejectionReason, "ReuseAcrossPersistent is not supported with SpaceFillingAlgo")
        return
      # The local-read pack buffers are sized from numVgprBufferPack, which RAP
      # does not grow, so the resident buffer sets would alias each other's pack
      # registers. UnrollMajorLDS on the resident side suppresses that path.
      if not state["UnrollMajorLDS%s" % tc]:
        reject(state, printRejectionReason, "ReuseAcrossPersistent requires UnrollMajorLDS%s (the %s local-read pack path is not supported)" % (tc, tc))
        return
      # The unrolled loop owns every resident k-tile, so the NGLL/NLL drain would
      # recompute the last PrefetchGlobalRead of them into the same accumulators.
      # Set here rather than with the other parameters because the guards that
      # would undo it -- the PGR!=1 reset and the PAP rejection -- have already
      # run by this point.
      state["SuppressNoLoadLoop"] = True
      # Each resident k-tile needs its own statically numbered register set, so it
      # can only live in a code section that is emitted once. The NGLL and NLL
      # sections supply PrefetchGlobalRead of them and the unroll loop shell
      # supplies the rest, one body copy per k-tile, so the count is free. What
      # actually bounds it is the store, which rapMaxResidentKTiles models and
      # rapCheckStoreNeutrality then checks against the real register pool.
      #
      # The floor is the PrefetchGlobalRead + 1 the sections supply anyway, so the
      # model only ever raises: the emit-once sections are max(1, k - PGR) body
      # copies plus the PGR NGLL/NLL sections. A smaller k would leave two sections
      # owning the same k-tile while each still computed a k-tile's worth of MFMAs,
      # so the kernel would consume more of K than its size predicates advertise.
      # A model that guesses low merely leaves K on the table; the codegen guard
      # rapCheckStoreNeutrality is what refuses the kernel when even the floor does
      # not fit.
      kMax = Solution.rapMaxResidentKTiles(
          state, problemType, isa, isaInfoMap, packedC0, packedC1)
      state["_RAPNumResidentKTiles"] = max(
          rap_min_resident_ktiles(state["PrefetchGlobalRead"]), kMax or 0)
      # Under UseLoopModel the resident operand's VGPR ring holds every resident
      # k-tile (ring_period * R buffers under VgprGroup and WmmaFactor). Derive
      # VgprAlloc{tc} as that count, and reject a stated one that disagrees.
      if state.get("UseLoopModel", False):
        from ..Components.LocalRead import LocalReadMFMA
        from ..Components.LoopModel.Theta import thetaFromState
        asmCaps = isaInfoMap[isa].asmCaps
        spans = {
            mxs: LocalReadMFMA.getMxsTileSpanInfo(state, mxs, tile01, asmCaps)
            for mxs, tile01 in (("MXSA", 0), ("MXSB", 1))
            if state["ProblemType"]["MXBlock" + mxs[-1]]
        }
        try:
          theta, depths = thetaFromState(state, {"asmCaps": asmCaps}, mxsSpans=spans)
        except (RuntimeError, ValueError) as error:
          reject(state, printRejectionReason, str(error))
          return
        operand = theta.op(tc)
        reuseSize = max(
            (depths.register_buffers(tc, group) for group in operand.fragment.groups()),
            default=1,
        )
        if state["VgprAllocExplicit" + tc] and state["VgprAlloc" + tc] != reuseSize:
          reject(state, printRejectionReason,
                 "ReuseAcrossPersistent=%u holds all of %s in VgprAlloc%s=%d; got %d. Use -1 to derive it"
                 % (state["ReuseAcrossPersistent"], tc, tc, reuseSize, state["VgprAlloc" + tc]))
          return
        state["VgprAlloc" + tc] = reuseSize

    # MXScaleVgprInterleaveExtraVgpr only changes the scale layout when the conflict-free layout does not
    # fit the default VGPR span. Elsewhere True builds the same kernel as False under another name, so fold
    # it into False (undecidable cases keep True). Last, so every derived input is final.
    if state["MXScaleVgprInterleaveExtraVgpr"] and extraVgprMatters(state, isaInfoMap[isa]) is False:
      state["MXScaleVgprInterleaveExtraVgpr"] = False

  ########################################
  @ staticmethod
  def getParametersIndented(state, indent):
    s = ""
    s += "%sProblemType: %s\n" % (indent, str(state["ProblemType"]))
    for key in sorted(state):
      s += "%s%s: %s\n" % (indent, str(key), str(state[key]))
    return s


  class NonprimitiveParameterValueException(Exception):
    pass


  ##########################
  # make class look like dict
  def keys(self):
    return list(self._state.keys())

  def __len__(self):
    return len(self._state)

  def __iter__(self):
    return iter(self._state)

  def __getitem__(self, key):
    return self._state[key]

  def __setitem__(self, key, value):
    self._name = None
    self._state[key] = value

  def dropStinkyTofuParameters(self):
    """Remove the tuning-only _StinkyTofuParameters (call after naming, before writing yaml)."""
    self._name = None
    self._state.pop("_StinkyTofuParameters", None)

  def __str__(self):
    if self._name is None:
      self._name = getSolutionNameFull(self._state, self.splitGSU)
    return self._name

  def __repr__(self):
    return self.__str__()

  def getAttributes(self):
    return self._state

  def __hash__(self):
    deviceNames = str(self._state.get("DeviceNames", ""))
    return hash(str(self) + self._state.get("codeObjectFile", "") + deviceNames)

  def __eq__(self, other):
    if not isinstance(other, Solution):
      return False
    if str(self) != str(other):
      return False
    # Check DeviceNames to prevent deduplication of solutions for different devices
    selfDeviceNames = self._state.get("DeviceNames", None)
    otherDeviceNames = other._state.get("DeviceNames", None)
    return selfDeviceNames == otherDeviceNames

  def __ne__(self, other):
    result = self.__eq__(other)
    if result is NotImplemented:
      return result
    return not result
