# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""TDMStoreInst: store D through LDS with tensor_store_from_lds in place of buffer_store (gfx1250).

The store blocks TDMStoreInst picks store through the TDM block, which stages the converted D
tile in LDS over the main-loop buffers and stores it with one tensor_store_from_lds per wave,
bounded to D by tensor_dim. With beta != 0 it first loads the C tile into the staged tile with
tensor_load_to_lds, bounded the same way.

  =============  =================================================================
  TDMStoreInst   Paths stored through the TDM block
  =============  =================================================================
  False          off: every block keeps its buffer_store
  True           on: every tile of a final-D store, the OptNLL store included
  =============  =================================================================

TDMStoreInst on stores every tile through the TDM block, whatever the alignment of its columns. Without
per-element outputs beyond C and D, tensor_dim bounds the edge tiles, so each beta of a final-D store is one
TDM block, generated like the NonEdge path at the store vector width, with no edge check and no EdgeN or EdgeM
block (tdmStoreSinglePath). With those outputs the cascade stays. The choice is whether to enable TDMStoreInst
for a kernel, not which paths it covers.

Without TDMStoreInst a final-D store is the store-width cascade generateBetaModules builds, one block per
vector width: the NonEdge block and the masked EdgeN block of the store vector width and the narrower
masked EdgeM blocks, picked by edge checks. A kernel with per-element outputs beyond C and D
(hasEpilogueSideEffects) keeps that cascade with TDMStoreInst on: every block stores through its own copy of
the TDM block, and the edge blocks keep their masks, vector width and C loads. With AdaptiveGemm=0 the
narrowest masked block is the only one narrower than the store vector width, which every M-edge workgroup
takes. With AdaptiveGemm=1, which TDMStoreInst admits only in such kernels (tdmStoreRejectReason), an M-edge
workgroup takes the widest block whose vector width divides SizeI, so the masked block of the store vector
width also stores the M-edge tiles of a SizeI it divides. At store vector width 1 the narrowest masked block
is the one of the store vector width, so EdgeM and EdgeN are that same single block. Of the stores that do not
write final D, the GSU>1 MultipleBuffer slices go through the block where Solution sets _TDMStoreWorkspace (below),
while the atomics and the MultipleBufferSingleKernel slots keep their cascade and buffer_store. A
MultipleBufferSingleKernel kernel with MbskPrefetchMethod 0 generates its reduced tile twice, through the TDM block and
through buffer_store, whose copy keeps the cascade, behind a compare of the runtime GSU and a branch to the copy
(tdmStoreRejectReason).

The block runs in the phases of GlobalWriteBatchWriter. _prolog of the first batch calls
emitTDMStoreSetup and, with beta != 0, emitTDMStoreLoadC, so the C tile is in LDS before any element
reads it, and every element reads its C with emitTDMStoreLoadCElement in place of the buffer load,
except in the edge blocks of a kernel with per-element outputs beyond C and D, which keep their buffer
loads of C. _emitNonatomicAdd stages the D of every batch with emitTDMStoreStaging; emitTDMStoreFlush
runs after the last batch, or after the CompactLoopStore loop.
globalWriteElements hands a final-D store to generateBetaModules as one block where tdmStoreSinglePath
holds, and generateBetaModules picks the TDM blocks of a cascade with tdmStoreBlocks; Solution checks a configuration
with tdmStoreRejectReason and its store vectors with tdmStoreVectorRejectReason, and reserves the staged tile with
tdmStoreLdsBytes, at _TDMStoreLdsOffset after the epilogue vectors, over the main-loop buffers. Its columns are
tdmStorePitch elements apart: MacroTile0 and the pad rows of _TDMStoreLdsPad, which lie outside the tensor, so the
TDM store drops them and the C load fills them with zeros. Solution derives that pad from the kernel with
tdmStoreLdsPads, as it derives _TailFolding: no parameter sets it.

TDMStoreInst also sends the workspace store of a GlobalSplitU MultipleBuffer kernel, the MultipleBuffer store of an
AdaptiveGemmGSUA kernel compiled with either GSU algorithm, and the parallel-reduction copy of a StreamK kernel, through
the same block: in the GSU>1 pass each workgroup stores its tile of its GSU slice, which
has the shape of D and the compute type, and the PostGSU kernel reduces the slices. tensor_dim bounds the slice like
D, so the store reaches generateBetaModules as one block too (tdmStoreSinglePath). The block then stages
compute-type elements (tdmStagedBpe) at a pitch of its own, tdmStagedPitch: MacroTile0 and the pad rows of
_TDMStoreWorkspaceLdsPad, which Solution derives with tdmStoreWorkspaceLdsPads, the rule of tdmStoreLdsPads for the
compute type's elements, and tdmStoreLdsReservation reserves the larger of the two staged tiles. The partial tiles
of a StreamK kernel, which the StreamK 3, 4 and 5 writers all store through partialsWriteProcedure, are thread-linear
slots with their own emitters (emitTDMStorePartialsSetup, emitTDMStorePartialElement, emitTDMStorePartialsFlush).
Solution sets _TDMStoreWorkspace where tdmStoreWorkspaceBypassReason lets the block take the workspace
writes (tdmStoreWorkspaceVectorBypassReason guards a future type: no admitted one reaches it); elsewhere they keep
buffer_store and TDMStoreInst stores only D. The staged workspace tile shares the LDS region of the D tile: Solution
stages it in segments of whole column blocks that each fit that region (tdmStoreWorkspaceSegments), so it adds no LDS
to the kernel and never rejects it. Only a tile whose column blocks cannot be grouped so keeps the region of the whole
workspace tile, which degrades in steps: where that tile does not fit even unpadded, or lowers the workgroups the LDS
lets a CU hold, Solution leaves the workspace writes on buffer_store and stages D alone. Only a D tile that does not fit
rejects the kernel. The MultipleBufferSingleKernel slots and every other workspace write keep buffer_store.

TDMStoreInst covers every store of the final D, so the PostGSU kernel of the solution, which writes D after the
GlobalSplitU slices of a workspace or after a StreamK parallel reduction, stores D with tensor_store_from_lds as well
(KernelWriterConversion.tdmStoreD), under the name KernelWriterConversion.kernelName gives it with
TDM_STORE_INST_SUFFIX, the name of the switch.
"""

from collections import namedtuple
from contextlib import contextmanager, nullcontext
from math import log2

from rocisa.code import Label, Module
from rocisa.container import DSModifiers, MemTokenData, TENSORModifiers, sgpr, vgpr
from rocisa.enum import NonVolatile, TemporalHint
from rocisa.instruction import DSLoadD16HIU16, DSLoadU8, SAddCU32, SAddU32, SAndB32, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, \
  SCmpLeU32, SLShiftLeftB64, SLShiftRightB32, SMinU32, SMovB32, SMulHIU32, SMulI32, SOrB32, SSubU32, SWaitAlu, SWaitCnt, \
  SWaitTensorcnt, VAddU32, VAndB32, VLShiftLeftB32, VMulLOU32, VReadfirstlaneB32, VSubU32

from ..AsmMemoryHelpers import DS_STORE_WIDTHS, dsLoad, dsStore, isLdsNoopAtomicIsa, ldsNoopAtomic, stinkyTofuSchedules
from ..Common import persistentSpatialCluster
from ..Common.RegisterPool import tmpGprListFits
from ..ExecutionPolicy import isPersistent, isPersistentDataParallel
from ..SolutionStructs.Problem import isFusedA2A
from .NonTemporal import decodeNonTemporal, forceCoherentNonTemporal, tdmCacheModifiers

# PackData and TensorDataMover are imported where they are used: they load every component
# (Component.py), and GlobalWriteBatch imports Solution, which imports this module.


# The DS instruction offset field is 16-bit unsigned.
DS_OFFSET_MAX = 0xFFFF

# tile_dim0 and tile_dim1 of a TDM descriptor are 16-bit, and a tile_dim0 of 0 makes the transfer a NOP.
TDM_TILE_DIM_MAX = 0xFFFF


def hasEpilogueSideEffects(pt):
  """Whether the epilogue writes or reduces per-element outputs beyond C and D (E, Gradient, gate residual,
  AmaxD). The TDM blocks of the edge paths of such a kernel keep the masks, the vector width and the C loads of
  the edge block, so the elements outside D reach neither those outputs nor their reductions.

  The bias store of a BiasSrc=D reduction is a fifth such output, covered through Gradient rather than named:
  useBias is only ever DataDirection.WRITE inside the Gradient branch of KernelWriter's bias setup, so a kernel
  that emits it is already a Gradient kernel. Decoupling the two would leave that store unmasked here."""
  return pt["UseE"] or pt["Gradient"] or pt["UseGateResidual"] or pt["OutputAmaxD"]


def tdmStoreRejectReason(state):
  """Return why a TDMStoreInst solution is outside the configurations the TDM block is built for, or None.

  Solution rejects TDMStoreInst without the HasTDM assembler capability before it asks this. The TDM
  block stages the converted D tile in LDS and stores it once, after the last store batch, with one
  tensor_store_from_lds per wave. That needs fp32 D, fp64, complex float or complex double D from accumulators of their
  type, int32 or int8 D from int32 accumulators, or bf16, fp16, fp8 or bf8 D converted from fp32 accumulators. The D
  tile must be written directly to D, by a GlobalSplitU=1 kernel, by the workgroup that reduces a
  MultipleBufferSingleKernel tile (below), or by a persistent kernel, which stores each tile it completes, and no LDS
  data may be kept from one persistent tile to the next. A StreamKAtomic
  kernel adds its tiles to D with atomics, so none of its blocks would store through the TDM block.
  A static GlobalSplitU > 1 MultipleBuffer kernel shares its code with GlobalSplitU=-1: the GSU>1 pass it runs stores
  the workspace slices, which the PostGSU kernel reduces into D and stores with tensor_store_from_lds, and its GSU == 1
  path, which runs when a split-K setting overrides the GSU to 1, stores D through the block. TDMStoreInst takes it
  whether or not its workspace slices go through the block (_TDMStoreWorkspace): where they keep buffer_store, D still
  goes through it, as at GlobalSplitU=-1. A static GlobalSplitU > 1 SingleBuffer or AtomicDest kernel stays rejected
  by policy, not because the block could not run it: the GlobalSplitU=-1 kernel of the same name, which emits the same
  atomic GSU>1 pass on buffer_store, is accepted.
  TDMStoreInst does not support PrefetchAcrossPersistent. PrefetchAcrossPersistent issues the next tile's loads
  before the epilogue; with TDM loads they are tensor_load_to_lds, and a wave's TENSORcnt completes in issue order,
  so the s_wait_tensorcnt 0 of the C load and of the store would also wait for that prefetch and leave it nothing
  to hide. That case motivates the reject, which applies whichever instructions load A and B, so TDMStoreInst has
  a single rule for PrefetchAcrossPersistent, and the staged tile always lies over the main-loop buffers.
  ReuseAcrossPersistent keeps A in VGPRs from one tile to the next, so the staged tile overwrites nothing it
  reuses.
  SuppressNoLoadLoop runs the last PrefetchGlobalRead iterations in the main loop and disarms their loads in place.
  HalfPLR and ReuseAcrossPersistent, which set it, zero the enable words of their TDM descriptors. A
  SuppressNoLoadLoop set otherwise, which Solution keeps only with BufferLoad, PrefetchGlobalRead 1 and
  GlobalSplitU 1 or -1, zeroes only the buffer SRD limits, so its tensor_load_to_lds still run, past K. The block
  drains them before it stages D, but TDMStoreInst does not take that load configuration: it is rejected with
  TDMInst > 0 outside HalfPLR and ReuseAcrossPersistent, and accepted with TDMInst 0.
  The block also computes the elements outside D and bounds only the C loads and the D store, so
  besides C and D the epilogue may only read the epilogue vectors, bias, ScaleAlphaVec and ScaleAB along
  M or N, which the staged tile follows in LDS, and scalars such as ScaleC and ScaleD. With per-element
  outputs beyond C and D (hasEpilogueSideEffects) the TDM blocks of the edge paths are generated as the edge
  block, with its masks, vector width and C loads, and only stage D in place of its store. GroupedGemm sets the sizes, strides and addresses
  the block reads for each group.
  AdaptiveGemm=1 adds a block for every halving of the store vector width to the cascade, and an M-edge workgroup
  takes the widest one whose vector width divides SizeI. Without outputs beyond C and D a final-D store is one TDM
  block (tdmStoreSinglePath), with no cascade for AdaptiveGemm=1 to extend, so TDMStoreInst requires
  AdaptiveGemm=0. With them each TDM block of an edge path keeps the width, masks and C loads of its own
  block, so AdaptiveGemm=1 changes the edge code and is supported.
  A GlobalSplitU=-1 kernel, with any GlobalSplitUAlgorithm and AdaptiveGemmGSUA, uses the block when
  the runtime GSU is 1; in its GSU>1 branch the MultipleBuffer slices go through the block where Solution sets
  _TDMStoreWorkspace (tdmStoreWorkspaceBypassReason), while the atomics and the MultipleBufferSingleKernel slots keep
  buffer_store. The reduced tile of a
  MultipleBufferSingleKernel GSU>1 branch goes to SrdTD, which addresses D while SrdD addresses the workspace, at
  the size of D. The block stores a tile that every wave of the workgroup staged, so the reduced tile takes it
  only where one workgroup reduces the tile with all its waves: with MbskPrefetchMethod 0 and a runtime GSU of at
  most gsuThreshold (2), where the workgroup of GSUSumIdx GSU-1 waits for the others. For a larger GSU, and with
  MbskPrefetchMethod 1, each wave takes the last decrement of its own synchronizer slot and reduces on its own.
  With MbskPrefetchMethod 0 globalWriteElements therefore generates the reduced tile twice, through the block and
  through buffer_store, and the runtime GSU picks the copy; with MbskPrefetchMethod 1 the reduced tile keeps
  buffer_store. A static GlobalSplitU > 1 shares its kernel with GlobalSplitU=-1 and a split-K setting overrides
  it, so the copy is picked at run time for it as well.
  StoreRemapVectorWidth applies to the blocks that keep buffer_store; a TDM block stages its own tile, D or the
  workspace slice, and skips the remap. In a block whose stores run in the CompactLoopStore loop, the block sets up the
  staged tile and loads C before the loop, steps the staged tile's base by each iteration's rows and stores the tile
  after the loop. The descriptors hold the pitch of the staged tile in data_size units (tile_dim0), MacroTile0 and the
  pad Solution derives with tdmStoreLdsPads, and the columns of a wave (tile_dim1) in 16 bits. The store vectors the
  block stages are checked by tdmStoreVectorRejectReason, once their widths are final.
  """
  if not state["TDMStoreInst"]:
    return None

  pt = state["ProblemType"]
  sixteenBit = pt["DestDataType"].isBFloat16() or pt["DestDataType"].isHalf()
  converted = sixteenBit or pt["DestDataType"].is8bitFloat()
  integer = (pt["DestDataType"].isInt32() or pt["DestDataType"].isInt8()) and pt["ComputeDataType"].isInt32()
  accumType = (pt["DestDataType"].isDouble() and pt["ComputeDataType"].isDouble()) \
    or (pt["DestDataType"].isSingleComplex() and pt["ComputeDataType"].isSingleComplex()) \
    or (pt["DestDataType"].isDoubleComplex() and pt["ComputeDataType"].isDoubleComplex())
  if not (integer or accumType) and (not pt["ComputeDataType"].isSingle()
                                    or not (pt["DestDataType"].isSingle() or (converted and pt["HighPrecisionAccumulate"]))):
    return "TDMStoreInst supports fp32 D, fp64, complex float and complex double D from accumulators of their type, " \
           "int32 and int8 D from int32 accumulators, and bf16, fp16, fp8 and bf8 D converted from fp32 accumulators"
  if not isPersistent(state) and state["GlobalSplitU"] not in (1, -1) \
     and state["GlobalSplitUAlgorithm"] not in ("MultipleBuffer", "MultipleBufferSingleKernel"):
    return "TDMStoreInst does not support GlobalSplitUAlgorithm %s with a static GlobalSplitU > 1. This is a policy, not " \
           "a limit of the block: the GlobalSplitU=-1 kernel of the same name, whose GSU>1 pass adds the slices " \
           "atomically on buffer_store, is accepted" % state["GlobalSplitUAlgorithm"]
  if state["AdaptiveGemm"] and not hasEpilogueSideEffects(pt):
    return "TDMStoreInst does not support AdaptiveGemm=1 without per-element outputs beyond C and D: such a kernel " \
           "stores each beta through one TDM block, with no store-width cascade for AdaptiveGemm=1 to extend"
  if state["UseSubtileImpl"]:
    return "TDMStoreInst does not support UseSubtileImpl"
  if isFusedA2A(pt):
    return "TDMStoreInst does not support FusedA2A"
  if pt.get("OutputPeerD", False):
    # The peer store is a tail recursion inside addStore, which a TDM block never reaches: it
    # collects its elements and stages them instead. The TDM block writes one tensor, SrdD or
    # SrdTD, so the peer partition's D would keep its initial value.
    return "TDMStoreInst does not support OutputPeerD"
  if state["StreamKAtomic"]:
    return "TDMStoreInst does not support StreamKAtomic: the kernel adds its tiles to D atomically instead of storing them"
  if state["PrefetchAcrossPersistent"]:
    return "TDMStoreInst does not support PrefetchAcrossPersistent, whichever instructions load A and B: with TDM " \
           "loads the waits for its C load and store would also wait for the next tile's prefetch, which TENSORcnt " \
           "completes before them, and leave the prefetch nothing to hide"
  if state["SuppressNoLoadLoop"] and state["TDMInst"] and not (state["HalfPLR"] or state["ReuseAcrossPersistent"]):
    return "TDMStoreInst does not support SuppressNoLoadLoop with TDM loads outside HalfPLR and ReuseAcrossPersistent: " \
           "the last PrefetchGlobalRead iterations then zero only the buffer SRD limits, so their tensor_load_to_lds " \
           "still read past K"
  if len(state["PackedC0IndicesX"]) != 1 or len(state["PackedC1IndicesX"]) != 1:
    return "TDMStoreInst requires one free index per operand, not packed free indices"
  if _tileDim0(state, int(pt["DestDataType"].numBytes())) > TDM_TILE_DIM_MAX or _waveColumns(state) > TDM_TILE_DIM_MAX:
    return "TDMStoreInst requires the staged tile's tile_dim0 (data_size units) and tile_dim1 (columns per wave) to fit 16 bits"
  return None


def tdmStoreWorkspaceBypassReason(state):
  """Return why the workspace writes of a TDMStoreInst solution keep buffer_store, or None where the TDM block also
  stores them.

  With TDMStoreInst the TDM block also stores the GSU>1 pass of a MultipleBuffer kernel at any static GlobalSplitU
  (tdmStoreRejectReason), and the parallel-reduction copy of a StreamK kernel, which globalWriteElements generates as
  a static-grid MultipleBuffer pass: each workgroup stages its tile of its GSU slice in the compute type and stores it
  at SrdD, which computeStoreSrdStartCommon moves to the slice, with the strides of D, which the host sets to the
  workspace's. The pass stores no beta*C, which the PostGSU kernel adds, so the block loads no C. The PostGSU kernel
  reads the slices after this kernel ends. A GSU MultipleBuffer kernel is not persistent, so its flush emits no wait
  for the store: the kernel ends after it, and s_endpgm waits for outstanding tensor stores (_storeWaitNeeded). The
  copy runs in a persistent kernel, whose next tile reuses the staged LDS, so its flush waits for its store and fences
  the staged tile as the tile handoff of that kernel needs, with the tdmStorePersistentFlush globalWriteElements takes
  before it makes the pass static. The partial tiles of a StreamK kernel go through emitTDMStorePartialsFlush, which
  waits for its store before the release fence that publishes the tile.

  Wherever the block cannot take the workspace writes they keep buffer_store, exactly as in a kernel without a
  workspace, and D still goes through the block: a workspace never makes TDMStoreInst reject a solution, a static
  GlobalSplitU > 1 MultipleBuffer one included. The cases and their technical reasons:

  - No workspace: a DataParallel kernel writes none, so only D goes through the block.
  - SingleBuffer and AtomicDest add the GSU slices atomically, and the TDM has no atomic store (its instructions are
    TENSOR_LOAD_TO_LDS, TENSOR_STORE_FROM_LDS, TENSOR_SAVE and TENSOR_STOP).
  - MultipleBufferSingleKernel: the workgroup that reduces a tile reads its slots back right after the other workgroups
    write them. tensor_store_from_lds writes them as streaming traffic that does not stay in L2, whatever cache hint
    the store carries, so that read-back goes to memory; buffer_store with the default temporal hint leaves them in L2,
    where the read-back hits. With AdaptiveGemmGSUA only these slots keep buffer_store (below). The partial tiles of a
    StreamK kernel are written the same way and their fixup also reads them from memory, but only the tiles the grid
    splits have partial tiles and each is read once, so the read-back touches a few tiles instead of every slot of
    every tile.
  - The copy of a StreamK kernel with another GlobalSplitUAlgorithm or with AdaptiveGemmGSUA is not a MultipleBuffer
    slice, which is what the block stores for the copy.
  - StreamK with CompactLoopStore runs its partial-tile batches in a runtime loop, while the partial-tile emitters
    stage every element at an LDS offset fixed at code generation and store the tile once, after the last batch.
  - Workspace vectors the staging cannot write whole (tdmStoreWorkspaceVectorBypassReason, asked once the widths are
    final). No admitted type reaches it: the compute element is 1, 2 or 4 times D's and the vector sizes the staging
    writes are closed under doubling, so the D check rejects first. It guards a future type.

  Not bypassed:

  - Per-element outputs beyond C and D (hasEpilogueSideEffects): the GSU>1 pass runs with GlobalSplitU 2 outside the
    persistent loop, where E, the gate residual and the AmaxD reduction are off, and turns a BiasSrc=D bias reduction
    off, so it writes none of them and its workspace store is one unmasked block (tdmStoreSinglePath).
  - The compute type: the block moves the bits of the partials without converting them. Every admitted compute type
    has 4-, 8- or 16-byte partials, a 16-byte element being two 8-byte data_size units, and the PostGSU kernel reads
    the workspace in the compute type.
  - AdaptiveGemmGSUA, compiled with either algorithm: globalWriteElements sets _GlobalAccumulation for the MB and the
    MBSK store of its GSU>1 pass, so the block takes the MultipleBuffer slice of MB (storesWorkspace) while the slots of
    MBSK keep buffer_store; the staged tile of MB counts against the whole kernel's LDS.
  - The static GlobalSplitU: it is not in the kernel name, and a GlobalSplitU=1 kernel holds the GSU>1 pass of the
    GlobalSplitU=-1 kernel of its name, so kernels of one name emit the same code.

  The staged workspace tile has D's columns and, in data_size units, D's tile_dim0 before any pad, which
  tdmStoreRejectReason bounds. Where the tile or the registers of a workspace store do not fit, the degradation rule of
  the module docstring applies.
  """
  if not state["TDMStoreInst"]:
    return "TDMStoreInst is off"
  if isPersistentDataParallel(state):
    return "a DataParallel kernel writes no workspace"
  if isPersistent(state):
    if state["GlobalSplitUAlgorithm"] != "MultipleBuffer" or state["AdaptiveGemmGSUA"]:
      return "the parallel-reduction copy of a StreamK kernel is a MultipleBuffer slice only with " \
             "GlobalSplitUAlgorithm MultipleBuffer and without AdaptiveGemmGSUA"
    if state["CompactLoopStore"]:
      return "a StreamK kernel with CompactLoopStore stores its partial tiles in a runtime loop"
  elif state["GlobalSplitUAlgorithm"] in ("SingleBuffer", "AtomicDest"):
    return "GlobalSplitUAlgorithm %s adds the GSU slices atomically, and the TDM has no atomic store" \
      % state["GlobalSplitUAlgorithm"]
  elif state["GlobalSplitUAlgorithm"] != "MultipleBuffer" and not state["AdaptiveGemmGSUA"]:
    return "the MultipleBufferSingleKernel slots keep buffer_store, whose read-back by the reducing workgroup hits in L2"
  return None


def tdmStoreVectorRejectReason(state):
  """Return why the TDM block cannot stage the D vectors of a TDMStoreInst solution, or None.

  Solution asks this once StoreVectorWidth, VectorWidthA and _VectorStore are final. emitTDMStoreStaging writes a
  vector of bps bytes as bps // width dsStore calls of width = min(bps, 32) bytes, so it writes every byte only when
  width divides bps and dsStore has that width: any other vector, such as the 48 bytes of fp64 at store vector width
  6, would lose its last bytes or stop at the assert of dsStore. emitTDMStoreLoadCElement reads the same vectors in
  pieces of at most 16 bytes, which cover every vector the staging covers. These are the vectors the buffer_store path
  of chooseGlobalWrite writes too, 1, 2, 4, 8 or 16 bytes or a multiple of 32 in 16-byte stores, and it asserts on any
  other, so the check turns away no vector that path stores.
  """
  if not state["TDMStoreInst"]:
    return None
  unstaged = _unstagedVector(state, int(state["ProblemType"]["DestDataType"].numBytes()))
  if unstaged:
    return "TDMStoreInst requires D vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u (vector width %u)" \
      % unstaged
  return None


def tdmStoreWorkspaceVectorBypassReason(state):
  """Return why the TDM block cannot stage the workspace vectors of a _TDMStoreWorkspace solution, or None; the
  workspace writes then keep buffer_store.

  tdmStoreVectorRejectReason for the compute-type elements the block stages in the GSU>1 pass, which Solution asks
  at the same point. That pass builds its store-width cascade without the cap of maxGwvw, which caps atomic stores
  only, so the block stages at the first width of _stagedVectorWidths: the GSU>1 pass writes no per-element output, so
  its workspace store is one block at that width. No admitted type reaches this check: the compute element is 1, 2 or
  4 times D's, and the vector sizes the staging writes are closed under doubling, so a workspace vector it cannot write
  implies a D vector it cannot write, which tdmStoreVectorRejectReason rejects first. It guards a future type.
  """
  if not state.get("_TDMStoreWorkspace", False):
    return None
  unstaged = _unstagedVector(state, int(state["ProblemType"]["ComputeDataType"].numBytes()))
  if unstaged:
    return "the TDM block stages workspace vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u " \
      "(vector width %u)" % unstaged
  return None


def _unstagedVector(state, bpe):
  """The (bytes, vector width) of the first vector of elements of bpe bytes that the TDM blocks stage and
  emitTDMStoreStaging cannot write whole, or None."""
  for width in _stagedVectorWidths(state):
    bps = width * bpe
    piece = min(bps, 32)
    if bps % piece or piece not in DS_STORE_WIDTHS:
      return bps, width
  return None


def _stagedVectorWidths(state):
  """The vector widths at which the TDM blocks stage their tile, D or the workspace slice. The store-width cascade
  starts at StoreVectorWidth on a WMMA kernel and at VectorWidthA on a VALU kernel, or at 1 without _VectorStore, and
  halves down to 1; generateBetaModules gets only its first and last widths with AdaptiveGemm=0 or LocalSplitU > 1. A
  TDM block stages at the first width, except that with per-element outputs beyond C and D (hasEpilogueSideEffects) each
  block stages at its own. The first width is not capped by KernelWriterAssembly.maxGwvw, which caps only atomic stores,
  so the non-atomic GSU>1 pass of a MultipleBuffer or MultipleBufferSingleKernel kernel, whose workspace block
  tdmStoreWorkspaceVectorBypassReason checks, starts its cascade at the same width."""
  first = state["StoreVectorWidth"] if state["EnableMatrixInstruction"] else state["VectorWidthA"]
  first = first if state["_VectorStore"] else 1
  if not hasEpilogueSideEffects(state["ProblemType"]):
    return [first]
  if state["AdaptiveGemm"] and state["LocalSplitU"] == 1:
    return [first >> shift for shift in range(first.bit_length())]
  return [first, 1]


def _waveColumns(kernel):
  """The columns of the tile each wave stores: MacroTile1 over the waves, rounded up."""
  return -(-kernel["MacroTile1"] // (kernel["NumThreads"] // kernel["WavefrontSize"]))


def _unevenColumns(kernel):
  """Whether MacroTile1 is not a multiple of the number of waves, so the columns of the last waves reach past
  the tile."""
  return kernel["MacroTile1"] % (kernel["NumThreads"] // kernel["WavefrontSize"]) != 0


def _dataUnits(bpe):
  """The TDM data_size units of an element of bpe bytes: data_size is at most 8 bytes, so a complex double element is
  two units."""
  return bpe // min(bpe, 8)


def tdmStoreLdsPads(state, bpe=None):
  """The pads, in elements of D, that Solution may give the staged D tile as _TDMStoreLdsPad, best first. The pad is
  fixed at codegen and no parameter sets it: Solution gives every TDMStoreInst kernel the first pad and steps down the
  list while the padded tile alone takes the kernel past MaxLDS, so the pad never rejects a kernel that fits without
  one. The pad rows lie outside the tensor: the TDM store drops them and the C load fills them with zeros.

  The LDS has 64 banks of 4 bytes, so a staging store serializes on the lanes that write different dwords of one bank.
  A pad of P bytes per column moves column c of the staged tile by c * P bytes. The unpadded pitch, MacroTile0 * bpe
  bytes, is normally a multiple of the 256 bytes the banks span, so without a pad every staged column starts in the
  same bank and only the pad decides which banks the lanes of a store reach.

  Without SourceSwap the 16 lanes of a half-wave stage 16 columns, VectorWidthB columns apart, each lane writing rows of
  its output vector, and the other half-wave stages the next eight rows of the same columns. Neighbouring lanes are then
  VectorWidthB * P bytes apart, and when each lane stages its vector in 16-byte stores, StoreVectorWidth * bpe of 16
  or more, those stores cover the banks without overlap only when that distance is an odd multiple of 16 bytes; a
  wider vector takes several 16-byte stores, each at the same lane spacing. At an odd VectorWidthB a pad of 16 bytes
  does this, provided MacroTile0 * bpe is a multiple of 32 bytes, which holds for every MacroTile0 a multiple of 16
  with D of 2 bytes or more; it also keeps every column 16-byte aligned. Narrower stores keep 8 bytes: at an odd
  VectorWidthB the stores of a half-wave already reach separate banks with 8 bytes. At an even VectorWidthB the pad is
  8 bytes: at a VectorWidthB of 2 the distance is 16 bytes, and above it at most VectorWidthB / 2 lanes share a bank.
  A pad below 8 bytes would separate those lanes but leaves the 16-byte stores of odd columns only 4-byte aligned, so
  it is only the fallback while 8 bytes do not fit. An element of 8 bytes or more pads by whole elements.

  With SourceSwap the 16 lanes of a half-wave stage consecutive rows of one column, so no pitch puts two of them in one
  bank, and the two half-waves stage columns 8 * VectorWidthB apart, which start in the same bank without a pad, so a
  staging store serializes at most two ways. A pad of 4 bytes would separate the half-waves, but it lengthens every
  column the TDM store reads and leaves the columns only 4-byte aligned, which costs more than the two-way
  serialization saves, so with SourceSwap the pad is 0, as it is without TDMStoreInst.

  Every pad is a whole number of DWORDs, and a pad that would take tile_dim0 past 16 bits is left out. A pad whose
  bytes are not a multiple of the widest DS access of a staged vector, min(its bytes, 16), leaves that access below its
  native alignment: the pad of 8 bytes leaves the 16-byte staging stores of odd columns 8-byte aligned, and its 4-byte
  fallback 4-byte aligned. That is correct only in the UNALIGNED SH_MEM_CONFIG.alignment_mode, which the KFD sets for
  the queues it creates, since the other modes clear the low address bits.

  bpe is D's unless given: tdmStoreWorkspaceLdsPads passes the compute type's for the staged workspace tile."""
  if not state["TDMStoreInst"]:
    return [0]
  bpe = bpe or int(state["ProblemType"]["DestDataType"].numBytes())
  units = _dataUnits(bpe)
  vwb = state["VectorWidthB"]
  if state["SourceSwap"]:
    padBytes = []
  else:
    oddVwb = state["EnableMatrixInstruction"] and vwb % 2 == 1 and state["MacroTile0"] * bpe % 32 == 0
    store16 = state["StoreVectorWidth"] * bpe >= 16
    padBytes = ([16] if oddVwb and store16 else []) + [8] + ([4] if bpe <= 4 else [])
  pads = list(dict.fromkeys(max(1, b // bpe) for b in padBytes))
  return [pad for pad in pads if (state["MacroTile0"] + pad) * units <= TDM_TILE_DIM_MAX] + [0]


def tdmStoreWorkspaceLdsPads(state):
  """The pads, in compute-type elements, that Solution may give the staged workspace tile as _TDMStoreWorkspaceLdsPad,
  best first: those of tdmStoreLdsPads for the compute type's elements, which the block stages with the lanes and
  vectors it stages D with. Only a _TDMStoreWorkspace kernel has one: its TDM block stages the MultipleBuffer slice of
  the GSU>1 pass or of the StreamK parallel-reduction copy at a pitch, while the thread-linear partial tiles take none.
  Solution steps the pad down like _TDMStoreLdsPad, before it (the degradation rule of the module docstring)."""
  if not state.get("_TDMStoreWorkspace", False):
    return [0]
  return tdmStoreLdsPads(state, int(state["ProblemType"]["ComputeDataType"].numBytes()))


def tdmStorePitch(kernel, workspace=False):
  """The elements from one column of a staged tile to the next: MacroTile0 and the pad rows of _TDMStoreLdsPad, which
  Solution derives for a TDMStoreInst kernel, or with workspace those of _TDMStoreWorkspaceLdsPad, the pad of the
  staged workspace tile; a kernel without the pad has none."""
  return kernel["MacroTile0"] + kernel.get("_TDMStoreWorkspaceLdsPad" if workspace else "_TDMStoreLdsPad", 0)


def _tileDim0(kernel, bpe):
  """tile_dim0 of the staged D tile's descriptors: its pitch in the data_size units of its elements of bpe bytes."""
  return tdmStorePitch(kernel) * _dataUnits(bpe)


def _transferredColumns(state):
  """The columns the waves that transfer stage: MacroTile1 rounded up to a multiple of a wave's columns."""
  columns = _waveColumns(state)
  return -(-state["MacroTile1"] // columns) * columns


def tdmStoreWorkspaceLdsBytes(state):
  """Return the LDS bytes the staged workspace tile takes at once, at its pitch (0 without _TDMStoreWorkspace): its
  longest segment where Solution stages it in segments (_TDMStoreWorkspaceSegmentBlocks), else the whole tile, the part
  of tdmStoreLdsReservation that Solution weighs when it steps down _TDMStoreWorkspaceLdsPad. The thread-linear partial
  tiles of a StreamK kernel are staged in the same reservation."""
  if not state.get("_TDMStoreWorkspace", False):
    return 0
  blocks = state.get("_TDMStoreWorkspaceSegmentBlocks")
  if blocks:
    return tdmStoreWorkspaceSegmentBytes(state, blocks, state.get("_TDMStoreWorkspaceLdsPad", 0))
  return tdmStorePitch(state, workspace=True) * _transferredColumns(state) \
    * int(state["ProblemType"]["ComputeDataType"].numBytes())


def tdmStoreLdsBytes(state):
  """Return the LDS bytes of the D tile the TDM block stages in LDS (0 without TDMStoreInst).

  The reservation follows the parameter, not the store blocks tdmStoreBlocks picks for the kernel, and
  covers the columns of the waves that transfer, at the pitch tdmStorePitch: MacroTile1 rounded up to a multiple of
  a wave's columns, since a wave that straddles the end of the tile loads and stores all of its columns, and its
  tensor_load_to_lds writes zeros past the column bound. A wave whose first column lies past the tile skips its
  transfer. Reserving too much costs LDS only; reserving too little would stage over live LDS.
  """
  if not state["TDMStoreInst"]:
    return 0
  return tdmStorePitch(state) * _transferredColumns(state) * int(state["ProblemType"]["DestDataType"].numBytes())


def tdmStoreLdsReservation(state):
  """Return the LDS bytes Solution reserves at _TDMStoreLdsOffset for the staged tiles (0 without TDMStoreInst): the
  D tile (tdmStoreLdsBytes) and, with _TDMStoreWorkspace, the workspace tile (tdmStoreWorkspaceLdsBytes, one segment of
  it where it is staged in segments), each at its pitch. The block stages them in passes of the kernel that never run
  together, so the reservation holds the larger: the D tile wherever the workspace tile is staged in segments."""
  return max(tdmStoreLdsBytes(state), tdmStoreWorkspaceLdsBytes(state))


# A segment of the staged workspace tile that a store batch stages: index of count, the columns of every segment but the
# last, which may be shorter, and whether the batch stages the last elements of its segment, after which the block
# stores the segment.
TDMStoreSegment = namedtuple("TDMStoreSegment", "index count columns last")


def _columnBlocks(state):
  """The column blocks of the tile: the contiguous column ranges that one index of the outer element loop (d1) covers
  across the waves. With matrix instructions a wave tile index spans MatrixInstN x MatrixInstBN x MIWaveGroup[1]
  columns, VectorWidthB times, so the tile has MIWaveTile[1] / VectorWidthB blocks; without them it has one."""
  if not state["EnableMatrixInstruction"]:
    return 1
  return max(1, state["MIWaveTile"][1] // state["VectorWidthB"])


def _segmentColumns(state, blocks):
  """The columns the waves transfer for a segment of `blocks` column blocks: its columns rounded up to a multiple of a
  wave's columns of the segment, as _transferredColumns rounds the tile's."""
  columns = state["MacroTile1"] // _columnBlocks(state) * blocks
  perWave = -(-columns // (state["NumThreads"] // state["WavefrontSize"]))
  return -(-columns // perWave) * perWave


def tdmStoreWorkspaceSegmentBytes(state, blocks, pad):
  """The LDS bytes of a segment of `blocks` column blocks of the staged workspace tile at pitch MacroTile0 + pad."""
  return (state["MacroTile0"] + pad) * _segmentColumns(state, blocks) \
    * int(state["ProblemType"]["ComputeDataType"].numBytes())


def tdmStoreWorkspaceSegments(state):
  """(segments, blocks, pad) of the staged workspace tile of a _TDMStoreWorkspace kernel: segments of `blocks` column
  blocks (_columnBlocks), the last holding the rest, with blocks the most whose segment fits the region of the staged
  D tile at D's final pad (tdmStoreLdsBytes), so the tile stages in the fewest segments, and pad the first of
  tdmStoreWorkspaceLdsPads that keeps that count, so the workspace adds no LDS to the kernel. (0, 0, None) where not
  even one column block fits: the compute type is wider than D and the tile has too few column blocks along N."""
  region = tdmStoreLdsBytes(state)
  total = _columnBlocks(state)
  fits = {}
  for pad in tdmStoreWorkspaceLdsPads(state):
    blocks = next((b for b in range(total, 0, -1) if tdmStoreWorkspaceSegmentBytes(state, b, pad) <= region), 0)
    if blocks:
      fits.setdefault(-(-total // blocks), (blocks, pad))
  if not fits:
    return 0, 0, None
  segments = min(fits)
  return (segments,) + fits[segments]


def tdmStoreWorkspaceBatchSegments(kernel, atomic, tdmStoreLdsBase, numElements):
  """(segments, elements of every segment but the last) of a store that stages its tile in more than one segment: the
  workspace store of a _TDMStoreWorkspace kernel through the TDM block tdmStoreLdsBase, whose numElements elements
  hold as many elements in each column block; (0, numElements) for any other store."""
  segments = kernel.get("_TDMStoreWorkspaceSegments", 0)
  if tdmStoreLdsBase is None or not kernel.get("_TDMStoreWorkspace", False) or not storesWorkspace(kernel, atomic) \
      or segments <= 1:
    return 0, numElements
  blocks = _columnBlocks(kernel)
  assert numElements % blocks == 0, "every column block holds as many elements"
  return segments, numElements // blocks * kernel["_TDMStoreWorkspaceSegmentBlocks"]


def storesFinalD(kernel, atomic):
  """Whether a store block writes D's final elements: not atomically and not to a GSU workspace. The
  MultipleBufferSingleKernel store writes the reduced tile to D; it counts with MbskPrefetchMethod 0, whose kernel
  also keeps a buffer_store copy of it (tdmStoreRejectReason)."""
  if kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel":
    return not atomic and kernel.get("MbskPrefetchMethod") == 0
  return not atomic and kernel["_GlobalAccumulation"] in (None, "PartialsBuffer")


def storesWorkspace(kernel, atomic):
  """Whether a store block writes the workspace of a GSU MultipleBuffer kernel, the workspace store TDMStoreInst also
  covers: not atomically, in its GSU>1 pass. A persistent kernel runs that pass as its StreamK parallel-reduction copy,
  also as a MultipleBuffer, whose per-split slice the block stores the same way."""
  return not atomic and kernel["_GlobalAccumulation"] == "MultipleBuffer"


def tdmStoreBlocks(kernel, edge, atomic, vectorWidths):
  """Return the vector widths of the store blocks of one beta that store through the TDM block.

  vectorWidths are the store blocks generateBetaModules builds, the store-width cascade: the widest,
  of the store vector width, holds the NonEdge path and, with edge, the masked EdgeN path; the
  narrower ones are masked. EdgeM is every masked block narrower than the store vector width and the
  narrowest one; without edge the one block is unmasked, NonEdge, and generateBetaModules picks the
  NonEdge path of a store with edge the same way, with edge=False. TDMStoreInst on sends every path
  through the TDM block, so with edge that is every block of the cascade. In a picked block the TDM
  block replaces the store. A final-D store keeps its edge blocks with TDMStoreInst only in a kernel with
  per-element outputs beyond C and D (hasEpilogueSideEffects), whose TDM blocks of the edge paths keep the
  masks and vector width of their block; any other one reaches generateBetaModules without edge, as the one
  block of the store vector width (tdmStoreSinglePath). Only a block that storesFinalD uses it, not a GSU or
  StreamK partial-tile store, except that the blocks of the workspace store of a _TDMStoreWorkspace kernel, a GSU
  MultipleBuffer slice (storesWorkspace), are picked the same way.
  """
  if not _storesThroughTDM(kernel, atomic):
    return set()
  return set(vectorWidths) if edge else {max(vectorWidths)}


def _storesThroughTDM(kernel, atomic):
  """Whether the blocks of a store go through the TDM block: with TDMStoreInst a final-D store, and the workspace store
  of a _TDMStoreWorkspace kernel."""
  return kernel["TDMStoreInst"] and (storesFinalD(kernel, atomic) or (
    kernel.get("_TDMStoreWorkspace", False) and storesWorkspace(kernel, atomic)))


def tdmStoreSinglePath(kernel, edge, atomic):
  """Whether a store with edge blocks goes to generateBetaModules as one TDM block in place of its store-width
  cascade.

  With TDMStoreInst on every block of a store that storesFinalD stores through the TDM block, and without
  per-element outputs beyond C and D (hasEpilogueSideEffects) each would be generated like the NonEdge path, at
  the widest vector width and without masks: the same block. tensor_dim bounds the edge tiles, so
  globalWriteElements passes such a store without edge and with the widest vector width only, and each beta
  gets that block alone: no edge check, no EdgeN or EdgeM block and none of their labels. A store without edge
  blocks, such as the OptNLL store, is one block already. A kernel with such outputs keeps the cascade for its
  final-D store, whose edge blocks need their masks. The workspace store of a _TDMStoreWorkspace kernel goes the same
  way: tensor_dim bounds its GSU slice, which has the shape of
  D, and the GSU>1 pass that writes it writes no output beyond C and D (tdmStoreWorkspaceBypassReason).
  """
  return edge and _storesThroughTDM(kernel, atomic) \
    and (storesWorkspace(kernel, atomic) or not hasEpilogueSideEffects(kernel["ProblemType"]))


def storeRemapVectorWidth(kernel, tdmStoreLdsBase):
  """The StoreRemapVectorWidth of a store block: a TDM block, which has the base of the staged tile in
  tdmStoreLdsBase, stages its own tile, D or the workspace slice, so only a buffer_store block remaps D through LDS."""
  return kernel["StoreRemapVectorWidth"] if tdmStoreLdsBase is None else 0


def _storesWorkspaceBlock(gwb):
  """Whether gwb's TDM block stores the workspace rather than D."""
  return gwb.kernel.get("_TDMStoreWorkspace", False) and storesWorkspace(gwb.kernel, False)


def tdmStagedBpe(gwb):
  """The bytes of an element of the tile gwb's TDM block stages: D's, bpeCexternalGSU1, in a final-D block, and in a
  workspace block the bpeCexternal its buffer_store would write, which is the compute type's in the GSU>1 pass and
  what tdmStoreLdsReservation reserves."""
  states = gwb.parentWriter.states
  if not _storesWorkspaceBlock(gwb):
    return states.bpeCexternalGSU1
  assert states.bpeCexternal == states.bpeCinternal, "a workspace TDM block stages compute-type elements"
  return states.bpeCexternal


def tdmStagedPitch(gwb):
  """The pitch, in elements, of the tile gwb's TDM block stages: the workspace tile's in a workspace block and D's in
  a final-D block (tdmStorePitch). The two tiles never live at once, so each keeps the pad that suits its elements."""
  return tdmStorePitch(gwb.kernel, workspace=_storesWorkspaceBlock(gwb))


def tdmStoreModifiers(asmCaps, kernel, tc="D"):
  """Return the TENSORModifiers of the TDM block's transfer of tensor tc, from its hints as addStore and
  addLoad decode them: the tensor_store_from_lds of D, or the tensor_load_to_lds of C."""
  hints = [(kernel["NonTemporal%s" % tc], TemporalHint(kernel.get("TemporalHint%s" % tc, 0)),
            NonVolatile(kernel.get("NonVolatile%s" % tc, 0)))]
  return tdmCacheModifiers(asmCaps, hints, is_store=tc == "D")


def _cLoadNoopAtomic(gwb, saveExec) -> Module:
  """The LDS no-op atomic (ldsNoopAtomic) ahead of the TDM load of C, which writes the staged tile, naming the staged
  tile's memory token. DS stores can precede that load: those of a main loop that writes LDS with DS stores, of the
  epilogue vectors and of other features, so every block that loads C runs it. It ORs LDS dword 0 with the staged
  tile's base register as address and data, since the base is written only after the barrier that, with the dscnt
  wait before it, completes the no-op atomic before any wave's load of C."""
  base = gwb.tdmStoreLdsBase
  return ldsNoopAtomic(base, base, saveExec, gwb.kernel["WavefrontSize"], 0, [_stagedTileToken(gwb)],
                       "no-op atomic before the TDM load of C", stinkyTofuSchedules(gwb.kernel))


def emitTDMStoreSetup(gwb) -> Module:
  """Fence the main-loop LDS and compute this thread's byte address in the staged D tile.

  The tile is staged M-contiguous, its columns tdmStagedPitch elements apart, from LDS offset _TDMStoreLdsOffset,
  after the epilogue vectors. It lies over the main-loop buffers, so every wave is fenced here before the staged
  tile is written; in-flight tensor_load_to_lds are drained first when A or B is loaded with them. On ISA 12.5
  (isLdsNoopAtomicIsa) a block that loads C runs the LDS no-op atomic (_cLoadNoopAtomic) before the fence.
  """
  module = Module("TDMStoreSetup")
  kw = gwb.parentWriter
  # enableTDMMetadata requires TDMInst > 0 (enableTDMA or enableTDMB), so the metadata load is drained too.
  if gwb.kernel["enableTDMA"] or gwb.kernel["enableTDMB"]:
    module.add(SWaitTensorcnt(tensorcnt=0, comment="drain tensor_load_to_lds before reusing its LDS"))
  if gwb.tdmStoreLoadC and isLdsNoopAtomicIsa(gwb.kernel):
    with kw.allocTmpSgpr(gwb.kernel["WavefrontSize"] // 32, tag="TDMStoreInst load-C no-op atomic exec") as saveExec:
      module.add(_cLoadNoopAtomic(gwb, saveExec.idx))
    module.add(SWaitCnt(dscnt=0, comment="DS stores and the no-op atomic done before the TDM load of C"))
  module.add(kw._syncThreads(gwb.kernel, "all waves are done with the main-loop LDS"))
  base = gwb.tdmStoreLdsBase
  mt0 = gwb.kernel["MacroTile0"]
  pitch = tdmStagedPitch(gwb)
  module.add(SMulI32(dst=sgpr(gwb.tmpS01), src0=sgpr("WorkGroup1"), src1=gwb.kernel["MacroTile1"], comment="wg1*MT1"))
  module.add(VSubU32(dst=vgpr(base), src0=vgpr(kw.vgprs.coord1), src1=sgpr(gwb.tmpS01), comment="tile column = coord1 - wg1*MT1"))
  module.add(VMulLOU32(dst=vgpr(base), src0=vgpr(base), src1=pitch, comment="* MT0" if pitch == mt0 else "* MT0 + pad"))
  module.add(VAddU32(dst=vgpr(base), src0=vgpr(base), src1=vgpr(kw.vgprs.coord0), comment="+ coord0"))
  module.add(SMulI32(dst=sgpr(gwb.tmpS01), src0=sgpr("WorkGroup0"), src1=mt0, comment="wg0*MT0"))
  module.add(VSubU32(dst=vgpr(base), src0=vgpr(base), src1=sgpr(gwb.tmpS01), comment="- wg0*MT0"))
  bpe = tdmStagedBpe(gwb)
  if bpe > 1:
    module.add(VLShiftLeftB32(dst=vgpr(base), shiftHex=int(log2(bpe)), src=vgpr(base), comment="* bpe"))
  if gwb.kernel["_TDMStoreLdsOffset"]:
    module.add(VAddU32(dst=vgpr(base), src0=gwb.kernel["_TDMStoreLdsOffset"], src1=vgpr(base), comment="+ LDS offset of the staged tile"))
  return module


def tdmStoreLdsSplit(offset, span=0):
  """Split a staged-tile byte offset into (fold into the address register, DS instruction offset).

  span is how far ABOVE the returned offset the caller will still address. An element wider than one DS
  instruction is written piece by piece as offset + piece * width, so the piece that has to fit the 16-bit
  offset field is the last one, not the first.

  Folding a whole multiple of 64 KiB keeps the fold cheap, but only while the remainder still leaves room
  for the span; otherwise the element's whole offset is folded, which puts its pieces in [0, span].
  """
  if offset + span <= DS_OFFSET_MAX:
    return 0, offset
  high = offset & ~DS_OFFSET_MAX
  if (offset - high) + span > DS_OFFSET_MAX:
    high = offset
  return high, offset - high


def _tdmStoreLdsAddress(gwb, module: Module, coordOffset0, coordOffset1, span=0, folded=None, foldRead=False):
  """Return the VGPR and DS offset of element (coordOffset0, coordOffset1) of the staged tile, and the fold tmpVgpr
  then holds. folded is the fold tmpVgpr already holds, base + folded, when the caller knows that nothing has written
  tmpVgpr since; an element with that fold reuses it. foldRead says that a DS access issued since the last wait for
  VM_VSRC may still be reading tmpVgpr as its address."""
  # A batch of a workspace tile staged in segments stages its segment from the start of the region.
  segment, first = getattr(gwb, "tdmStoreSegment", None), getattr(gwb, "tdmSegmentColumn", 0)
  if segment is not None:
    assert 0 <= coordOffset1 - first < segment.columns, "a batch stages columns of its segment"
  offset = ((coordOffset1 - first) * tdmStagedPitch(gwb) + coordOffset0) * tdmStagedBpe(gwb)
  high, low = tdmStoreLdsSplit(offset, span)
  if not high:
    return gwb.tdmStoreLdsBase, low, folded
  if high != folded:
    # Expert scheduling turns off the hardware VM_VSRC and VA_VDST checks: the fold must not overwrite tmpVgpr before
    # an earlier DS access has read it as its address, and the next DS access reads the new fold.
    expert = gwb.kernel.get("ExpertSchedulingMode", 0) > 0
    if expert and foldRead:
      module.add(SWaitAlu(vm_vsrc=0, comment="DS accesses done reading the previous fold"))
    module.add(VAddU32(dst=vgpr(gwb.tmpVgpr), src0=hex(high), src1=vgpr(gwb.tdmStoreLdsBase), comment="LDS offset above 64 KiB"))
    if expert:
      module.add(SWaitAlu(va_vdst=0, comment="fold written before a DS access reads it"))
  return gwb.tmpVgpr, low, high


def _foldReadDone(gwb, module: Module, comment):
  """Wait until the DS accesses issued so far have read tmpVgpr, their address, before code outside the TDM block
  writes it: expert scheduling turns off the hardware VM_VSRC check."""
  if gwb.kernel.get("ExpertSchedulingMode", 0) > 0:
    module.add(SWaitAlu(vm_vsrc=0, comment=comment))


def _handoffBarriersLds(kernel):
  """Whether the persistent tile handoff already ends with a workgroup barrier, so the TDM flush adds none.

  This mirrors the predicate in WorkAssignment.splitPersistentTileHandoff, which is where the handoff
  decides whether to emit one, for the kernels TDMStoreInst accepts: the handoff also drops its epilogue-vector
  term with PrefetchAcrossPersistent, which tdmStoreRejectReason rejects. Both guard the same hazard: a slow
  wave still reading the staged tile when the next tile writes LDS. Where the handoff emits the barrier, a
  second one here orders nothing and only costs a wait on every tile.

  The queue term holds for a DynamicWorkQueue kernel: DynamicWorkQueue.closeLoop emits both phases of the
  handoff before its back-edge, and the next work item is checked for exhaustion only after re-entry, so
  every tile ends with the barrier. A Hybrid kernel runs StaticGrid.closeLoop, which has no
  queue barrier, on its static arm, so it does not count here (_hybridStaticArmOnly). With
  DebugPersistentKernelLoopForever the handoff drops the queue barrier, and the flush keeps its own whatever the
  other terms say.
  """
  if kernel.get("DebugPersistentKernelLoopForever", False):
    return False
  multiWave = kernel["NumThreads"] > kernel["WavefrontSize"]
  epilogue = kernel.get("_PersistentVectorEpilogueLds", False)
  cluster = persistentSpatialCluster(kernel) and kernel.get("ClusterBarrier", True)
  queue = kernel.get("WorkAssignment") == "DynamicWorkQueue"
  return bool(multiWave or epilogue or cluster or queue)


def _hybridStaticArmOnly(kernel):
  """Whether a persistent kernel whose handoff has no other barrier lacks it on one runtime arm only: Hybrid.closeLoop
  runs DynamicWorkQueue.closeLoop, whose handoff ends every tile with a barrier, when WorkAssignmentMode is
  not 0, and StaticGrid.closeLoop, which has none, when it is 0. WorkAssignmentMode is the same in every wave,
  so the flush can branch around its barrier on the dynamic arm."""
  return kernel.get("WorkAssignment") == "Hybrid" and not kernel.get("DebugPersistentKernelLoopForever", False)


def _stagedTileToken(gwb):
  """The memory token of the staged tile's LDS accesses: that of the main-loop buffer the tile lies over.
  tdmStoreRejectReason rejects PrefetchAcrossPersistent, whose next tile's loads would write those buffers during
  the epilogue."""
  return gwb.parentWriter.states.memTokenLdsBuffer0


def emitTDMStoreLoadCElement(gwb, addrCalc, data, vc0) -> Module:
  """Read this element's C vector from the staged tile, where its D is staged later.

  An odd 2-byte fp16 element goes to the high half of its own VGPR, where readInput loads it, with
  ds_load_u16_d16_hi. Only that half is read afterwards: the beta multiply selects it with op_sel.
  tdmStoreRejectReason admits fp16 D only from fp32 accumulators, so readInput's low-half rule for HHH_WMMA kernels
  never applies here. A 1-byte element, fp8, bf8 or int8 C at vector width 1, goes to the low byte of its VGPR with
  ds_load_u8, which zero-fills the rest as readInput's byte load does on gfx1250. A DS load reads at most 16 bytes,
  so a wider vector, such as bf16 at store vector width 16, is read 16 bytes at a time.
  """
  module = Module("TDMStoreLoadCElement")
  kw = gwb.parentWriter
  bpl = kw.states.bpeCexternalGSU1 * gwb.gwvw
  # The read-back of each element is emitted between other code of the element loop, which may write tmpVgpr.
  addr, offset, _ = _tdmStoreLdsAddress(gwb, module, addrCalc.coordOffset0, addrCalc.coordOffset1,
                                        span=max(0, bpl - min(bpl, 16)))
  comment = "load C element (%u, %u)" % (addrCalc.coordOffset0, addrCalc.coordOffset1)
  memToken = MemTokenData([_stagedTileToken(gwb)])
  if bpl == 2 and gwb.kernel["ProblemType"]["DestDataType"].isHalf() and vc0 % 2:
    inst = DSLoadD16HIU16(dst=vgpr(data), src=vgpr(addr), ds=DSModifiers(offset=offset), comment=comment)
    inst.setMemToken(memToken)
    module.add(inst)
  elif bpl == 1:
    inst = DSLoadU8(dst=vgpr(data), src=vgpr(addr), ds=DSModifiers(offset=offset), comment=comment)
    inst.setMemToken(memToken)
    module.add(inst)
  else:
    width = min(bpl, 16)
    for piece in range(bpl // width):
      module.add(dsLoad(width, dst=vgpr(data + piece * width // kw.states.bpr, max(1, width // kw.states.bpr)),
                        src=vgpr(addr), ds=DSModifiers(offset=offset + piece * width), comment=comment,
                        memToken=memToken))
  if addr == gwb.tmpVgpr:
    _foldReadDone(gwb, module, "C read done with tmpVgpr before other code writes it")
  return module


def emitTDMStoreStaging(gwb, stagedElements) -> Module:
  """Write this batch's packed D elements to their (M, N) position in the staged tile.

  An element spans the registers of its type from ValuC + sumIdx times their number, as addStore stores it: two
  for fp64 and complex float. dsStore writes at most 32 bytes, as two 16-byte stores, so a wider vector, such as fp32 at store vector
  width 16, is staged 32 bytes at a time.
  """
  from .PackData import formatting
  module = Module("TDMStoreStaging")
  kw = gwb.parentWriter
  bpe = tdmStagedBpe(gwb)
  bps = bpe * gwb.gwvw
  width = min(bps, 32)
  numRegs = max(1, width // kw.states.bpr)
  regsPerElement = max(1, bpe // kw.states.bpr)
  # Only the DS stores below run between the elements of the batch, and they write no VGPR, so a fold added to
  # tmpVgpr for one element still holds for the next.
  folded, foldRead = None, False
  for sumIdx, coordOffset0, coordOffset1 in stagedElements:
    # A 32-byte piece is two 16-byte DS stores, so the span counts the 16 bytes one DS instruction writes.
    addr, offset, fold = _tdmStoreLdsAddress(gwb, module, coordOffset0, coordOffset1,
                                             span=max(0, bps - min(width, 16)), folded=folded, foldRead=foldRead)
    foldRead = (foldRead and fold == folded) or addr == gwb.tmpVgpr
    folded = fold
    for piece in range(bps // width):
      src = vgpr(formatting(sumIdx * regsPerElement + piece * numRegs, "ValuC+", kw.states.c.startVgprValu), numRegs)
      module.add(dsStore(width, dstAddr=vgpr(addr), src=src, ds=DSModifiers(offset=offset + piece * width),
                         comment="stage D element (%u, %u)" % (coordOffset0, coordOffset1),
                         memToken=MemTokenData([_stagedTileToken(gwb)])))
  if foldRead:
    _foldReadDone(gwb, module, "staging done with tmpVgpr before other code writes it")
  return module


def _tdmStoreDescriptor(gwb, module: Module, tdm, g0, g1, tmp, tc, segment=None):
  """Fill the descriptor of this wave's columns of the tile of tensor tc (C or D) and of the staged tile.

  Each wave covers ceil(MacroTile1/numWaves) consecutive columns: tile tdmStagedPitch x those columns, M-contiguous
  from the LDS address of its first column, global address Srd<tc> (SrdTD for the reduced tile of MultipleBufferSingleKernel) + (column*Stride<tc> + wg0*MT0)*bpe,
  and tensor_dim0/1 the part of the tile inside SizeI and SizeJ, with tensor_dim0 at most MT0 at a padded pitch so
  that the pad rows lie outside the tensor. The first of the two tmp SGPRs is left
  at the first column of the wave. When MacroTile1 is not a multiple of the number of waves, the columns
  of the last waves reach past the tile, so tensor_dim1 ends at the column bound min(SizeJ, (wg1+1)*MT1),
  which the second tmp SGPR keeps. The LDS and global addresses are computed in their group0 words, and the
  other temporaries live in group1+5 and group1+6 until setTensorStride0 writes them last, so the block needs
  two SGPRs of any alignment besides the descriptor: the epilogue of a kernel with many live SGPRs may have no
  aligned run of four left. The block assumes one free index per operand, as every GEMM problem
  type has, so PackedC0IndicesX and PackedC1IndicesX hold one index each; tdmStoreRejectReason rejects any
  other kernel before its descriptor is built. TDM data_size is at most 8 bytes, so a
  complex double element is two 8-byte units, in which tensor_dim0, tile0 and the stride count, the doubled stride in
  the 48 bits of its field; the byte offsets and the staged tile do not change. In a workspace block
  tensor D is the GSU slice of the workspace at SrdD, and bpe and the pitch are the workspace tile's. For a segment
  (TDMStoreSegment) of a workspace tile staged in segments, the waves share the segment's columns the same way, from
  its first column, the region holds the segment from its start, and tensor_dim1 ends at the end of the segment
  (_segmentEnd).
  """
  assert len(gwb.kernel["PackedC0IndicesX"]) == 1 and len(gwb.kernel["PackedC1IndicesX"]) == 1, \
    "the TDM block assumes one free index per operand"
  kw = gwb.parentWriter
  bpe = tdmStagedBpe(gwb)
  units = _dataUnits(bpe)
  mt0 = gwb.kernel["MacroTile0"]
  pitch = tdmStagedPitch(gwb)
  ws = gwb.kernel["WavefrontSize"]
  colsPerWave = _waveColumns(gwb.kernel)
  if segment is not None:
    colsPerWave = -(-segment.columns // (gwb.kernel["NumThreads"] // ws))
  stride1 = "Stride%s%s" % (tc, kw.states.indexChars[gwb.kernel["PackedC1IndicesX"][0]])
  srd = "SrdTD" if tc == "D" and gwb.kernel["_GlobalAccumulation"] == "MultipleBufferSingleKernel" else "Srd" + tc
  sizeI = kw.sizeRef(gwb.kernel["ProblemType"]["Index0"])
  sizeJ = kw.sizeRef(gwb.kernel["ProblemType"]["Index1"])
  col, dim = tmp.idx, tmp.idx + 1
  dim1, scratch = g1 + 5, g1 + 6
  module.add(tdm.initOperands(g0, g1))
  module.add(tdm.setDataSize(bpe // units, g1))
  module.add(VReadfirstlaneB32(dst=sgpr(col), src=vgpr("Serial"), comment="first thread id"))
  module.add(SLShiftRightB32(dst=sgpr(col), shiftHex=int(log2(ws)), src=sgpr(col), comment="waveId"))
  module.add(SMulI32(dst=sgpr(col), src0=sgpr(col), src1=colsPerWave, comment="first tile column of this wave"))
  module.add(SMulI32(dst=sgpr(g0 + 1), src0=sgpr(col), src1=pitch * bpe, comment="its LDS address"))
  if gwb.kernel["_TDMStoreLdsOffset"]:
    module.add(SAddU32(dst=sgpr(g0 + 1), src0=sgpr(g0 + 1), src1=gwb.kernel["_TDMStoreLdsOffset"], comment="+ LDS offset of the staged tile"))
  if segment is not None and segment.index:
    module.add(SAddU32(dst=sgpr(col), src0=sgpr(col), src1=segment.index * segment.columns, comment="+ first column of the segment"))
  module.add(SMulHIU32(dst=sgpr(g0 + 3), src0=sgpr(col), src1=sgpr(stride1), comment="hi(column*Stride%s)" % tc))
  module.add(SMulI32(dst=sgpr(g0 + 2), src0=sgpr(col), src1=sgpr(stride1), comment="lo(column*Stride%s)" % tc))
  module.add(SMulI32(dst=sgpr(dim), src0=sgpr("WorkGroup0"), src1=mt0, comment="wg0*MT0"))
  module.add(SAddU32(dst=sgpr(g0 + 2), src0=sgpr(g0 + 2), src1=sgpr(dim), comment="+ wg0*MT0"))
  module.add(SAddCU32(dst=sgpr(g0 + 3), src0=sgpr(g0 + 3), src1=0, comment="carry"))
  if bpe > 1:
    module.add(SLShiftLeftB64(dst=sgpr(g0 + 2, 2), src=sgpr(g0 + 2, 2), shiftHex=int(log2(bpe)), comment="64-bit byte offset from %s" % srd))
  module.add(SAddU32(dst=sgpr(g0 + 2), src0=sgpr(g0 + 2), src1=sgpr(srd), comment="global address lo"))
  module.add(SAddCU32(dst=sgpr(g0 + 3), src0=sgpr(g0 + 3), src1=sgpr("%s+1" % srd), comment="global address hi"))
  # The type field, bits 30-31, is ORed in after the add, which cannot carry into it: the address is 57-bit.
  module.add(SOrB32(dst=sgpr(g0 + 3), src0=sgpr(g0 + 3), src1=hex(2 << 30), comment="set type field to 2(image)"))
  module.add(SSubU32(dst=sgpr(dim), src0=sizeI, src1=sgpr(dim), comment="tensor_dim0 = SizeI - wg0*MT0"))
  if pitch > mt0:
    # A transfer from LDS to memory ignores pad_enable, so the pad rows are part of the tile; past tensor_dim0 a store
    # is dropped and a load reads zero.
    module.add(SMinU32(dst=sgpr(dim), src0=sgpr(dim), src1=mt0, comment="at most MT0, so the pad rows lie outside the tensor"))
  if units > 1:
    module.add(SAddU32(dst=sgpr(dim), src0=sgpr(dim), src1=sgpr(dim), comment="tensor_dim0 in 8-byte units"))
  module.add(tdm.setTensorDim0(g1, dim, scratch))
  module.add(SMulI32(dst=sgpr(dim), src0=sgpr("WorkGroup1"), src1=gwb.kernel["MacroTile1"], comment="wg1*MT1"))
  module.add(SAddU32(dst=sgpr(col), src0=sgpr(col), src1=sgpr(dim), comment="first %s column of this wave" % tc))
  if segment is not None or _unevenColumns(gwb.kernel):
    if segment is not None:
      module.add(SAddU32(dst=sgpr(dim), src0=sgpr(dim), src1=_segmentEnd(gwb.kernel, segment), comment="end of the segment"))
    else:
      module.add(SAddU32(dst=sgpr(dim), src0=sgpr(dim), src1=gwb.kernel["MacroTile1"], comment="end of the tile"))
    module.add(SMinU32(dst=sgpr(dim), src0=sizeJ, src1=sgpr(dim), comment="column bound = min(SizeJ, end of the tile)"))
    module.add(SSubU32(dst=sgpr(dim1), src0=sgpr(dim), src1=sgpr(col), comment="tensor_dim1 = column bound - first column"))
    module.add(tdm.setTensorDim1(g1, dim1, scratch))
  else:
    module.add(SSubU32(dst=sgpr(dim), src0=sizeJ, src1=sgpr(col), comment="tensor_dim1 = SizeJ - first column"))
    module.add(tdm.setTensorDim1(g1, dim, scratch))
  module.add(tdm.setTensorTile0(g1, pitch * units))
  module.add(tdm.setTensorTile1(g1, colsPerWave))
  module.add(tdm.setTensorStride0(g1, stride1, units))


def _segmentEnd(kernel, segment):
  """The tile column after the last column of `segment`: the last segment, which may be shorter, ends at the end of the
  tile."""
  return min((segment.index + 1) * segment.columns, kernel["MacroTile1"])


def _tdmStoreSegmentPatch(gwb, module: Module, tdm, g0, g1, tmp, scratch, segment):
  """Move the descriptor of the previous segment of a workspace tile staged in segments on to `segment`. The flushes of
  the segments run in order and share the descriptor SGPRs: the first builds the descriptor (_tdmStoreDescriptor) and
  each later one changes only what differs between segments, the first column of the wave in the first tmp SGPR, the
  global address in group0, the column bound in the second tmp SGPR and tensor_dim1. The LDS address and the tile stay,
  since every segment is staged from the start of the region. scratch is a pair of free SGPRs."""
  kw = gwb.parentWriter
  bpe = tdmStagedBpe(gwb)
  col, bound = tmp.idx, tmp.idx + 1
  stride1 = "StrideD%s" % kw.states.indexChars[gwb.kernel["PackedC1IndicesX"][0]]
  sizeJ = kw.sizeRef(gwb.kernel["ProblemType"]["Index1"])
  module.add(SAddU32(dst=sgpr(col), src0=sgpr(col), src1=segment.columns, comment="first column of this wave in the segment"))
  module.add(SMulHIU32(dst=sgpr(scratch + 1), src0=sgpr(stride1), src1=segment.columns, comment="hi(segment columns*StrideD)"))
  module.add(SMulI32(dst=sgpr(scratch), src0=sgpr(stride1), src1=segment.columns, comment="lo(segment columns*StrideD)"))
  if bpe > 1:
    module.add(SLShiftLeftB64(dst=sgpr(scratch, 2), src=sgpr(scratch, 2), shiftHex=int(log2(bpe)), comment="in bytes"))
  module.add(SAddU32(dst=sgpr(g0 + 2), src0=sgpr(g0 + 2), src1=sgpr(scratch), comment="global address of the segment lo"))
  module.add(SAddCU32(dst=sgpr(g0 + 3), src0=sgpr(g0 + 3), src1=sgpr(scratch + 1), comment="global address of the segment hi"))
  module.add(SMulI32(dst=sgpr(bound), src0=sgpr("WorkGroup1"), src1=gwb.kernel["MacroTile1"], comment="wg1*MT1"))
  module.add(SAddU32(dst=sgpr(bound), src0=sgpr(bound), src1=_segmentEnd(gwb.kernel, segment), comment="end of the segment"))
  module.add(SMinU32(dst=sgpr(bound), src0=sizeJ, src1=sgpr(bound), comment="column bound = min(SizeJ, end of the segment)"))
  module.add(SSubU32(dst=sgpr(scratch), src0=sgpr(bound), src1=sgpr(col), comment="tensor_dim1 = column bound - first column"))
  module.add(SAndB32(dst=sgpr(g1 + 2), src0=sgpr(g1 + 2), src1=hex(0x0000FFFF), comment="clear tensor_dim1 lo"))
  module.add(SAndB32(dst=sgpr(g1 + 3), src0=sgpr(g1 + 3), src1=hex(0xFFFF0000), comment="clear tensor_dim1 hi"))
  module.add(tdm.setTensorDim1(g1, scratch, scratch + 1))


def _skipTest(gwb, sizeJ, tmp, bounded=False):
  """The compare whose SCC skips this wave's transfer: none of its columns is before the column bound, SizeJ or,
  when MacroTile1 is not a multiple of the number of waves, min(SizeJ, end of the tile), or for a segment (bounded),
  min(SizeJ, end of the segment)."""
  if bounded or _unevenColumns(gwb.kernel):
    return SCmpLeU32(src0=sgpr(tmp.idx + 1), src1=sgpr(tmp.idx), comment="all columns of this wave at or past the column bound?")
  return SCmpLeU32(src0=sizeJ, src1=sgpr(tmp.idx), comment="all columns of this wave at or past SizeJ?")


def emitTDMStoreLoadC(gwb) -> Module:
  """Load the C tile into the staged tile with one tensor_load_to_lds per wave.

  Each wave loads the columns it stores. tensor_dim0/1 clip the load at the end of C, so no load
  reads past it; a wave whose columns all lie at or past the column bound skips its load. Each thread then
  reads its C elements where it stages their D, so only the barrier after the loads is needed. The
  load carries C's cache hints, as the buffer loads of C would. With a _TDMStoreLdsPad it shares the store's
  descriptor, pad rows included, and writes zeros to them, _TDMStoreLdsPad / MacroTile0 of its LDS writes: pad_enable,
  which inserts whole DWORDs, could skip them for some pads only, and the store cannot skip them at all.
  """
  from .TensorDataMover import TensorDataMoverStore
  assert not _storesWorkspaceBlock(gwb), "a workspace TDM block loads no C: the PostGSU kernel adds beta*C"
  module = Module("TDMStoreLoadC")
  kw = gwb.parentWriter
  sizeJ = kw.sizeRef(gwb.kernel["ProblemType"]["Index1"])
  skipLoad = Label(kw.labels.getNameInc("TDMStoreLoadCSkip"), "no column of this wave is inside C")
  tdm = TensorDataMoverStore([_stagedTileToken(gwb)])
  with _flushSgprs(kw, "load-C") as (group1, group0, tmp):
    _tdmStoreDescriptor(gwb, module, tdm, group0.idx, group1.idx, tmp, "C")
    module.add(_skipTest(gwb, sizeJ, tmp))
    module.add(SCBranchSCC1(labelName=skipLoad.getLabelName(), comment="skip the load"))
    module.add(tdm.issueLoad(group0.idx, group1.idx, tensor=tdmStoreModifiers(kw.states.asmCaps, gwb.kernel, "C")))
    module.add(SWaitTensorcnt(tensorcnt=0, comment="wait for the TDM load of C"))
    module.add(skipLoad)
  module.add(kw._syncThreads(gwb.kernel, "every wave has loaded its part of the C tile"))
  return module


def _storeWaitNeeded(kernel):
  """Whether a wave waits for its tensor_store_from_lds before going on.

  Every epilogue of a non-persistent kernel ends the program, and s_endpgm waits for outstanding tensor stores, so the
  staged tile stays allocated until its store is done. A persistent kernel reuses that LDS for its next tile.
  """
  return isPersistent(kernel)


def _storeNoopAtomic(gwb, saveExec) -> Module:
  """The LDS no-op atomic (ldsNoopAtomic) between this wave's last staging ds_store and its tensor_store_from_lds,
  which reads the staged tile. It ORs LDS dword 0 with one store tmp as address and data and names the staged tile's
  memory token; the dscnt wait and the barrier before the store complete it. The store tmps are dead after the last
  staging store."""
  return ldsNoopAtomic(gwb.tmpVgpr, gwb.tmpVgpr, saveExec, gwb.kernel["WavefrontSize"], 0, [_stagedTileToken(gwb)],
                       "no-op atomic before the TDM store", stinkyTofuSchedules(gwb.kernel))


def tdmStorePersistentFence(kernel):
  """How emitTDMStoreFlush fences the staged tile of a persistent kernel against the next tile's LDS writes: None
  when the kernel is not persistent, its tile handoff already ends with a barrier (_handoffBarriersLds), or it has
  one wave and no cluster barrier, for which syncThreads emits no barrier; "hybrid" when it lacks one on the static
  arm of a Hybrid kernel only (_hybridStaticArmOnly), and "all" otherwise."""
  if not isPersistent(kernel) or _handoffBarriersLds(kernel):
    return None
  if kernel["NumThreads"] <= kernel["WavefrontSize"] and not kernel.get("ClusterBarrier"):
    return None
  return "hybrid" if _hybridStaticArmOnly(kernel) else "all"


def tdmStorePersistentFlush(kernel):
  """(wait, fence) of emitTDMStoreFlush in kernel: whether each wave waits for its store (_storeWaitNeeded) and how the
  staged tile is fenced (tdmStorePersistentFence). globalWriteElements records them for the StreamK parallel-reduction
  copy before it generates the copy as a static-grid MultipleBuffer, which shows neither."""
  return _storeWaitNeeded(kernel), tdmStorePersistentFence(kernel)


# The temporary SGPRs each TDM flush of a staged tile (_flushSgprs: the load of C, the store of D or a workspace slice,
# and the store of a partial tile) checks out and holds together, as (count, alignment) in the order it checks them
# out: the descriptor's group1 and group0, then two scratch SGPRs. A flush checks out no temporary VGPR, and its LDS
# no-op atomic on ISA 12.5 adds none either: it holds exec in the scratch pair before the descriptor needs it, and
# takes as address and data a VGPR the block no longer reads, a store tmp of the batch or a partial tile's staging
# address.
TDM_STORE_FLUSH_SGPRS = ((8, 4), (4, 4), (2, None))


@contextmanager
def _flushSgprs(writer, purpose):
  """Check out the temporary SGPRs of a TDM transfer, TDM_STORE_FLUSH_SGPRS in that order, tagged with purpose, and
  yield them as (group1, group0, scratch pair); they go back in reverse order."""
  (count1, align1), (count0, align0), (countTmp, alignTmp) = TDM_STORE_FLUSH_SGPRS
  with writer.allocTmpSgpr(count1, alignment=align1, tag="TDMStoreInst %s descriptor group1" % purpose) as group1, \
      writer.allocTmpSgpr(count0, alignment=align0, tag="TDMStoreInst %s descriptor group0" % purpose) as group0:
    with writer.allocTmpSgpr(countTmp, alignment=alignTmp, tag="TDMStoreInst %s temporaries" % purpose) as tmp:
      yield group1, group0, tmp


@contextmanager
def _descriptorSgprs(writer, held):
  """The descriptor SGPRs of a store flush, as (group1, group0, scratch pair): those the kernel writer holds for the
  flushes of a workspace tile staged in segments (held), else the temporaries of _flushSgprs."""
  if held is not None:
    yield held
  else:
    with _flushSgprs(writer, "store") as sgprs:
      yield sgprs


def emitTDMStoreFlush(gwb, index=None) -> Module:
  """Store the staged D tile with one tensor_store_from_lds per wave.

  On ISA 12.5 (isLdsNoopAtomicIsa) every wave runs the LDS no-op atomic (_storeNoopAtomic) before the store, which
  the staging wait and the barrier complete.

  Each wave stores ceil(MacroTile1/numWaves) consecutive columns of the tile. In a persistent kernel the next tile
  must not write LDS before every wave's store has read the staged tile: each wave waits for its store
  (_storeWaitNeeded), and the barrier that ends the tile handoff orders the waves when the handoff has one
  (WorkAssignment.splitPersistentTileHandoff); otherwise the flush ends with its own, which a Hybrid kernel executes on
  its static arm only. tensor_dim0/1 bound the store to the part of the tile inside D; a wave whose columns all lie at
  or past the column bound skips its store instead of relying on a zero tensor_dim.

  A workspace tile staged in segments (TDMStoreSegment) is stored one segment at a time: index names a segment before
  the last, after whose store every wave waits for its transfer and the waves meet at a barrier before the next segment
  is staged over the same LDS; without index the flush stores the last segment as the flush of a whole tile. The
  flushes of the segments share the descriptor SGPRs the kernel writer holds for them (tdmSegmentDescriptor): the
  first builds the descriptor and each later one moves it on by a segment (_tdmStoreSegmentPatch).
  """
  from .TensorDataMover import TensorDataMoverStore
  module = Module("TDMStoreFlush")
  kw = gwb.parentWriter
  sizeJ = kw.sizeRef(gwb.kernel["ProblemType"]["Index1"])
  skipStore = Label(kw.labels.getNameInc("TDMStoreSkip"), "no column of this wave is inside D")
  tdm = TensorDataMoverStore([_stagedTileToken(gwb)])
  # globalWriteElements generates the StreamK parallel-reduction copy as a static-grid MultipleBuffer, so the copy
  # takes the wait and the fence of its persistent kernel from tdmStoreCopyFlush.
  segment = getattr(gwb, "tdmStoreSegment", None) if _storesWorkspaceBlock(gwb) else None
  if segment is not None:
    segment = segment._replace(index=segment.count - 1 if index is None else index)
  inner = segment is not None and segment.index < segment.count - 1
  wait, fence = (True, None) if inner else \
    (getattr(kw.states, "tdmStoreCopyFlush", None) or tdmStorePersistentFlush(gwb.kernel))
  held = getattr(kw.states, "tdmSegmentDescriptor", None) if segment is not None else None
  patch = held is not None and segment.index > 0
  with _descriptorSgprs(kw, held) as (group1, group0, tmp), \
      (kw.allocTmpSgpr(2, alignment=2, tag="TDMStoreInst segment temporaries") if patch else nullcontext()) as scratch:
    noopAtomic = isLdsNoopAtomicIsa(gwb.kernel)
    if noopAtomic:
      module.add(_storeNoopAtomic(gwb, scratch.idx if patch else tmp.idx))
    if patch:
      _tdmStoreSegmentPatch(gwb, module, tdm, group0.idx, group1.idx, tmp, scratch.idx, segment)
    else:
      _tdmStoreDescriptor(gwb, module, tdm, group0.idx, group1.idx, tmp, "D", segment)
    module.add(SWaitCnt(dscnt=0, comment="staging stores and the no-op atomic done" if noopAtomic
                        else "staging stores done"))
    module.add(kw._syncThreads(gwb.kernel, "every wave has staged its part of the tile"))
    module.add(_skipTest(gwb, sizeJ, tmp, segment is not None))
    module.add(SCBranchSCC1(labelName=skipStore.getLabelName(), comment="skip the store"))
    module.add(tdm.issueStore(group0.idx, group1.idx, tensor=tdmStoreModifiers(kw.states.asmCaps, gwb.kernel)))
    if wait:
      module.add(SWaitTensorcnt(tensorcnt=0, comment="wait for the TDM store"))
    module.add(skipStore)
  if inner:
    module.add(kw._syncThreads(gwb.kernel, "every wave's TDM store is done with the segment before the next is staged"))
  elif fence:
    sync = kw._syncThreads(gwb.kernel, "every TDM store is done with the staged tile before the next tile writes LDS")
    if fence == "hybrid":
      dynamicArm = Label(kw.labels.getNameInc("TDMStoreFlushDynamicArm"), "the queue handoff barrier fences this arm")
      module.add(SCmpEQU32(src0=sgpr("WorkAssignmentMode"), src1=0, comment="Hybrid: static assignment selected?"))
      module.add(SCBranchSCC0(labelName=dynamicArm.getLabelName(), comment="dynamic arm: DynamicWorkQueue.closeLoop fences"))
      module.add(sync)
      module.add(dynamicArm)
    else:
      module.add(sync)
  return module


def tdmStoreCoherentModifiers(asmCaps, kernel, tc):
  """Return the TENSORModifiers of a TDM store whose data a workgroup on another CU reads after a release: the hints
  of tc as addStore decodes them, with the scope raised to device scope at least, as forceCoherentNonTemporal raises
  it for the buffer_store of the same data."""
  from ..KernelWriterAssembly import _nonVolatile, _temporalHint
  th, nv = _temporalHint(kernel, tc), _nonVolatile(kernel, tc)
  _, _, nt, scope, _, _ = decodeNonTemporal(asmCaps, kernel["NonTemporal%s" % tc], th, nv)
  _, _, _, scope, th, nv = forceCoherentNonTemporal(asmCaps, nt, th, nv, scope)
  return TENSORModifiers(scope=scope, th=TemporalHint.TH_NONE if th == TemporalHint.TH_RT else th, nv=nv,
                         isStore=True)


def _partialsWaves(kernel):
  """The waves whose threads a row of a StreamK partial tile holds, counted as partialsWriteBatch counts them."""
  if kernel["EnableMatrixInstruction"]:
    return kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1] * kernel["WorkGroup"][2]
  return kernel["NumThreads"] // kernel["WavefrontSize"]


def _partialsLdsToken(writer):
  """The memory token of the staged partial tile's LDS accesses: that of the main-loop buffer the tile lies over, as
  _stagedTileToken chooses it."""
  return writer.states.memTokenLdsBuffer0


def tdmStorePartialsVgprs(writer, kernel, gwvw, numElements):
  """The VGPRs emitTDMStorePartialElement needs: the thread's LDS address, and a second one when the DS offset of the
  last element does not fit the 16-bit field."""
  bps = gwvw * writer.states.bpeCinternal
  last = (numElements - 1) * kernel["WavefrontSize"] * bps + bps - min(bps, 16)
  return 1 if last <= DS_OFFSET_MAX else 2


def emitTDMStorePartialsSetup(writer, kernel, lds, gwvw, numElements) -> Module:
  """Fence the main-loop LDS, which the staged tile lies over, and compute this thread's LDS address in the staged
  partial tile.

  partialsWriteBatch stores a StreamK partial tile as numElements rows of the gwvw compute-type vectors of every
  thread in Serial order: element e of a thread at Serial*gwvw*bpe + e*WavefrontSize*waves*gwvw*bpe in the slot. The
  staged copy packs the rows of each wave on their own, wave w from _TDMStoreLdsOffset + w*numElements*WavefrontSize*
  gwvw*bpe, so each wave stores its part, the columns of its lanes, without waiting for the other waves.
  """
  module = Module("TDMStorePartialsSetup")
  ws = kernel["WavefrontSize"]
  bps = gwvw * writer.states.bpeCinternal
  assert _partialsWaves(kernel) * ws == kernel["NumThreads"], "a row of the partial tile holds every thread"
  assert kernel["NumThreads"] * numElements * bps <= tdmStoreLdsReservation(kernel), \
    "the partial tile fits the staged tile"
  if kernel["enableTDMA"] or kernel["enableTDMB"]:
    module.add(SWaitTensorcnt(tensorcnt=0, comment="drain tensor_load_to_lds before reusing its LDS"))
  module.add(writer._syncThreads(kernel, "all waves are done with the main-loop LDS"))
  with writer.allocTmpSgpr(1, tag="TDMStoreInst partials LDS base") as tmp:
    module.add(VReadfirstlaneB32(dst=sgpr(tmp.idx), src=vgpr("Serial"), comment="first thread id"))
    module.add(SLShiftRightB32(dst=sgpr(tmp.idx), shiftHex=int(log2(ws)), src=sgpr(tmp.idx), comment="waveId"))
    module.add(SMulI32(dst=sgpr(tmp.idx), src0=sgpr(tmp.idx), src1=numElements * ws * bps, comment="* bytes of a wave's part"))
    if kernel["_TDMStoreLdsOffset"]:
      module.add(SAddU32(dst=sgpr(tmp.idx), src0=sgpr(tmp.idx), src1=kernel["_TDMStoreLdsOffset"],
                         comment="+ LDS offset of the staged tile"))
    module.add(VAndB32(dst=vgpr(lds), src0=ws - 1, src1=vgpr("Serial"), comment="lane"))
    module.add(VMulLOU32(dst=vgpr(lds), src0=vgpr(lds), src1=bps, comment="* bytes of a vector"))
    module.add(VAddU32(dst=vgpr(lds), src0=sgpr(tmp.idx), src1=vgpr(lds), comment="+ the wave's part"))
  writer.states.tdmStorePartialsFold = None
  return module


def emitTDMStorePartialElement(writer, kernel, lds, sumIdx, gwvw, elementIdx) -> Module:
  """Stage this thread's vector of element elementIdx, the gwvw raw compute-type VGPRs from sumIdx that
  partialsWriteBatch would store, at row elementIdx of its wave's part of the staged partial tile. An offset past the
  16-bit DS offset field folds its high part into the second LDS address VGPR, which is written only when that high
  part differs from the previous element's (emitTDMStorePartialsSetup resets it). The fold emits no s_wait_alu: the
  partial tiles exist only in StreamK kernels, which are persistent and run with ExpertSchedulingMode 0, so without
  StinkyTofu the hardware VA_VDST and VM_VSRC checks order the fold against the DS stores; StinkyTofu turns those
  checks off (SCHED_MODE 2) for the kernels it schedules and derives their waits itself."""
  module = Module("TDMStorePartialElement")
  bps = gwvw * writer.states.bpeCinternal
  width = min(bps, 32)
  numRegs = max(1, width // writer.states.bpr)
  # A 32-byte piece is two 16-byte DS stores, so the span is measured in the 16 bytes one DS instruction writes.
  high, low = tdmStoreLdsSplit(elementIdx * kernel["WavefrontSize"] * bps, span=max(0, bps - min(width, 16)))
  addr = lds
  if high:
    if high != getattr(writer.states, "tdmStorePartialsFold", None):
      module.add(VAddU32(dst=vgpr(lds + 1), src0=vgpr(lds), src1=hex(high), comment="LDS offset above 64 KiB"))
      writer.states.tdmStorePartialsFold = high
    addr = lds + 1
  for piece in range(bps // width):
    module.add(dsStore(width, dstAddr=vgpr(addr), src=vgpr(sumIdx + piece * numRegs, numRegs),
                       ds=DSModifiers(offset=low + piece * width), comment="stage partial element %u" % elementIdx,
                       memToken=MemTokenData([_partialsLdsToken(writer)])))
  return module


def _partialsNoopAtomic(writer, kernel, lds, saveExec) -> Module:
  """The LDS no-op atomic (ldsNoopAtomic) between this wave's last staging ds_store of a partial tile and its
  tensor_store_from_lds, naming the staged partial tile's memory token; the wave's dscnt wait before the store
  completes it. lds, the staging address, is dead after the last staging store."""
  return ldsNoopAtomic(lds, lds, saveExec, kernel["WavefrontSize"], 0, [_partialsLdsToken(writer)],
                       "no-op atomic before the TDM store of the partial tile", stinkyTofuSchedules(kernel))


def tdmStorePartialsPartElements(writer, kernel, gwvw, numElements):
  """The rows of the partial tile a wave stages before it stores them: all numElements where every wave's rows fit the
  reservation of the staged tiles, else the most that fit."""
  fit = tdmStoreLdsReservation(kernel) // (kernel["NumThreads"] * gwvw * writer.states.bpeCinternal)
  assert fit, "a row of the partial tile fits the reservation of the staged tiles"
  return min(numElements, fit)


def emitTDMStorePartialsFlush(writer, kernel, lds, gwvw, numElements, first=0, part=None) -> Module:
  """Store this wave's part of the staged partial tile with one tensor_store_from_lds, and wait for it.

  The part is the WavefrontSize*gwvw elements of each of numElements rows that this wave's lanes staged, so the wave
  waits for its own DS stores only; on ISA 12.5 (isLdsNoopAtomicIsa) it runs the LDS no-op atomic (_partialsNoopAtomic)
  first, with lds, the staging address emitTDMStorePartialElement no longer reads, as address and data, and that wait
  completes it. In the slot at SrdWS the part is the same columns of every row, a row of every wave
  apart: exactly the bytes partialsWriteBatch would store. On gfx125x shiftSrd keeps the low bits of num_records in
  SrdWS+1 above bit 24, so the address takes its bits 0-24 only. The store takes the device scope of the partial's
  buffer_store (tdmStoreCoherentModifiers), and s_wait_tensorcnt 0 holds the release fence that follows until the
  store completes: TENSORcnt counts a tensor transfer until it completes. The flag protocol relies on a completed tensor
  store being visible at device scope, as a completed buffer_store at device scope is. TDM data_size is at most 8 bytes,
  so a complex double element is two 8-byte units, in which tensor_dim0, tile_dim0 and the row stride count, as in
  _tdmStoreDescriptor; the byte offsets do not change. Where a wave stages its rows in parts of part elements
  (tdmStorePartialsPartElements), the flush stores the numElements rows of the part that starts at row first.
  """
  part = part or numElements
  from .TensorDataMover import TensorDataMoverStore
  module = Module("TDMStorePartialsFlush")
  bpe = writer.states.bpeCinternal
  units = _dataUnits(bpe)
  ws = kernel["WavefrontSize"]
  rowElements = ws * gwvw
  tdm = TensorDataMoverStore([_partialsLdsToken(writer)])
  with _flushSgprs(writer, "partials") as (group1, group0, tmp):
    g0, g1, value, scratch = group0.idx, group1.idx, tmp.idx, tmp.idx + 1
    noopAtomic = isLdsNoopAtomicIsa(kernel)
    if noopAtomic:
      module.add(_partialsNoopAtomic(writer, kernel, lds, tmp.idx))
    module.add(tdm.initOperands(g0, g1))
    module.add(tdm.setDataSize(bpe // units, g1))
    module.add(VReadfirstlaneB32(dst=sgpr(value), src=vgpr("Serial"), comment="first thread id"))
    module.add(SLShiftRightB32(dst=sgpr(value), shiftHex=int(log2(ws)), src=sgpr(value), comment="waveId"))
    module.add(SMulI32(dst=sgpr(g0 + 1), src0=sgpr(value), src1=part * rowElements * bpe,
                       comment="LDS address of the wave's part"))
    if kernel["_TDMStoreLdsOffset"]:
      module.add(SAddU32(dst=sgpr(g0 + 1), src0=sgpr(g0 + 1), src1=kernel["_TDMStoreLdsOffset"],
                         comment="+ LDS offset of the staged tile"))
    module.add(SAndB32(dst=sgpr(g0 + 3), src0=sgpr("SrdWS+1"), src1=hex(0x1FFFFFF), comment="SrdWS address bits 32-56"))
    module.add(SMulI32(dst=sgpr(g0 + 2), src0=sgpr(value), src1=rowElements * bpe, comment="byte offset of the wave's columns"))
    if first:
      module.add(SAddU32(dst=sgpr(g0 + 2), src0=sgpr(g0 + 2), src1=first * _partialsWaves(kernel) * rowElements * bpe,
                         comment="+ the rows of the parts stored before"))
    module.add(SAddU32(dst=sgpr(g0 + 2), src0=sgpr(g0 + 2), src1=sgpr("SrdWS+0"), comment="global address lo"))
    module.add(SAddCU32(dst=sgpr(g0 + 3), src0=sgpr(g0 + 3), src1=0, comment="global address hi"))
    module.add(SOrB32(dst=sgpr(g0 + 3), src0=sgpr(g0 + 3), src1=hex(2 << 30), comment="set type field to 2(image)"))
    module.add(SMovB32(dst=sgpr(value), src=rowElements * units, comment="tensor_dim0 = the elements of the wave's columns"))
    module.add(tdm.setTensorDim0(g1, value, scratch))
    module.add(SMovB32(dst=sgpr(value), src=numElements, comment="tensor_dim1 = the rows"))
    module.add(tdm.setTensorDim1(g1, value, scratch))
    module.add(tdm.setTensorTile0(g1, rowElements * units))
    module.add(tdm.setTensorTile1(g1, numElements))
    module.add(SMovB32(dst=sgpr(value), src=_partialsWaves(kernel) * rowElements, comment="row stride: a row of every wave"))
    module.add(tdm.setTensorStride0(g1, value, units))
    module.add(SWaitCnt(dscnt=0, comment="this wave's staging stores and the no-op atomic done" if noopAtomic
                        else "this wave's staging stores done"))
    module.add(tdm.issueStore(g0, g1, tensor=tdmStoreCoherentModifiers(writer.states.asmCaps, kernel, "WS")))
    # The release fence after this flush publishes the partial tile, so the store must complete before it.
    module.add(SWaitTensorcnt(tensorcnt=0, comment="wait for the TDM store of the partial tile"))
  writer.states.tdmStorePartialsFold = None
  return module
