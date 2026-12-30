# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# Scale GR/LR emit for MX scale factor operands (MXSA/MXSB).
#
# Scale factors use a simpler access pattern than data tiles:
#   GR: DTL with linear offset (serial * loadWidth), one buffer_load per wave
#   LR: ds_read_b32 per scale group (2 M-adjacent subtiles per group)
#
# The 2D A scale (one e8m0 per 32 rows x 32 K) is loaded with dword DTL loads, and one aligned
# ds_read_u16 yields a lane's scale dword because the host interleaves the 8 K blocks of a group
# by MFMA K step: see emitScaleDtlLoad and emitScaleDsRead.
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
    BufferLoadB128, BufferLoadB32,
    DSLoadB32, DSLoadU16,
    SAddCU32, SAddU32, SSubU32, SLShiftLeftB32, SMovB32, SMulI32, SNop,
    VAddU32, VAndB32, VMovB32, VMulLOU32, VReadfirstlaneB32,
    VLShiftLeftAddU32, VLShiftLeftB32, VLShiftRightB32,
)
from ...Common import isMxf4SubtilePath
from ...Common.MxScaleLayout import MX_SCALE_2D_ROWS_PER_GROUP, isMxScaleLimitTracked
from ...Common.ScaleAlphaVec import scaleAlphaVectorMode
from .SubtileGeometry import GRTag_TLU1
from .SubtileLsu import isSingleWave
from .SubtileLdsBuffers import (advanceReadBuffer, advanceWriteBuffer, initReadBuffer, initReadSwapMask, initWriteBuffer,
                                rotatesLdsBuffers)


# ---------------------------------------------------------------------------
# Odd MIWaveTile: how the start parity of a scale swizzle group is resolved
# ---------------------------------------------------------------------------
#
# With an odd per-wave MMA-tile count n a wave (or the workgroup) can start in
# the second half of a 32-row scale swizzle group.  p is that runtime parity.
# An odd dimension reads the (n+1)/2 aligned group dwords of its tiles and
# resolves p in one of two ways (oddScaleScheme):
#
#   perm     one in-place v_perm_b32 per register after the read, after which
#            tile t uses register t//2 and byte t%2 + 2*phase for both
#            parities (the rule of an even dimension):
#              R[i] = perm(src0=R[i+1], src1=R[i], sel),  ascending i,
#              sel  = SCALE_PERM_SEL_IDENTITY + p * SCALE_PERM_SEL_DELTA
#            (selector byte 0..3 picks a byte of src1, 4..7 of src0; the last
#            register uses itself as src0, its upper tile does not exist).
#            A one-tile dimension (MIWaveTile 1) is the case of one register:
#            R = perm(src0=R, src1=R, sel), which for p=1 swaps the two tiles'
#            bytes ([b1, b0, b3, b2]) so the tile sits at bytes 0 and 2.
#
#   modtile  changes which tiles a wave owns in a dimension with W waves: wave
#            w takes the (n-1) tiles from w*(n-1) on, whole swizzle groups that
#            start on a group boundary, plus the single "mod" tile W*(n-1)+w;
#            the mod tiles of all waves sit together at the end of the
#            macrotile.  The pair part needs no parity handling at all; the
#            mod tile's group dword is read through a second address register
#            and gets the one-register "perm" fix-up (waves with odd w own the
#            second half of the shared group).  The ownership is realised in
#            the global read (which rows a strip fetches), in the store
#            addresses and in the edge guards; the LDS layout, the data local
#            reads and the schedule are unchanged.
#
# The scheme of a dimension is a fixed function of the kernel (oddScaleScheme),
# decided once per kernel before anything is emitted (KernelWriter._initKernel)
# and kept in the writer's per-kernel state, states.oddScaleScheme.  What the
# schemes do not serve is refused by Solution validation with the same
# predicate (oddScaleSchemeRefusal).  A kernel is never generated with another
# scheme: one that runs out of registers for its scheme while it is emitted
# is dropped like any other register overflow (OddScaleResourceError, error
# code -2), and anything else the emission cannot serve is a hard error
# (OddScaleSchemeError).
# A scale group packs this many adjacent subtiles into each scale dword, so it
# is also the byte distance between consecutive K-phases within that dword.
SCALE_SUBTILES_PER_GROUP = 2
SCALE_PERM_SEL_IDENTITY = 0x03020100
SCALE_PERM_SEL_DELTA = 0x03010301
# 2D A scale: a lane's u16 read is [S(ph0), S(ph1), 0, 0] and every row of a group shares it, so the
# fix-up only picks the group of the upper tile: [b0, b1, b0, b1], or [b0, b1, next.b0, next.b1].
# A fix-up of a register from itself (scaleFixIsIdentity) is skipped: bytes 0 and 1 stay, and its
# bytes 2 and 3 are never read, because only a register with an upper tile has an odd tile read them.
SCALE_PERM_SEL_IDENTITY_2D = 0x01000100
SCALE_PERM_SEL_DELTA_2D = 0x04040000


class OddScaleSchemeError(Exception):
  """A kernel cannot be generated with the odd-tile scale scheme decided for it, and that is a defect.

  Raised for what Solution validation should have refused and for broken
  invariants of the writer.  Deliberately not a RuntimeError: the kernel
  writer turns those into an error code, and a library build has to stop here.
  """


class OddScaleResourceError(RuntimeError):
  """A kernel ran out of registers for the odd-tile scale scheme decided for it.

  Only the emission knows these limits (sgprs left for a store arm's mod-tile
  distance, a partition of the loop's tiles that fits the vgprs), so Solution
  validation cannot refuse them.  A RuntimeError: the kernel writer reports it
  as error code -2 with a warning (KernelWriterAssembly.getSourceFileString),
  which drops the kernel the way every other register overflow does.  The
  kernel is not generated with another scheme.
  """


def modTileRequire(writer, condition, what: str):
  """A condition the code emitted for the "modtile" ownership relies on; when it does not hold, an error naming the kernel and `what` (the failure).

  What a kernel's parameters decide is refused before anything is emitted
  (oddScaleSchemeRefusal); this is for what only the emission knows.  Not an
  assert: it has to hold under python -O as well.
  """
  if not condition:
    raise OddScaleSchemeError("%s: \"modtile\": %s" % (writer.states.kernelName, what))


def _modTileDestination(destDataType) -> bool:
  """Destination types whose store paths address a wave's mod tile."""
  return destDataType.isBFloat16() or destDataType.isHalf() or destDataType.isSingle()


def _epilogueVectorDims(problemType) -> set:
  """Dimensions (0 = M, 1 = N) along which the problem type's kernels read an epilogue vector (bias, ScaleAlphaVec, ScaleA/BVec)."""
  dims = set()
  for directions in (int(problemType.get("UseBias", 0)), scaleAlphaVectorMode(int(problemType.get("UseScaleAlphaVec", 0)))):
    dims.update(d for d in (0, 1) if directions & (1 << d))
  if problemType.get("UseScaleAB") == "Vector":
    dims.update((0, 1))
  return dims


def _modTileRefusal(kernel, dim: int):
  """Why dimension dim of this kernel cannot take the "modtile" ownership (a clause for the message), or None."""
  pt = kernel["ProblemType"]
  # The store has to address the mod tile: the 16-bit destinations (bf16,
  # half) store the last odd tile through the single-tile path, which builds
  # the mod tile's address itself; the element stores of the float32
  # destination and the loads of C move the address onto the mod tile
  # (GlobalWriteBatchWriter._addStoreSlot / _readCSlot).  The stores of the
  # 8-bit float destinations do neither.
  dest = pt["DestDataType"]
  if not _modTileDestination(dest):
    return "the stores of the %s destination do not address a wave's mod tile (bf16, half and float32 do)" % dest
  # The stores and loads of E (UseE: the activation's second output, the
  # gradient's input) and the loads of the gate residual go through their own
  # address registers and SRDs, which are moved onto the mod tile in neither
  # dimension.
  if pt.get("UseE") or pt.get("UseGateResidual"):
    return ("the E and gate-residual accesses of a wave's mod tile are not implemented (UseE=%s, UseGateResidual=%s)"
            % (pt.get("UseE", False), pt.get("UseGateResidual", False)))
  # The gradient's bias output (Gradient with UseBias) is written by the bias
  # reduction store, through its own address register and SrdBias: it is not
  # moved onto the mod tile either (the reduced bias of a mod tile's rows went
  # to the rows of the pair part: wrong bias on the GPU, for "modtile" on M
  # and on N).
  if pt.get("Gradient") and pt.get("UseBias"):
    return ("the gradient's bias store of a wave's mod tile is not implemented (Gradient=%s, UseBias=%s)"
            % (pt.get("Gradient"), pt.get("UseBias")))
  # The fused all-to-all stores (the direct store to the peer's buffer, the
  # staged pushes) address D on their own.  FusedA2A needs a macrotile of 128
  # or 256, which no odd count of three or more tiles gives, so this cannot
  # be reached today; it is refused so that it stays so.
  if pt.get("FusedA2A", "Disabled") != "Disabled":
    return "the fused all-to-all stores (FusedA2A=%s) do not address a wave's mod tile" % pt.get("FusedA2A")
  # An epilogue vector indexed along a "modtile" dimension has to be read at
  # the mod tile's rows / columns.  Along M that is the address shift of
  # GlobalWriteBatch._modTileVectorDelta; along N there is no such shift (the
  # non-edge store reads the vector at "pair part + column offset", which is
  # another wave's columns).
  vectorDims = _epilogueVectorDims(pt)
  if dim == 1 and 1 in vectorDims:
    return ("the problem type reads an epilogue vector along N (UseBias=%s, UseScaleAlphaVec=%s, UseScaleAB=%s) and "
            "the read of a mod tile's columns is not implemented"
            % (pt.get("UseBias", 0), pt.get("UseScaleAlphaVec", 0), pt.get("UseScaleAB", 0)))
  if pt.get("UseScaleAB") == "Vector":
    return "the ScaleAVec read of a mod tile (UseScaleAB=Vector) is not implemented"
  # The ownership is realised in the rows a global-read strip fetches, by the
  # row-major read with one offset register per strip
  # (SubtileGREmit._grComputeSubtileOffsets_legacy) and by nothing else.
  tc = "AB"[dim]
  if kernel.get("enableTDMA") or kernel.get("enableTDMB"):
    return "its global read (TDM) does not follow the ownership"
  from .Kernel import selectABGeometry    # (Kernel imports this module)
  if isinstance(selectABGeometry(kernel, tc).gr.tag, GRTag_TLU1):
    return "its global read does not follow the ownership (%s is read along the free dimension, %s)" % (tc, kernel["_ABTilePair%s" % tc])
  if dim == 1:
    # LocalSplitU groups that store disjoint slices of a wave's columns
    # (lsuStoreSliceCols: the group count divides MIWaveTile[1], so an odd
    # count of groups) start part way into a contiguous block of columns; a
    # wave's "modtile" columns are not one, and neither the N edge guard nor
    # the store adds a slice offset to them.  Groups that all store the whole
    # tile (LocalSplitU 2 or 4 on an odd tile count) need none.
    if lsuStoreSliceCols(kernel):
      return ("LocalSplitU=%d splits the store into slices of %d columns per group, which the ownership's "
              "column guard and store do not offset by" % (int(kernel["LocalSplitU"]), lsuStoreSliceCols(kernel)))
    # the store's column cursor (row pointers, SrdC / SrdD) steps onto the mod tile and back
    if len(kernel["PackedC1IndicesX"]) != 1:
      return "its store walks %d packed column indices, not one" % len(kernel["PackedC1IndicesX"])
    if kernel["CompactLoopStore"]:
      return "CompactLoopStore does not step its column cursor onto the mod tile"
  return None


def isOddScaleDim(kernel, dim: int) -> bool:
  """Is dimension dim (0 = M/A, 1 = N/B) an MX scale dimension of a subtile kernel with an odd per-wave tile count?"""
  return bool(kernel.get("UseSubtileImpl")) and bool(kernel["ProblemType"].get("MXBlock%s" % "AB"[dim], 0)) \
      and int(kernel["MIWaveTile"][dim]) % SCALE_SUBTILES_PER_GROUP == 1


def scaleLocalReadTiles(oddScaleDim: bool, pairTiles: int) -> int:
  """MFMA tiles per wave that one scale local read of a dimension places: the granularity the dimension is partitioned at.

  An even dimension places its scale reads per M-adjacent pair of pairTiles
  tiles (the scale local-read subtile shape).  An odd one (isOddScaleDim)
  reads group dwords and places them per tile: its pieces need not be whole
  pairs (registers go per pair, LogicalScheduler._reg_tile).  The one rule of
  Kernel.mainLoop, which splits a dimension with it, and of Solution
  validation, which counts the partitions of that split.
  """
  return 1 if oddScaleDim else pairTiles


def _oddScaleRule(kernel, dim: int) -> str:
  """The scheme the tile and wave counts of an odd scale dimension give.

    tiles per wave   waves in the dimension   scheme
    3 or more        2 or more                modtile
    3 or more        1                        perm      (the mod tiles are what several waves share)
    1                any                      perm      (the one-register form)
  """
  return "modtile" if int(kernel["MIWaveTile"][dim]) >= 3 and int(kernel["MIWaveGroup"][dim]) >= 2 else "perm"


def oddScaleSchemeRefusal(kernel, dim: int):
  """Why the odd scale dimension dim of this kernel (or Solution state) cannot be generated, or None.

  The one predicate of Solution validation (which rejects the solution) and of
  oddScaleScheme (which raises).  It reads the kernel's parameters only, the
  derived ones included (_ABTilePair*, enableTDM*, PackedC1IndicesX,
  CompactLoopStore).
  """
  waveTiles, waves = int(kernel["MIWaveTile"][dim]), int(kernel["MIWaveGroup"][dim])
  # Both schemes resolve the start parity of the host-pre-swizzled scale
  # layout (32-row groups, gfx950).  Other architectures and scale formats
  # (gfx1250: TDM-populated InMemorySwizzle) have no such code.
  if tuple(kernel["ISA"])[:2] != (9, 5) or kernel.get("MXScaleFormat") != "HostPreSwizzle":
    return ("the odd MIWaveTile scale schemes (dimension %d, %d tiles per wave) are implemented for the gfx950 "
            "host-pre-swizzled MX scales only (ISA %s, MXScaleFormat %s)"
            % (dim, waveTiles, "gfx%s" % "".join(str(x) for x in tuple(kernel["ISA"])), kernel.get("MXScaleFormat")))
  # Odd tiles are an mxfp8 feature; the MXFP4 path's deferred address setup
  # and staged stores know nothing of these schemes.
  if isMxf4SubtilePath(kernel):
    return ("the odd MIWaveTile scale schemes (dimension %d, %d tiles per wave) do not apply to the MXFP4 subtile path"
            % (dim, waveTiles))
  if _oddScaleRule(kernel, dim) == "modtile":
    refusal = _modTileRefusal(kernel, dim)
    if refusal:
      return "dimension %d has %d tiles on %d waves, but %s" % (dim, waveTiles, waves, refusal)
  return None


def oddScaleScheme(kernel, dim: int) -> str:
  """Scale scheme ("perm" or "modtile") of the odd scale dimension dim (0 = M/A, 1 = N/B): a fixed function of the kernel (_oddScaleRule)."""
  refusal = oddScaleSchemeRefusal(kernel, dim)
  if refusal:
    raise OddScaleSchemeError(refusal)
  return _oddScaleRule(kernel, dim)


def oddScaleSchemes(kernel, kernelName: str = "") -> tuple:
  """Per dimension (M/A, N/B): the scale scheme of an odd MX scale dimension of a subtile kernel, else None.

  The one decision of a kernel; KernelWriter._initKernel stores it in
  states.oddScaleScheme and everything else reads it from there.
  """
  try:
    return tuple(oddScaleScheme(kernel, dim) if isOddScaleDim(kernel, dim) else None for dim in (0, 1))
  except OddScaleSchemeError as ex:
    raise OddScaleSchemeError("%s: %s" % (kernelName or "kernel", ex)) from ex


def modTileDim(writer, dim: int):
  """(waves, tiles per wave) when dimension dim of the kernel being written uses the "modtile" ownership, else None."""
  states = writer.states
  # Shared store and global-read paths ask this for every kernel; a writer
  # state without the decision is that of a kernel with no scheme.
  if getattr(states, "oddScaleScheme", (None, None))[dim] != "modtile":
    return None
  return int(states.kernel["MIWaveGroup"][dim]), int(states.kernel["MIWaveTile"][dim])


def modTileDistance(waves: int, waveTiles: int) -> tuple:
  """(c, k): the mod tile of wave w lies c - w*k tiles past "the wave's pair-part base + the last slot's static offset".

  Wave w owns tiles w*(n-1) .. w*(n-1)+n-2 and the mod tile W*(n-1)+w; its
  last slot is addressed at w*(n-1) + (n-1).  The difference is
  (W-1)*(n-1) - w*(n-2).  Every address of a mod tile is built from this: the
  store arm's held distance (SubtileModTileStore.modTileDistSgpr), the
  single-tile store (GlobalWriteBatch) and, with the slot offset n-1 added,
  the global read's strip offset (SubtileGREmit).
  """
  return (waves - 1) * (waveTiles - 1), waveTiles - 2


def isModSlot(writer, dim: int, coordOffset: int) -> bool:
  """Is the slot at static offset coordOffset (rows for dim 0, columns for dim 1) of a wave its mod tile?

  The mod tile is the wave's last slot along a "modtile" dimension.
  """
  mod = modTileDim(writer, dim)
  if mod is None:
    return False
  kernel = writer.states.kernel
  return coordOffset // kernel["MatrixInstM" if dim == 0 else "MatrixInstN"] == mod[1] - 1

from .SubtileLsu import (
    emitAddLsuVgprOffset, ldsGroupStride, lsuEnabled, lsuStoreSliceCols, wavesPerLsuGroup,
)


# ---------------------------------------------------------------------------
# Shared load/read instruction selection (1D vs 2D A scale)
# ---------------------------------------------------------------------------

def isScale2D(ti):
  """True for the 2D A scale: the TileInfo-side view of isMx2DSubtileScale.

  The value comes from the scale geometry that selectMXScaleGeometry picks
  through isMx2DSubtileScale, and TileInfo asserts that the two agree.
  """
  return ti.scaleRowsPerGroup == MX_SCALE_2D_ROWS_PER_GROUP


def scaleFixIsIdentity(ti, dstReg, srcReg):
  """True when a "perm" fix-up needs no instruction: the 2D A scale fixing a register from itself.

  The result keeps bytes 0 and 1, the only ones consumed: scaleOpSel reads byte 2 or 3 only for the odd
  tile of a pair, and a register that is its own source has none (a one-tile dimension, the last pair of
  an odd one, the mod tile).  The 1D scale rotates its bytes for a start mid-group, so it never skips.
  """
  return isScale2D(ti) and dstReg == srcReg


def scaleLdsReadBytes(ti):
  """Bytes one scale ds_read loads: a u16 of the 2D A scale, a dword of the 1D scale."""
  return 2 if isScale2D(ti) else 4


def emitScaleDtlLoad(ti, kernel, comment=None):
  """The DTL buffer_load (global -> LDS) of one scale epoch, one per wave.

  A lane loads 16 bytes of the 1D scale, and a dword of the 2D A scale.
  """
  tc = ti.tc
  mubuf = MUBUFModifiers(offen=True, offset12=0,
                         glc=bool(kernel[f"NonTemporal{tc}"] & 0x1),
                         slc=bool(kernel[f"NonTemporal{tc}"] & 0x2),
                         nt=bool(kernel[f"NonTemporal{tc}"] & 0x4), lds=True)
  loadClass, widthName = (BufferLoadB32, "b32") if isScale2D(ti) else (BufferLoadB128, "b128")
  return loadClass(dst=None, vaddr=vgpr(ti.sharedVgprGROffset[0]),
                   saddr=sgpr(f"Srd{tc}", 4), soffset=0, mubuf=mubuf,
                   comment=comment or f"scale{tc}: DTL {widthName} load")


def emitScaleDsRead(ti, vdst, vaddr, dsOffset, comment):
  """Read one (scale group, K group) of scales from LDS into the scale dword vdst.

  1D: one ds_read_b32 holds four scales of the lane's row.
  2D: the K group is 8 bytes in the host order [S0,S4,S1,S5,S2,S6,S3,S7]. Lane group c (lane / 16)
  of the MFMA needs the scales of K blocks c and 4 + c, which are the adjacent bytes 2c and 2c + 1,
  so one aligned ds_read_u16 at the lane's address (the lane term is in vaddr) leaves
  [S(c), S(4 + c), 0, 0] in vdst. The MFMA selects byte 0 or 1 (scaleOpSel).
  """
  if isScale2D(ti):
    assert dsOffset % 2 == 0, "the 2D scale read is a u16 and must be 2-byte aligned"
    return DSLoadU16(dst=vgpr(vdst), src=vgpr(vaddr), ds=DSModifiers(offset=dsOffset),
                     comment=comment)
  return DSLoadB32(dst=vgpr(vdst), src=vgpr(vaddr), ds=DSModifiers(offset=dsOffset),
                   comment=comment)


def scalePhaseShiftBits(ti):
  """Bits to shift a scale dword right by to turn its next K phase into byte 0 (see scaleOpSel)."""
  return 8 if isScale2D(ti) else 8 * SCALE_SUBTILES_PER_GROUP


def scaleOpSel(ti, mmaTile, kPhase):
  """Byte of a lane's scale dword that scales one MFMA of the LR subtile.

  The 1D dword holds one byte per (16-row MMA tile, K step), with step 0 first. The 2D dword
  holds one per K step only, in bytes 0 and 1, because both 16-row halves of a group share
  the scale.
  """
  mShape, kShape = ti.lrSubtileShape
  if isScale2D(ti):
    # A "perm" dimension packs the pair's two groups as [S_lo(ph0), S_lo(ph1), S_hi(ph0), S_hi(ph1)].
    # "modtile" reads whole groups, so both tiles of a pair take the group's bytes 0 and 1.
    return (2 * (mmaTile % 2) if ti.scaleMode == "perm" else 0) + kPhase % kShape
  return mmaTile % mShape + mShape * (kPhase % kShape)


# ---------------------------------------------------------------------------
# Scale GR load (DTL)
# ---------------------------------------------------------------------------


def emitScaleGRLoad(ti, writer, kernel):
  """Emit the DTL buffer_load for scale data (global -> LDS)."""
  module = Module(f"Scale GR Load ({ti.tc})")
  tc = ti.tc

  module.add(SMovB32(dst=mgpr(0), src=sgpr(f"LocalWriteBaseAddr{tc}"),
             comment=f"scale{tc}: M0 = scaleLdsBase"))
  module.add(emitScaleDtlLoad(ti, kernel))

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
    module.add(emitScaleDsRead(ti, vdst, ti.sharedVgprLROffset[0], dsOffset,
                               f"scale{tc}[group{gid}]: {scaleLdsReadBytes(ti)}B from LDS"))

  return module


# ---------------------------------------------------------------------------
# Scale GR ptr update
# ---------------------------------------------------------------------------

def scaleEpochInc(ti):
  """Bytes the scale SRD advances per epoch, shared by the loop and the tail rewind."""
  # The grid is one LocalSplitU group's view, but all the groups step to the
  # next epoch together, so the advance spans the whole tile's K -- the same
  # reason the data operands advance by loopDepthU rather than by depthU.
  return int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1] * getattr(ti, "lsu", 1))


def emitScaleGRPtrUpdate(ti, writer, kernel, holdOnLastIter=False):
  """Advance scale SRD base pointer by one depthU iteration."""
  # Deferred: SubtileGREmit imports this module, so it cannot be imported here
  # at module scope.
  from .SubtileGREmit import emitSrdAdvance

  module = Module()
  tc = ti.tc

  inc = scaleEpochInc(ti)
  module.addComment0("Scale SRD update: %s += %u" % (tc, inc))
  emitSrdAdvance(module, tc, inc, writer, kernel, holdOnLastIter)
  # Tracked-limit scales (dual-period MXFP8, 2D A) shrink Srd+2 in lock-step so base+num_records stays
  # pinned to the tile end. The unsigned shrink never feeds a wrapped limit to a load: the load of
  # epoch j sees (epochs left - j) * inc >= 0 and any one-past-the-end prefetch sees exactly 0.
  # See test_MXScale2DSubtile.py for the checks on the emitted asm.
  if isMxScaleLimitTracked(kernel, tc):
    module.add(SSubU32(dst=sgpr(f"Srd{tc}+2"), src0=sgpr(f"Srd{tc}+2"), src1=inc,
                       comment="shrink num_records in lock-step with base advance"))
  return module


# ---------------------------------------------------------------------------
# Scale LDS buffer swaps
# ---------------------------------------------------------------------------

def emitScaleGRLDSSwap(ti, writer, kernel):
  """Move the scale GR DTL write target on to the next LDS buffer."""
  module = Module()
  tc = ti.tc
  module.addComment0("Emit code to swap %s GR m0 offsets"%tc)
  module.add(advanceWriteBuffer(kernel, tc, writer.ldsTotalSize))
  return module


def emitScaleLRLDSSwap(ti, writer, kernel):
  """Move the scale LR read offsets on to the next LDS buffer."""
  module = Module()
  module.addComment0("Emit code to swap %s LR vgpr offsets"%ti.tc)
  module.add(advanceReadBuffer(kernel, ti.tc, ti.sharedVgprLROffset, ti.sharedVgprLROffsetSwap, writer.ldsTotalSize))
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

  # A one-byte scale span is used as it is. Only a wider scale needs a scaled copy, and its
  # temporary must be allowed to grow the full sgpr pool.
  stmp = None if ti_.bpe == 1 else writer.sgprPool.checkOut(1, tag="_graTileAssignmentScaleSwizzledCommon_stmp", preventOverflow=False)

  # Under LocalSplitU the grid above describes one group's share of the scale
  # tile, so the split below has to run on the thread's index within its group:
  # the whole-workgroup Serial would carry the later groups' threads off the end
  # of the M range and read another tile's scales.  Their own K origin comes
  # back at the end of this function as a displacement.
  serialVgpr = "Serial"
  localSerial = None
  if lsuEnabled(kernel):
    threadsPerLsuGroup = int(kernel["WavefrontSize"]) * wavesPerLsuGroup(kernel)
    localSerial = writer.vgprPool.checkOut(
        1, tag="_graTileAssignmentScaleSwizzledCommon_localSerial")
    module.add(VAndB32(dst=vgpr(localSerial), src0=hex(threadsPerLsuGroup - 1),
               src1=vgpr("Serial"),
               comment="%s: thread index within its LSU group" % tc))
    serialVgpr = localSerial

  # numThreadsPerGroup is the scale K-subtile count times constants that are all
  # powers of two, and MX rejects a non-power-of-two DepthU, so the split is a
  # shift and a mask.
  splitComment = ("%s: groupId = serial / %u, threadId = serial %% %u"
                  % (tc, numThreadsPerGroup, numThreadsPerGroup))
  module.add(VLShiftRightB32(dst=vgpr(vtmp),
             shiftHex=hex(numThreadsPerGroup.bit_length() - 1), src=vgpr(serialVgpr),
             comment=splitComment))
  module.add(VAndB32(dst=vgpr(ti_.sharedVgprGROffset[0]),
             src0=hex(numThreadsPerGroup - 1), src1=vgpr(serialVgpr),
             comment=splitComment))
  spanSgpr = sgpr("ScaleGroupSpan%s"%tc)
  if stmp is not None:
    module.add(SLShiftLeftB32(sgpr(stmp), int(math.log2(ti_.bpe)), spanSgpr, comment="*= bpe (%d)"%(ti_.bpe)))
    spanSgpr = sgpr(stmp)

  module.add(VMulLOU32(dst=vgpr(vtmp), src1=vgpr(vtmp), src0=spanSgpr, comment="Apply scale%s stride to each group"%tc))
  module.add(VLShiftLeftB32(dst=vgpr(ti_.sharedVgprGROffset[0]),
                            shiftHex=hex(loadWidthShift), src=vgpr(ti_.sharedVgprGROffset[0]),
                            comment="Scale by load width for each thread in group"))
  module.add(VAddU32(dst=vgpr(ti_.sharedVgprGROffset[0]), src0=vgpr(ti_.sharedVgprGROffset[0]), src1=vgpr(vtmp), comment="Final offset calc"))
  # No LocalSplitU term belongs in this register.  Under DTL the vaddr is both
  # the global offset and the LDS offset, so displacing it to reach the group's
  # K slice in memory would displace its LDS writes by the same amount and
  # leave them where the local reads do not look.  The global displacement goes
  # on the scale SRD instead (emitLsuGroupKOffset), which moves only the fetch;
  # the LDS side needs nothing, because M0 already separates the groups.
  if localSerial is not None:
    writer.vgprPool.checkIn(localSerial)
  writer.vgprPool.checkIn(vtmp)
  if stmp is not None:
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
  module.add(_graTileAssignmentScaleSwizzledCommon('MXSA', writer, kernel))
  module.add(_graTileAssignmentScaleSwizzledCommon('MXSB', writer, kernel))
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

  tmpSgpr = writer.sgprPool.checkOut(1, tag="_applyScaleWavePartitionLROffset_tmpSgpr", preventOverflow=False)
  tmp = writer.vgprPool.checkOut(2, tag="_applyScaleWavePartitionLROffset_tmp")

  if tc == 'MXSA':
    module.add(VAndB32(dst=vgpr(tmp), src0=kernel["MIWaveGroup"][0]-1, src1=vgpr(waveId), comment="scale%s: waveId %% 2"%tc))
  else:
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=int(math.log2(kernel["MIWaveGroup"][0])), src=vgpr(waveId), comment="scale%s: waveId / numWavesM"%tc))
    # LocalSplitU stacks the group index above the M x N wave grid, so the
    # shift leaves waveIdN + numWavesN*lsuId behind.  The A branch needs no
    # equivalent: its mask already drops those bits.  Emits nothing at
    # LocalSplitU=1.
    if lsuEnabled(kernel):
      module.add(VAndB32(dst=vgpr(tmp), src0=kernel["MIWaveGroup"][1]-1, src1=vgpr(tmp),
                 comment="scale%s: drop the LSU group bits above waveIdN"%tc))

  waveTiles = int(ti_.localMMATileGrid[0])
  if ti_.oddTileScale and kernel["MIWaveGroup"][index] > 1:
    # Odd per-wave tile count with several waves in this dim: wave w starts at
    # tile w*waveTiles of the macrotile, i.e. in swizzle group (w*waveTiles)>>1
    # and in its second half when w*waveTiles is odd.  (The macrotile itself is
    # a whole number of groups because the wave count is even.)
    groupBytes = int(ti_.lrSubtileSize) * int(ti_.lrLocalSubtileGrid[1])
    # a tile index is (swizzle group, half of the group)
    halfMask = SCALE_SUBTILES_PER_GROUP - 1
    groupShift = SCALE_SUBTILES_PER_GROUP.bit_length() - 1
    if ti_.scaleMode == "modtile":
      # Wave w owns the whole groups from w*(n-1)/2 on and the mod tile in
      # group W*(n-1)/2 + (w>>1), its second half when w is odd.
      numWaves = int(kernel["MIWaveGroup"][index])
      vMod = ti_.sharedVgprLROffset[1]
      # (the parity goes into the selector register, as below)
      if ti_.scalePermNeedsSelector:
        module.add(VAndB32(dst=vgpr(ti_.scalePermSelVgpr), src0=halfMask, src1=vgpr(tmp), comment="scale%s: mod tile is the 2nd half of its swizzle group?"%tc))
      module.add(VLShiftRightB32(dst=vgpr(vMod), shiftHex=hex(groupShift), src=vgpr(tmp), comment="scale%s: wave / 2"%tc))
      module.add(VAddU32(dst=vgpr(vMod), src0=vgpr(vMod), src1=numWaves * (waveTiles - 1) // SCALE_SUBTILES_PER_GROUP, comment="scale%s: swizzle group of the mod tile"%tc))
      module.add(SMovB32(dst=sgpr(tmpSgpr), src=groupBytes, comment="scale%s: LDS bytes per swizzle group"%tc))
      module.add(VMulLOU32(dst=vgpr(vMod), src0=sgpr(tmpSgpr), src1=vgpr(vMod), comment="scale%s: mod tile partition offset"%tc))
      module.add(SMovB32(dst=sgpr(tmpSgpr), src=(waveTiles - 1) // SCALE_SUBTILES_PER_GROUP * groupBytes, comment="scale%s: LDS bytes of a wave's pair part"%tc))
      module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: partition offset"%tc))
      writer.vgprPool.checkIn(tmp)
      writer.sgprPool.checkIn(tmpSgpr)
      return
    # The parity goes into the selector register, which the group-read
    # setup (_scaleGroupReadSetup) turns into the selector in place.
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=waveTiles, comment="scale%s: MMA tiles per wave"%tc))
    module.add(VMulLOU32(dst=vgpr(tmp), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: wave's first tile in the macrotile"%tc))
    if ti_.scalePermNeedsSelector:
      module.add(VAndB32(dst=vgpr(ti_.scalePermSelVgpr), src0=halfMask, src1=vgpr(tmp), comment="scale%s: wave starts in the 2nd half of a swizzle group?"%tc))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(groupShift), src=vgpr(tmp), comment="scale%s: wave's first swizzle group"%tc))
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=groupBytes, comment="scale%s: LDS bytes per swizzle group"%tc))
    module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: partition offset"%tc))
  else:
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
#   (2D A scale: laneId / 16 * 2 instead of laneId * 4)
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

# laneOffset is laneId * 4, so the lane group shift carries this extra amount.
_SCALE_LANE_OFFSET_SHIFT = 2


def _addScale2DLaneGroupOffset(module, writer, ti_, dstVgpr, laneOffsetVgpr, label):
  """Add 2 * (laneId / mmaTileShape[0]) to dstVgpr, from the laneId * 4 in laneOffsetVgpr.

  Lane group c reads the two adjacent scale bytes 2c and 2c + 1 of its 8-byte K group.
  """
  laneGroup = writer.vgprPool.checkOut(1, tag="_addScale2DLaneGroupOffset_laneGroup")
  module.add(VLShiftRightB32(dst=vgpr(laneGroup), shiftHex=hex(int(math.log2(ti_.mmaTileShape[0])) + _SCALE_LANE_OFFSET_SHIFT),
                             src=vgpr(laneOffsetVgpr), comment="%s: c = laneId / %u" % (label, ti_.mmaTileShape[0])))
  module.add(VLShiftLeftAddU32(dst=vgpr(dstVgpr), shiftHex=hex(1), src0=vgpr(laneGroup), src1=vgpr(dstVgpr),
                               comment="%s: lrOffset = c * 2" % label))
  writer.vgprPool.checkIn(laneGroup)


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
  _applyScaleWavePartitionLROffset(module, writer, kernel, tiA_, waveIdVgpr)
  _applyScaleWavePartitionLROffset(module, writer, kernel, tiB_, waveIdVgpr)
  writer.vgprPool.checkIn(waveIdVgpr)
  laneOffset = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_laneOffset")
  module.add(VAndB32(dst=vgpr(laneOffset), src0=vgpr("Serial"), src1=wavesize-1, comment="scale: laneId"))
  module.add(VLShiftLeftB32(dst=vgpr(laneOffset), shiftHex=hex(2), src=vgpr(laneOffset), comment="scale: laneId * 4"))
  if isScale2D(tiA_):
    _addScale2DLaneGroupOffset(module, writer, tiA_, tiA_.sharedVgprLROffset[0], laneOffset, "scaleA")
  else:
    module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(laneOffset), src1=vgpr(tiA_.sharedVgprLROffset[0]), comment="scaleA: lrOffset = laneId * 4"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(laneOffset), src1=vgpr(tiB_.sharedVgprLROffset[0]), comment="scaleB: lrOffset = laneId * 4"))
  tmpSgpr = writer.sgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_tmpSgpr", preventOverflow=False)
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSA), comment="scale: LDS offset for A scale"))
  module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(tiA_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleA: +=LDS offset"))
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSB), comment="scale: LDS offset for B scale"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(tiB_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleB: +=LDS offset"))
  for ti_, start in ((tiA_, writer.ldsStartOffsetMXSA), (tiB_, writer.ldsStartOffsetMXSB)):
    if ti_.scaleMode == "modtile":
      # the mod tile's address: lane dword and region start as for the pair part
      vMod = ti_.sharedVgprLROffset[1]
      if isScale2D(ti_):
        _addScale2DLaneGroupOffset(module, writer, ti_, vMod, laneOffset, "scale%s mod tile" % ti_.tc)
      else:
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
  if not rotatesLdsBuffers(kernel):
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=writer.ldsTotalSize, comment="scale: total LDS size for swap"))
  for ti_ in [tiA_, tiB_]:
    if ti_.oddTileScale:
      continue     # set up with its start parity below
    initReadBuffer(kernel, module, ti_.tc, ti_.sharedVgprLROffset, ti_.sharedVgprLROffsetSwap, sgpr(tmpSgpr),
                   "scale%s: LR swap" % ti_.tc)
  writer.sgprPool.checkIn(tmpSgpr)
  for ti_ in [tiA_, tiB_]:
    if ti_.oddTileScale:
      module.add(_scaleGroupReadSetup(writer, ti_))
  return module


def _scaleGroupReadSetup(writer, ti_):
  """Parity setup and LDS swap of an odd scale dimension ("perm", "modtile").

  p = 1 when the wave's first tile (the mod tile under "modtile") is the
  second half of a 32-row swizzle group: a runtime wave parity when the
  dimension has several waves, else the workgroup parity recorded by
  computeLoadSrd (ScaleStartParity).

  Uses no scratch register: constants go through the dimension's own swap
  register, which is written last.
  """
  module = Module("scale%s: start-parity setup" % ti_.tc)
  tc_ = ti_.tc
  vSwapE = ti_._sharedVgprLROffsetSwap[0]
  sPar = "ScaleStartParity%s" % tc_
  vSel = ti_.scalePermSelVgpr
  # Several waves in the dimension: _applyScaleWavePartitionLROffset has put
  # the wave's parity into the selector register.  One wave: the workgroup's.
  perWave = writer.states.kernel["MIWaveGroup"][0 if tc_ == "MXSA" else 1] > 1
  if perWave == (sPar in writer.sgprs):
    raise OddScaleSchemeError("%s: scale%s: exactly one start-parity source expected (%s)"
                              % (writer.states.kernelName, tc_, "per wave and per workgroup" if perWave else "none"))
  # Without a selector every fix-up of the dimension is skipped (scaleFixIsIdentity).
  if ti_.scalePermNeedsSelector:
    if not perWave:
      module.add(VMovB32(dst=vgpr(vSel), src=sgpr(sPar), comment="scale%s: p (workgroup starts mid-group)" % tc_))
    # Reads stay at the aligned group base for both parities; only the byte
    # selector of the fix-up depends on p ("modtile": of the mod tile's one).
    selDelta, selIdentity = (SCALE_PERM_SEL_DELTA_2D, SCALE_PERM_SEL_IDENTITY_2D) if isScale2D(ti_) \
        else (SCALE_PERM_SEL_DELTA, SCALE_PERM_SEL_IDENTITY)
    module.add(VMovB32(dst=vgpr(vSwapE), src=hex(selDelta), comment="scale%s: selector delta for a start mid-group" % tc_))
    module.add(VMulLOU32(dst=vgpr(vSel), src0=vgpr(vSwapE), src1=vgpr(vSel), comment="scale%s: p * delta" % tc_))
    module.add(VMovB32(dst=vgpr(vSwapE), src=hex(selIdentity), comment="scale%s: identity byte selector" % tc_))
    module.add(VAddU32(dst=vgpr(vSel), src0=vgpr(vSel), src1=vgpr(vSwapE), comment="scale%s: v_perm selector" % tc_))
  _initScaleReadBuffer(writer, module, ti_)
  return module


def _initScaleReadBuffer(writer, module, ti_):
  """Start the read offsets in the first buffer, seeding each swap register with the stride when toggling."""
  kernel = writer.states.kernel
  comment = "scale%s: LR swap" % ti_.tc
  if rotatesLdsBuffers(kernel):
    # The rotation needs no stride operand.
    initReadBuffer(kernel, module, ti_.tc, ti_.sharedVgprLROffset, ti_.sharedVgprLROffsetSwap, None)
    return
  for offset, swapMask in zip(ti_.sharedVgprLROffset, ti_.sharedVgprLROffsetSwap):
    module.add(VMovB32(dst=vgpr(swapMask), src=hex(writer.ldsTotalSize), comment="scale%s: total LDS size for swap" % ti_.tc))
    initReadSwapMask(kernel, module, swapMask, offset, vgpr(swapMask), comment)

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

  assert len(tileInfo.sharedVgprGROffset) > 0, "Scale GR requires at least 1 GR offset VGPR"

  module.addComment0("Scale GR: %s (DTL: BufferLoadB%d -> LDS)" % (tc, 32 if isScale2D(tileInfo) else 128))

  # Set M0 to scale LDS base address for DTL write destination
  module.add(SMovB32(dst=mgpr(0), src=sgpr("LocalWriteBaseAddr%s"%tc),
                     comment="scale%s: M0 = scaleLdsBase" % tc))

  # DTL load: data goes directly from global memory to LDS (no intermediate VGPR)
  scaleComment = None
  if mt is not None:
    mt_s = " MT=n" if int(mt) == 0 else " MT=n+%d" % int(mt)
    scaleComment = "%s%s tile=0 K=0" % ("SA" if tc == "MXSA" else "SB", mt_s)
  module.add(emitScaleDtlLoad(tileInfo, kernel, scaleComment))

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
  module.add(emitScaleDsRead(tileInfo, vdst, tileInfo.sharedVgprLROffset[0], dsOffset,
                             "scale%s[group%u]: load %uB from LDS" % (tc, scaleGroupIdx, scaleLdsReadBytes(tileInfo))))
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

def _waveBaseShift(dst, waveId, bytesPerLoad, forTensors):
  return VLShiftLeftB32(dst=vgpr(dst), shiftHex=hex(bytesPerLoad.bit_length() - 1), src=vgpr(waveId),
                        comment="Apply wave-specific common offset (%u) for %s" % (bytesPerLoad, forTensors))


##################################################
# Subroutine to generate DTL M0 LDS buffer swap
#
# For Swizzled Scales each wave will collectively stream
# the scale values
#
def globalReadScaleSwizzledDTLInitCommonSgpr(writer, kernel):
  module = Module()
  module.addComment0("Compute shared offsets used by m0 in DTL loads")
  if isSingleWave(kernel):
    # The base is the region offset alone, so set it instead of adding it to 0.
    module.add(SMovB32(dst=sgpr("LocalWriteBaseAddrMXSA"), src=hex(writer.ldsStartOffsetMXSA), comment="single wave, base is the MXSA region offset"))
    module.add(SMovB32(dst=sgpr("LocalWriteBaseAddrMXSB"), src=hex(writer.ldsStartOffsetMXSB), comment="single wave, base is the MXSB region offset"))
  else:
    _emitScaleWriteBaseFromWaveId(writer, kernel, module)
    module.add(SAddU32(dst=sgpr("LocalWriteBaseAddrMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=hex(writer.ldsStartOffsetMXSA), comment=""))
    module.add(SAddU32(dst=sgpr("LocalWriteBaseAddrMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=hex(writer.ldsStartOffsetMXSB), comment=""))

  for tc in ("MXSA", "MXSB"):
    initWriteBuffer(kernel, module, tc, "LocalWriteBaseAddr%s" % tc, writer.ldsTotalSize)
  return module


def _emitScaleWriteBaseFromWaveId(writer, kernel, module):
  """Multi-wave LocalWriteBaseAddrMXSA/MXSB: each wave's slice of the scale region."""
  wavesize = kernel["WavefrontSize"]
  vgprWaveId = writer.vgprPool.checkOut(1, tag="globalReadScaleSwizzledDTLInitCommonSgpr_vgprWaveId")
  module.add(VLShiftRightB32(dst=vgpr(vgprWaveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="Wave Id"))

  # Each wave's DTL load fills loadWidth * wavesize bytes of its tensor's region, so the
  # per-wave base follows the tensor's own load width.  A and B share one VGPR when they agree.
  bytesPerLoadA = writer.states.mxsa.tileInfo.loadWidthGR * wavesize
  bytesPerLoadB = writer.states.mxsb.tileInfo.loadWidthGR * wavesize
  vgprWaveBaseA = vgprWaveId
  if bytesPerLoadA == bytesPerLoadB:
    vgprWaveBaseB = vgprWaveId
    module.add(_waveBaseShift(vgprWaveBaseA, vgprWaveId, bytesPerLoadA, "A/B"))
  else:
    # A's base overwrites the wave id in place, so B's is derived from it first.
    vgprWaveBaseB = writer.vgprPool.checkOut(1, tag="globalReadScaleSwizzledDTLInitCommonSgpr_vgprWaveBase")
    module.add(_waveBaseShift(vgprWaveBaseB, vgprWaveId, bytesPerLoadB, "scale"))
    module.add(_waveBaseShift(vgprWaveBaseA, vgprWaveId, bytesPerLoadA, "scale"))

  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  for tc, vgprWaveBase in (("MXSA", vgprWaveBaseA), ("MXSB", vgprWaveBaseB)):
    module.add(VReadfirstlaneB32(dst=sgpr("LocalWriteBaseAddr%s" % tc), src=vgpr(vgprWaveBase),
                                 comment="Store base LDS offset, will be modified"))
  writer.vgprPool.checkIn(vgprWaveId)
  if vgprWaveBaseB != vgprWaveId:
    writer.vgprPool.checkIn(vgprWaveBaseB)
