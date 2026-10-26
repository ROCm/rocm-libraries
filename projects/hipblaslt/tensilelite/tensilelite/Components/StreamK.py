################################################################################
#
# Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

from ..ExecutionPolicy import isStreamKSpatialCluster, isPersistent, isPersistentDataParallel, hasStaticAssignment, hasDynamicAssignment, hasDynamicPath, hasHybridAssignment, usesStreamKArrivalFixup, usesStreamKDynamicParallel
from rocisa.enum import CacheScope
from rocisa.code import Module, Label, RegSet
from rocisa.container import vgpr, sgpr, mgpr, SMEMModifiers, MUBUFModifiers, DSModifiers, replaceHolder, EXEC, VOP3PModifiers, ContinuousRegister
from rocisa.instruction import SMovMask, SAndSaveExecMask, GlobalInv, GlobalWb, SAddCU32, SAddU32, SAndB32, SAndSaveExecB32, SAndSaveExecB64, SBarrier, SBitcmp1B32, SBranch, SCBranchSCC0, SCBranchSCC1, SCMovB32, SCSelectB32, SCmpEQU32, SCmpEQU64, SCmpGeU32, SCmpGtU32, SCmpLeU32, SCmpLtU32, SLShiftLeftB32, SLShiftLeftB64, SLShiftRightB32, SLoadB32, SMaxI32, SMaxU32, SMinU32, SMovB32, SMovB64, SMulHIU32, SMulI32, SNop, SOrB32, SSleep, SStoreB32, SSubU32, SSubBU32, SWaitCnt, SWaitXCnt, VAddF32, VAddF64, VAddPKF16, VAddU32, VLShiftRightB32, VMovB32, VReadfirstlaneB32, VCvtBF16toFP32, BufferLoadB32, BufferStoreB32, VCmpXLtU32, SLongBranch, SLongBranchPositive, SLongBranchNegative, SAtomicInc, DSLoadB32, DSStoreB32, VAndB32, VLShiftLeftB32
from rocisa.functions import scalarStaticDivideAndRemainder, sMagicDiv2, vectorStaticMultiply, BranchIfNotZero, scalarUInt24DivideAndRemainder, scalarUInt32DivideAndRemainder

from .Subtile.SubtileLREmit import localReadResetOffsetsSubtile

from ..Common import IsaVersion, print2, ceilDivide, log2, DataDirection
from ..Common.Utilities import isSubtileSwizzledTensor
from ..Common.DebugInstrMask import keepInstrComment
from ..Component import Component
from .TileProcessingStrategy import TileProcessingStrategy, TileWork
from .WorkAssignment import QueuePartition, StaticPartition, \
    _emitMailboxAddressAndWave0Skip, _emitWorkItemMailbox, _mailboxLds0Token
from .ClusterTileMapping import ClusterTileMapping
from ..AsmMemoryHelpers import dsLoad, dsStore
from ..AsmStoreState import StoreState, VectorDataTypes
from ..AsmAddressCalculation import AddrCalculation
import abc

from contextlib import contextmanager
from copy import deepcopy


# ----------------------------------------------------------------------------
# Scale-epoch granularity
#
# Under a pre-shuffled MX scale layout the scale period is a fixed 256 K for
# every MX data type, so a DepthU below that makes one scale fetch serve
# 256/DepthU consecutive data iterations. The kernel selects the K phase within
# that epoch from a compile-time constant (the unrolled copy index), and the
# swizzle block is atomic, so a workgroup handed a range that begins partway
# through an epoch cannot address it: it applies the wrong half of every scale
# for its whole range.
#
# Stream-K therefore has to divide K in whole epochs. Every mapping site below
# distributes the leftover in units of skKGranularity instead of single
# iterations, which keeps every workgroup start on an epoch boundary. The host
# packs SKItersPerWG already rounded down to a multiple of the same quantum
# (StreamK::Static::computeSplit in StreamK.cpp), so the leftover is a whole
# number of epochs and the closed-form inverses in the fixup path stay valid.
#
# This is a no-op (granularity 1) for every non-dual-period kernel.

SCALE_SWIZZLE_K = 256


def skKGranularity(kernel):
    """Iterations per scale epoch: the quantum Stream-K must not split inside.

    Derived from DepthU rather than from _ScaleReuse so that it is the same
    expression as the host's ContractionSolution::skKGranularity(), which has no
    access to the derived scale parameters. The assert pins the two descriptions
    of the same quantity together.
    """
    if kernel.get("MXScaleFormat") != "HostPreSwizzle":
        return 1
    depthU = kernel["DepthU"]
    if depthU >= SCALE_SWIZZLE_K or SCALE_SWIZZLE_K % depthU != 0:
        return 1
    granularity = SCALE_SWIZZLE_K // depthU
    assert granularity == max(kernel.get("_ScaleReuseA") or 1, kernel.get("_ScaleReuseB") or 1), \
        "scale-epoch granularity disagrees with the kernel's scale reuse factor"
    return granularity


def _assertAdvertised(kernel, name, emitted):
    """The host acts on the capability `name` that the kernel advertises; it
    must match what the kernel emits."""
    advertised = kernel.get("InternalSupportParams", {}).get(name)
    assert advertised is None or bool(advertised) == emitted, \
        "%s=%s disagrees with the emitted code" % (name, advertised)


def skExtraWgCount(module, kernel, dst, src, comment):
    """Emit `dst = <number of workgroups that get one extra epoch>`.

    The leftover the device derives is in iterations. With a granularity above
    one it is a whole number of epochs, and it is the epoch count -- not the
    iteration count -- that says how many workgroups carry an extra one.
    """
    g = skKGranularity(kernel)
    if g == 1:
        return src
    module.add(SLShiftRightB32(dst=sgpr(dst), src=sgpr(src), shiftHex=log2(g),
                               comment=comment))
    return dst


def skPaddedItersPerTile(module, kernel, dst, src,
                         comment="ItersPerTile rounded up to a whole scale epoch"):
    """Emit `dst = src rounded up to a whole number of scale epochs`.

    Stream-K cuts K out of a flat space of tiles*itersPerTile iterations, so
    tile t begins at flat index t*itersPerTile. Rounding the chunk lengths to a
    whole epoch is not enough to keep every workgroup on an epoch boundary:
    when itersPerTile is not itself a multiple of the epoch, the odd tiles
    start mid-epoch and so does the first chunk inside them.

    Measuring the flat space in padded tiles fixes it for every tile at once --
    tile starts, and so the cuts between them, are all multiples of the epoch.
    The padding is never executed: skTileIndex clamps each workgroup's range to
    the real ItersPerTile, so the up-to-(epoch-1) iterations at the end of a
    tile belong to no workgroup. Nor can a workgroup land entirely in the
    padding, since the padding is narrower than one epoch and every chunk
    starts on an epoch boundary: the last boundary before the padded end is
    paddedIters-g, which is below the real count.

    Mirrors StreamK::paddedItersPerTile() on the host. Returns
    the register holding the count: `src` itself when one epoch is one
    iteration, so a kernel without scale reuse emits what it emitted before.
    """
    g = skKGranularity(kernel)
    if g == 1:
        return src
    module.add(SAddU32(dst=sgpr(dst), src0=sgpr(src), src1=(g - 1), comment=comment))
    module.add(SAndB32(dst=sgpr(dst), src0=sgpr(dst), src1=hex((-g) & 0xFFFFFFFF),
                       comment="mask to the epoch boundary; with the +g-1 above, rounds up"))
    return dst


@contextmanager
def skPaddedItersPerTileTmp(writer, kernel, module, sIpt,
                            comment="ItersPerTile rounded up to a whole scale epoch"):
    """skPaddedItersPerTile() into a temp SGPR held for the body of the `with`.

    For the sites that have no free register to hand. With an epoch of one
    iteration nothing is allocated and the ItersPerTile register is yielded
    straight back.
    """
    g = skKGranularity(kernel)
    if g == 1:
        yield sIpt
        return
    with writer.allocTmpSgpr(1, tag="skPaddedItersPerTile") as res:
        yield skPaddedItersPerTile(module, kernel, res.idx, sIpt, comment)


# ----------------------------------------------------------------------------
# Uniform-summation-order (USO) runtime bit
#
# USO is host-side runtime state and defaults OFF. The kernel therefore carries
# BOTH Stream-K K-split mappings and picks one at runtime:
#
#   USO off -> historical global "first-E" mapping, identical to the baseline
#              before the per-tile split mapping: a flat split of
#              skTiles*itersPerTile iterations across skGrid WGs where the first
#              E workgroups get one extra iteration. WG ranges may straddle a
#              tile boundary.
#   USO on  -> per-tile extra-iters mapping: each tile's iterations are split
#              among exactly F = skGrid/skTiles workgroups, so no range straddles
#              a tile boundary (required for row-uniform summation order).
#
# The selector rides in bit 29 of the MagicShiftItersPerTile kernel argument.
# That bit is free: magicNumberAlg2 (MagicDivision.hpp) packs
# abit(31) | shift, and the shift field never exceeds 6 bits (bits 0..5).
# Bit 30 is already taken by the SK5 hybrid mode bit (see _extract_hybrid_mode).
#
#   31 = magic "add" bit | 30 = SK5 mode | 29 = USO | 28..6 = zero | 5..0 = shift
#
# The host sets bit 29 iff internalArgsSupport.perTileExtraIters &&
# problem.getParams().uniformSummationOrder().
#
# The bit is tested IN PLACE at each of the three divergence sites with a single
# s_bitcmp1_b32 (see emitUsoBranchToGlobal); it is never extracted into a
# dedicated SGPR and never cleared. That costs the same one SALU per site as a
# compare against a held copy while freeing a kernel-lifetime SGPR, which SK5
# kernels on gfx950 (MaxSgpr=102) can be unable to spare.
#
# Leaving the bit resident is safe for every other reader of the register:
#   * sMagicDiv2 (rocisa f_math.hpp) masks with 0x7fffffff and feeds the result
#     to s_lshr_b32 as the SHIFT AMOUNT operand. s_lshr_b32 is architecturally
#     defined as D.u = S0.u >> S1.u[4:0], so bits above 4 of the shift operand
#     are ignored by hardware on every supported target. Both magic-div
#     consumers (skTileIndex and the linear-reduction fixup start-iteration calc
#     in storeBranches) are of this form; SK5's skTileIndex additionally
#     pre-masks with 0x8000001F for the SKTiles-overlay reason below.
#   * SK5 aliases sgprSKTiles onto sgprMagicShiftItersPerTile. Every SKTiles
#     read is on the dynamic arm, where the host sets bit 29 only for kernels
#     with SupportStreamKDynamicParallel, which clear it first
#     (_HYBRID_DYNAMIC_PARALLEL_BIT). The host also asserts skTiles clears
#     StreamK::Slot2Bits::TileReservedMask when it packs it. So the alias only
#     ever sees a clean tile count.
#   * _emitModeExtraction touches bit 30 only.
_SK_USO_BIT = 29

# Hybrid dynamic sub-mode: the same bit selects the parallel (PostGSU)
# reduction; see the SKTiles alias note above.
_HYBRID_DYNAMIC_PARALLEL_BIT = _SK_USO_BIT
# WorkAssignmentMode bits 0-7 hold the sub-mode (0 static, 1 dynamic); bit 8
# flags the parallel reduction and is set only on the dynamic arm, so every
# "== 0" dispatch still takes the dynamic path. Compare a specific sub-mode only
# after masking with _HYBRID_SUBMODE_MASK.
_HYBRID_SUBMODE_MASK = 0xFF
_HYBRID_PARALLEL_REDUCTION_FLAG_BIT = 8


class StreamKMemoryOrdering(Component):
    """
    Memory-ordering fences and flag accessors for the StreamK partial-tile
    handshake.

    StreamK uses a producer/consumer protocol: one workgroup writes a partial
    tile to a workspace and signals completion via a flag, and other
    workgroups poll the flag and read the partials. The required cross-CU
    memory ordering depends on the target's capabilities:

    - Most arches: `s_waitcnt vscnt(0)` before the flag store and an SMEM
      flag load with `glc/dlc/scope:SCOPE_DEV` are sufficient because
      ordering between L1/L2 and the device-scope coherence point is
      implicit.

    - gfx1250/gfx1251: flag reads use VMEM because SMEM is not coherent with
      the VMEM flag store. When MTypeNC is True (e.g. gfx1250-strict), release
      needs DEV writeback and acquire needs DEV invalidation. Non-strict
      gfx1250 and gfx1251 exclude NC mappings: hardware keeps L2 coherent, so
      release retains only completion waits and acquire uses SE invalidation.
      XNACK-replay can still reorder volatile/atomic VMEM past in-flight
      VMEM, so the separate `s_wait_xcnt 0` drains remain necessary.

    - gfx950: L2 is split across XCDs. Workspace partials already
      store with glc+slc, but SMEM flag traffic and workspace loads without
      glc+slc can observe a stale per-XCD L2 line. gfx950 cannot emit
      `global_wb`/`global_inv` (that ISA is gfx1250-only), so the handshake
      uses VMEM flags with glc+slc and waitcnt fences instead.

    Selection is driven by `HasInvWbDevFences` (gfx1250, gfx1251) and
    `HasXCDSplitL2` (gfx950). The XNACK-replay drain in
    `preVolatileVmem` is gated separately on `RequiresXCntForVolatileVMEM`
    and lives on the abstract base so a future arch needing only one of
    the two can be supported by adding a single capability flag.
    """
    def __call__(self):
        assert(0)

    def useSmemFlags(self) -> bool:
        """True if the handshake may use SMEM s_store/s_load for the flag.

        gfx950 must use VMEM: SMEM is not coherent across XCD-split L2.
        """
        return True

    @staticmethod
    def _hasXcdSplitL2(writer) -> bool:
        """True on gfx950 (XCD-split L2).

        Prefers the `HasXCDSplitL2` arch cap. If rocisa is older and the cap is
        missing, fall back to ISA so kernel gen still takes the coherent path.
        """
        if writer.states.archCaps.get("HasXCDSplitL2"):
            return True
        ver = getattr(writer.states, "version", None)
        if ver is None:
            return False
        return tuple(ver)[:3] in ((9, 5, 0),)

    def preVolatileVmem(self, writer, comment="") -> Module:
        """Drain in-flight VMEM (XNACK-replay) before a volatile/atomic VMEM op.

        Required on arches with `RequiresXCntForVolatileVMEM` or
        `EnableXnackReplay`. No-op elsewhere.
        """
        module = Module("StreamK pre-volatile VMEM drain")
        if writer.states.archCaps["RequiresXCntForVolatileVMEM"] or \
                writer.states.archCaps["EnableXnackReplay"]:
            module.add(SWaitXCnt(xcnt=0, comment=comment))
        return module

    @abc.abstractmethod
    def releaseFence(self, writer) -> Module:
        """Memory fence ordering prior partial-tile stores before the flag store."""
        pass

    @abc.abstractmethod
    def acquireFence(self, writer) -> Module:
        """Memory fence after observing the flag and before reading partials."""
        pass

    @abc.abstractmethod
    def readFlag(self, writer, dst, soffset) -> Module:
        """Read the StreamK completion flag into SGPR `dst` for compare."""
        pass

    @abc.abstractmethod
    def flagBufferMubuf(self) -> MUBUFModifiers:
        """MUBUF modifiers for buffer load/store of the flag word."""
        pass


class StreamKMemoryOrderingDefault(StreamKMemoryOrdering):
    """No-op cross-CU fences; SMEM flag with glc/dlc/SCOPE_DEV.

    Used on every arch that does not require explicit cross-L2 fences
    and does not split L2 across XCDs (see StreamKMemoryOrderingGfx9Xcd).
    """
    archCaps = {"HasInvWbDevFences": False, "HasXCDSplitL2": False}

    @classmethod
    def matches(cls, writer, debug=False):
        caps = writer.states.archCaps
        if caps.get("HasInvWbDevFences", False):
            return False
        return not cls._hasXcdSplitL2(writer)

    def releaseFence(self, writer) -> Module:
        module = Module("StreamK release fence (default)")
        module.add(SWaitCnt(vscnt=0, comment="wait for data store"))
        return module

    def acquireFence(self, writer) -> Module:
        return Module("StreamK acquire fence (default, no-op)")

    def readFlag(self, writer, dst, soffset) -> Module:
        module = Module("StreamK read flag (SMEM)")
        module.add(SLoadB32(dst=sgpr(dst), base=sgpr("AddressFlags", 2),
                            soffset=soffset,
                            smem=SMEMModifiers(glc=True, dlc=True,
                                               scope=CacheScope.SCOPE_DEV),
                            comment="get flag"))
        module.add(SWaitCnt(kmcnt=0, comment="wait for flag load"))
        return module

    def flagBufferMubuf(self) -> MUBUFModifiers:
        return MUBUFModifiers(offen=True, glc=True, dlc=True,
                              scope=CacheScope.SCOPE_DEV)


class StreamKMemoryOrderingGfx9Xcd(StreamKMemoryOrdering):
    """VMEM flags with glc+slc and waitcnt fences for XCD-split L2 (gfx950).

    Do not emit global_wb/global_inv here: those instructions are illegal on
    gfx9. Coherent workspace loads are handled separately in readInput('WS').
    """
    archCaps = {"HasInvWbDevFences": False, "HasXCDSplitL2": True}

    @classmethod
    def matches(cls, writer, debug=False):
        caps = writer.states.archCaps
        if caps.get("HasInvWbDevFences", False):
            return False
        return cls._hasXcdSplitL2(writer)

    def useSmemFlags(self) -> bool:
        return False

    def releaseFence(self, writer) -> Module:
        module = Module("StreamK release fence (gfx9 XCD)")
        module.add(SWaitCnt(vlcnt=0, vscnt=0,
            comment="release: wait for partials stores before flag"))
        return module

    def acquireFence(self, writer) -> Module:
        module = Module("StreamK acquire fence (gfx9 XCD)")
        module.add(SWaitCnt(vlcnt=0, vscnt=0,
            comment="acquire: drain before reading partials"))
        return module

    def readFlag(self, writer, dst, soffset) -> Module:
        streamk = Component.TileProcessingStrategy.find(writer)
        module = Module("StreamK read flag (VMEM gfx9 XCD)")
        flagVgpr = writer.vgprPool.checkOut(1, "flagAcq")
        module.add(streamk.getFlagValue(writer, dst=vgpr(flagVgpr),
            soffset=soffset, comment="acquire: get flag (VMEM)"))
        module.add(SWaitCnt(vlcnt=0, comment="acquire: wait VMEM flag load"))
        module.add(VReadfirstlaneB32(dst=sgpr(dst), src=vgpr(flagVgpr),
            comment="move VMEM flag to SGPR for compare"))
        writer.vgprPool.checkIn(flagVgpr)
        return module

    def flagBufferMubuf(self) -> MUBUFModifiers:
        # glc+slc (sc0/sc1): miss per-XCD L2, same coherence as workspace stores.
        return MUBUFModifiers(offen=True, glc=True, slc=True)


class StreamKMemoryOrderingDevScopeFences(StreamKMemoryOrdering):
    """Target-dependent cache fences plus a VMEM-coherent flag read.

    MTYPE NC mappings need DEV writeback/invalidation. Without NC, completed
    stores need no software L2 writeback. Release still drains loads/stores;
    acquire invalidates stale copies below SE scope. VMEM flags remain necessary.
    """
    archCaps = {"HasInvWbDevFences": True}

    def releaseFence(self, writer) -> Module:
        module = Module("StreamK release fence (dev-scope)")
        module.add(SWaitCnt(vlcnt=0,
            comment="release: drain in-flight loads"))
        module.add(SWaitCnt(vscnt=0, comment="wait for data store"))
        if writer.states.archCaps.get("MTypeNC", True):
            module.add(GlobalWb(scope=CacheScope.SCOPE_DEV,
                comment="release: writeback partials to L2-coherent point"))
            module.add(SWaitCnt(vlcnt=0, vscnt=0,
                comment="release: wait for global_wb"))
        return module

    def acquireFence(self, writer) -> Module:
        # Invalidate before the flag poll and again before consuming partials.
        # The memory accesses stay DEV-scoped even when L2 coherence permits
        # the narrower invalidation; missing capability data stays conservative.
        module = Module("StreamK acquire fence (dev-scope)")
        scope = CacheScope.SCOPE_DEV if writer.states.archCaps.get("MTypeNC", True) else CacheScope.SCOPE_SE
        module.add(GlobalInv(scope=scope,
            comment="acquire: invalidate before dependent dev-scope read"))
        module.add(SWaitCnt(vlcnt=0, comment="acquire: wait for global_inv"))
        return module

    def readFlag(self, writer, dst, soffset) -> Module:
        streamk = Component.TileProcessingStrategy.find(writer)
        module = Module("StreamK read flag (VMEM)")
        flagVgpr = writer.vgprPool.checkOut(1, "flagAcq")
        module.add(streamk.getFlagValue(writer, dst=vgpr(flagVgpr),
            soffset=soffset, comment="acquire: get flag (VMEM)"))
        module.add(SWaitCnt(vlcnt=0, comment="acquire: wait VMEM flag load"))
        module.add(VReadfirstlaneB32(dst=sgpr(dst), src=vgpr(flagVgpr),
            comment="move VMEM flag to SGPR for compare"))
        writer.vgprPool.checkIn(flagVgpr)
        return module

    def flagBufferMubuf(self) -> MUBUFModifiers:
        return MUBUFModifiers(offen=True, scope=CacheScope.SCOPE_DEV)


def _partialsNamedAbsolute(kernel) -> bool:
    """The partials block of this kernel names every vgpr operand from ValuC base 0.

    The staging registers of the block come from the register pool, and a
    subtile kernel writes them "vgprValuC + absolute index", so vgprValuC has
    to be 0 for the block.  That is possible where the accumulators are read
    with absolute operands (accN, or a pool vgpr for a D tile kept in the
    vgprs).  With MIArchVgpr the accumulators are vgprs that mapAcctoArchRegs
    names "vgprValuC + n" from the D-tile base, so the symbol must keep that
    base: those kernels stage and store one base above the checked-out
    registers, both sides alike.
    """
    return bool(kernel.get("UseSubtileImpl")) and not kernel["MIArchVgpr"]


class StreamK(TileProcessingStrategy):
    kernel = {"TileProcessingStrategy": "StreamK"}
    """
    StreamK code.
    """
    # --- Variant feature flags. Each flag is snapshotted onto
    # writer.states.tileProcessing by KernelWriter._initKernel and queried by
    # call sites that previously branched on the integer value of
    # isPersistent(kernel). Defaults are False; each concrete StreamK*
    # subclass overrides the flags it sets.
    #
    # emitsParallelReductionSgprAliases: emit the SkSplit/skTiles +
    #     SkPartialIdx/Beta SGPR aliases pre-epilogue
    # borrowsSrdWsInEpilogue: epilogue may borrow the SrdWS SGPR pool
    # emitsWorkspaceReductionBpe: epilogue allocates dtype-aware Log2Bpe
    #     SGPRs for the workspace reduction
    # requiresWorkspaceReductionStorePath: the global-write elements
    #     emit must emit the workspace-reduction store branch
    #     (disables noGSUBranch fast path)
    # keepsConstantsInSgpr: the dynamic per-XCD path references SK
    #     kernarg constants directly, so they cannot be cached in VGPRs
    #     on gfx1250
    # supportsSubtileImpl: variant is accepted by UseSubtileImpl=1
    emitsParallelReductionSgprAliases: bool = False
    borrowsSrdWsInEpilogue: bool = False
    emitsWorkspaceReductionBpe: bool = False
    requiresWorkspaceReductionStorePath: bool = False
    keepsConstantsInSgpr: bool = False
    supportsSubtileImpl: bool = False

    def __call__(self):
        assert(0)

    def tileWork(self, kernel):
        completion = ("StreamKTileIdx", "StreamKPartialIdx") if hasDynamicPath(kernel) else ()
        if isStreamKSpatialCluster(kernel):
            completion += ("PersistentPhantomTile",)
        return TileWork("PersistentTileID", "StreamKLocalStart", "StreamKLocalEnd", completion)

    def prefetchEligibility(self, writer, kernel, skip):
        module = Module("StreamK prefetch eligibility")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Parallel reduction: skip PAP"))
        module.add(SCBranchSCC1(labelName=skip.getLabelName()))
        return module

    def staticPartition(self):
        return StaticPartition("PersistentIteration", "PersistentIterationEnd", "skGrid", "PersistentWorkGroupIndex")

    def _contiguousQueueItem(self, writer, kernel, sWorkItemIdx):
        """Renumber a popped work item so each per-XCD queue owns one contiguous
        range of the renumbered items for the whole launch. Used by
        DynamicWorkQueue and by the dynamic sub-mode of Hybrid.

        Queue q pops i = cnt * numQueues + q; the tile decode reads the bijection
        c = q * floor(T / numQueues) + min(q, T % numQueues) + cnt on [0, T)
        (T = TotalItems). The pop, validity check and counter wrap keep i.
        Emitted only for WorkGroupMappingXCC == -1; taken only when the runtime
        WGMXCC == numQueues and the K-coherent field (WGM bits 31:22) is <= 1,
        for any chunk and any number of rounds.
        """
        module = Module("StreamK contiguousQueueItem")
        partition = self.queuePartition()
        numQueues, mask, log2Queues, _ = Component.WorkAssignment.find(writer).queueConstants(writer, kernel)
        if numQueues < 2 or kernel["WorkGroupMappingXCC"] != -1:
            return module
        # Ready-flag waits point to lower items and each queue pops in increasing
        # order, so the lowest unfinished item always runs. Not covered: PAP's
        # reserved next item with work stealing and split overrides (reachable
        # only with the debug split overrides, as PAP launches never split).
        skDone = Label(writer.labels.getNameInc("SK_ContiguousItemDone"), "")
        sQ = writer.sgprPool.checkOut(1, "contiguousQ")
        sTmp = writer.sgprPool.checkOut(1, "contiguousTmp")
        # WGM bits: WGMXCC [13:10], chunk [21:14], K [31:22]. Any chunk is accepted;
        # K > 1 (K-coherent) keeps the interleaved order. Bit 22 is left out of the mask so K 0 and 1 match.
        module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr("WGM"), src1=hex(0xFF803C00), comment="WGMXCC, K > 1 bits"))
        module.add(SCmpEQU32(src0=sgpr(sTmp), src1=hex(numQueues << 10), comment="static uses a block order?"))
        module.add(SCBranchSCC0(labelName=skDone.getLabelName(), comment="no: keep the interleaved order"))
        module.add(SAndB32(dst=sgpr(sQ), src0=sgpr(sWorkItemIdx), src1=hex(mask), comment="q = item % numQueues"))
        module.add(SLShiftRightB32(dst=sgpr(sWorkItemIdx), src=sgpr(sWorkItemIdx), shiftHex=log2Queues, comment="cnt = item / numQueues"))
        module.add(SLShiftRightB32(dst=sgpr(sTmp), src=sgpr(partition.total_items), shiftHex=log2Queues, comment="floor(T / numQueues)"))
        module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr(sQ), src1=sgpr(sTmp), comment="q * floor(T / numQueues)"))
        module.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sTmp), comment="cnt + q * floor(T / numQueues)"))
        module.add(SAndB32(dst=sgpr(sTmp), src0=sgpr(partition.total_items), src1=hex(mask), comment="T % numQueues"))
        module.add(SMinU32(dst=sgpr(sTmp), src0=sgpr(sTmp), src1=sgpr(sQ), comment="min(q, T % numQueues)"))
        module.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sTmp), comment="contiguous item of queue q"))
        module.add(skDone)
        for r in (sTmp, sQ):
            writer.sgprPool.checkIn(r)
        return module

    def persistentTileRegisters(self, kernel):
        peer = ["StreamKClusterPeer"] if isStreamKSpatialCluster(kernel) else []
        return list(self.tileWork(kernel).completion_identity) + ["StreamKLocalStart", "StreamKLocalEnd"] + peer

    def computeTotalTiles(self, writer, kernel, dstSgpr):
        if isStreamKSpatialCluster(kernel):
            return ClusterTileMapping.blockCount(writer, kernel, dstSgpr)
        return super().computeTotalTiles(writer, kernel, dstSgpr)

    def tileIndexToWorkGroup(self, writer, kernel, sTmp):
        if isStreamKSpatialCluster(kernel):
            return ClusterTileMapping.materialize(writer, kernel, sTmp, peer="StreamKClusterPeer")
        return super().tileIndexToWorkGroup(writer, kernel, sTmp)

    def skipPhantomTileStore(self, writer, kernel):
        if isStreamKSpatialCluster(kernel):
            return ClusterTileMapping.skipPhantomCompletion(writer, kernel)
        return super().skipPhantomTileStore(writer, kernel)

    def flagOffset(self, kernel, dst, logicalProducer):
        module = Module("StreamK flag byte offset")
        if isStreamKSpatialCluster(kernel):
            module.add(ClusterTileMapping.physicalSlot(kernel, dst, logicalProducer))
            logicalProducer = sgpr(dst)
        module.add(SLShiftLeftB32(dst=sgpr(dst), src=logicalProducer, shiftHex=log2(4),
                                  comment="flag offset based on physical partial slot"))
        return module

    def persistentWorkspaceRegisters(self, kernel):
        return ["SrdWS"] if kernel["StreamKAtomic"] == 0 else []

    @staticmethod
    def _summationStride(writer, kernel, tc):
        """K stride, in tensor elements, for the StreamK partial-tile offset.

        A swizzled MX scale buffer is block-linear, so one K element is one scale
        byte and the K stride is 1. The logical strides describe the unswizzled
        tensor: strideRef gives the canonical stride, and KernelWriter overwrites
        Strides<tc> with the MN group span. Either would place a workgroup that
        starts mid-tile far outside the buffer.
        """
        if ("MXS" in tc) and kernel.get("UseSubtileImpl") \
           and kernel.get("MXScaleFormat", "NoSwizzle") in ("InMemorySwizzle",
                                                            "HostPreSwizzle"):
            return 1
        return writer.strideRef(tc, kernel["ProblemType"]["IndicesSummation"][0])

    @staticmethod
    def _depthUForTc(kernel, tc):
        """Return the per-StreamK-iteration K-stride (element count) for a tensor.

        StreamK counts iterations in full DepthU units, so non-sparse data
        tensors always use DepthU even in multi-DU mode (where _DepthU{A,B} is
        the smaller per-uid swizzle sub-stride, not a compression).

        For MXSA/MXSB (MX swizzled/pre-shuffle case), the swizzled block size
        is 32 * 256 so an additional *32 multiplier is needed.

        For Sparse problems the compressed data operand and the Metadata
        tensor genuinely hold fewer elements per DepthU of computation, so
        they advance by their per-tensor _DepthU{A,B,Metadata} stride (the
        develop behavior); using full DepthU there would over-advance the SRD.
        """
        if tc in ("MXSA", "MXSB"):
            key = "_DepthU%s" % tc
            if key in kernel:
                _DepthU = kernel[key]
                if kernel.get("UseSubtileImpl"):
                    _DepthU = (_DepthU * 32)
                # Dual-period MXFP8: _DepthUMXS* counts the full 256-K scale
                # epoch, but a StreamK iteration is one data-DU (DepthU), and
                # the mainloop advances the scale SRD once per epoch (every
                # ScaleReuse data iterations).  So the per-StreamK-iteration
                # scale K-stride is the epoch divided by ScaleReuse; using the
                # full epoch over-advances the scale SRD by ScaleReuse and
                # desyncs scales from data on K-split tiles.
                if kernel.get("_DualPeriodMXFP8"):
                    scaleReuse = kernel.get(
                        "_ScaleReuse%s" % ("A" if tc == "MXSA" else "B"), 1)
                    if scaleReuse:
                        _DepthU = _DepthU // scaleReuse
                return _DepthU
            return kernel["DepthU"]
        if kernel["ProblemType"]["Sparse"]:
            key = "_DepthU%s" % tc
            if key in kernel:
                return kernel[key]
        return kernel["DepthU"]

    @staticmethod
    def _preShuffleRows(kernel, tc):
        """Rows a host pre-swizzled block interleaves into one K step, else 1.

        A pre-shuffled tensor stores a whole 16-row block before moving along K,
        so stepping one DepthU window consumes that many rows' worth of K.  The
        unroll loop already advances the SRD by the scaled amount; a workgroup
        whose StreamK range starts mid-tile has to start from the same scale or
        it reads a K position 16x too close to the tile.

        Only the subtile global read walks blocks this way.  The classic (DTV)
        swizzle path steps one row per K window, so scaling its start would move
        the workgroup off its own range.  Swizzled-TDM needs no scaling here
        either: its StreamKLocalStart * GlobalReadIncs K offset is applied to the
        TDM descriptor address, and GlobalReadIncs already carries the MI factor.
        """
        if tc not in ("A", "B"):
            return 1
        if not kernel["ProblemType"].get("SwizzleTensor%s" % tc):
            return 1
        if not isSubtileSwizzledTensor(kernel):
            return 1
        return kernel["MatrixInstM"] if tc == "A" else kernel["MatrixInstN"]

    def shiftSrd(self, writer, srdIdx) -> Module:
      module = Module("shiftSrd")
      if writer.states.archCaps["PacksSrdNumRecordsIntoSrd1"]:
        with writer.allocTmpSgpr(1, tag="shiftSrd_tmpSgprRes") as stmpRes:
          module.addComment("Shift num records for gfx125x")
          module.add(SAndB32(sgpr(stmpRes.idx), sgpr(srdIdx+2), 0x7F))
          module.add(SLShiftLeftB32(sgpr(stmpRes.idx), 25, sgpr(stmpRes.idx)))
          module.add(SAndB32(sgpr(srdIdx+1), sgpr(srdIdx+1), 0x1FFFFFF))
          module.add(SOrB32(sgpr(srdIdx+1), sgpr(srdIdx+1), sgpr(stmpRes.idx)))
          module.add(SLShiftRightB32(sgpr(srdIdx+2), 7, sgpr(srdIdx+2)))

      return module


    def _skv(self, writer, name):
        """Return the VGPR index holding a StreamK constant."""
        return writer.states.persistentConstVgprs[name]

    def emitUsoBranchToGlobal(self, writer, kernel, module, globalLabelName, comment):
        """Emit the single runtime USO predicate AND its branch to the global path.

        Tests bit 29 of MagicShiftItersPerTile in place:
            s_bitcmp1_b32 <magicShift>, 29   ; SCC = 1 <=> USO ON
            s_cbranch_scc0 <globalLabel>     ; USO off -> historical global mapping

        Test and branch are emitted together because s_bitcmp1 sets SCC on the
        USO-ON sense, the opposite of the branch wanted, so splitting them
        invites a call site that branches the wrong way.

        The full device predicate is
            perTileActive = (bit29 != 0) && (skTiles != 0) && (skGrid % skTiles == 0)
        with this USO test OUTERMOST so a USO-off run never executes the divide.

        EVERY mapping divergence site must use this one predicate: if the
        iteration assignment uses one mapping while the fixup's partial-slot
        index uses the other, the fixup reads the WRONG partials and produces
        silently wrong numerics. There are exactly three call sites
        (skAssignIters, skPeerChunkSize, and the storeBranches partialIdx
        computation); the storeBranches past-tile termination check is slaved to
        the third via sCoopEnd == 0 and must NOT get a fourth test.

        On the VGPR-cache path (gfx1250 SK3) the kernarg lives only in a VGPR, so
        a transient SGPR is checked out for the readfirstlane and released before
        the caller acquires skTiles/skGrid, leaving the peak SGPR count at all
        three sites unchanged. In the SGPR case the test is a single instruction
        with no register cost.
        """
        sMagicShift = writer.acquirePersistentConstSgpr(kernel, "MagicShiftItersPerTile")
        if writer.isPersistentConstantsToVgprEnabled(kernel):
            module.add(VReadfirstlaneB32(
                dst=sgpr(sMagicShift),
                src=vgpr(writer.states.persistentConstVgprs["MagicShiftItersPerTile"]),
                comment="USO: read MagicShiftItersPerTile from VGPR cache"))
        module.add(SBitcmp1B32(src0=sgpr(sMagicShift), src1=_SK_USO_BIT, comment=comment))
        writer.releasePersistentConstSgpr(sMagicShift)
        module.add(SCBranchSCC0(labelName=globalLabelName,
                                comment="USO off -> historical global mapping"))

    # ------------------------------------------------------------------
    # Single-hop next-neighbor work stealing (codegen-time, off by default)
    #
    # Queues are one per XCD: numQueues = archCaps["NumXCD"], a power of two so
    # queue mapping uses shift/AND fast masking (queueIdx = PersistentWorkGroupIndex & mask).
    # A queue whose home fetch is empty steals once from its next neighbor
    # s = (q+1) & mask; each queue has exactly one predecessor p = (q-1) & mask.
    #
    # AddressFlags buffer layout (per problem):
    #   [0, numQueues*stride)     per-queue counters, one per cache line
    #   [numQueues*stride, ...)   partials/fixup ready flags (one word per tile)
    # Counter stride == archCaps["CacheLineBytes"] (128B on gfx950), so
    # each per-XCD counter sits on its own line. Each counter's atomic_inc uses a
    # static predecessor-inclusive auto-reset bound, so it self-zeroes every
    # launch -- there is no explicit end-of-kernel reset.


    def prefetchAcrossPersistentSetupNextTile(self, writer, kernel, tPA, tPB, skipLroReset=False):
        """Recompute StreamK tile locals and map tile index to WorkGroup* for the *next* tile.

        After each persistent iteration's main body, ``PersistentIteration`` already holds the starting
        global iteration index for the next chunk (set at the beginning of ``graWorkGroup``).
        Running ``skTileIndex`` + ``tileIndexToWorkGroup`` + WGM remapping here matches the start of the
        next ``setupNewTile`` / ``graWorkGroup`` (without advancing ``PersistentIteration`` again), so
        SGPRs are warm before the persistent back-edge.

        When ``skipLroReset`` is True the local-read-offset reset inside
        ``skTileIndex`` is suppressed.  This is needed when PAP runs *before*
        the NLL body: the NLL still needs the current tile's read pointers."""
        from .WorkGroupMappingAlgos import DefaultWGM, SpaceFillingCurveWalk

        module = Module("StreamK prefetchAcrossPersistentSetupNextTile")
        with writer.allocTmpSgpr(4, 2, "SKPrefetchTemp") as sTmpRes:
            sTmp = sTmpRes.idx
            module.add(self.skTileIndex(writer, kernel, sTmp, tPA, tPB, skipLroReset=skipLroReset))
            module.add(self.tileIndexToWorkGroup(writer, kernel, sTmp))
        if len(kernel["SpaceFillingAlgo"]):
            writer.states.WGMTransformLevels = len(kernel["SpaceFillingAlgo"])
            module.add(SpaceFillingCurveWalk(writer, kernel, "WGM"))
        else:
            module.add(DefaultWGM(writer, kernel, "WGM"))
        return module


    def computeTotalIters(self, writer, kernel, dstSgpr):
        """Compute totalIters = NumWorkGroups0 * NumWorkGroups1 * batchCount * paddedItersPerTile into dstSgpr."""
        module = Module("StreamK computeTotalIters")
        module.add(self.computeTotalTiles(writer, kernel, dstSgpr))
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if writer.isPersistentConstantsToVgprEnabled(kernel):
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sP:
            module.add(SMulI32(dst=sgpr(dstSgpr), src0=sgpr(dstSgpr), src1=sgpr(sP), comment="totalIters = totalTiles * itersPerTile"))
        writer.releasePersistentConstSgpr(sIpt)
        return module

    def skTileIndex(self, writer, kernel, sTmp, tPA, tPB, skipLroReset=False):
        module = Module("StreamK skTileIndex")
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)

        # Always reset pointers to handle odd-exit case which moves LRO to the upper bank.
        # Skipped when PAP calls this before the NLL body: the current
        # tile's local read pointers must stay intact for the remaining MACs.
        # deferLdsAddrs rebuilds them from scratch at ShadowInitStart instead.
        if kernel["PrefetchGlobalRead"] and not skipLroReset and not writer.states.deferLdsAddrs:
            if not kernel["UseSubtileImpl"]:
                module.add(writer.localReadResetOffsets(kernel, tPA))
                if kernel["ProblemType"]["MXBlockA"] and "MX" in tPA:
                    module.add(writer.localReadResetOffsets(kernel, tPA["MX"]))
                if kernel["ProblemType"]["MXBlockB"] and "MX" in tPB:
                    module.add(writer.localReadResetOffsets(kernel, tPB["MX"]))
                module.add(writer.localReadResetOffsets(kernel, tPB))
            else:
                module.add(localReadResetOffsetsSubtile(writer, kernel))

        module.addComment0("StreamK calculate tile idx and map to WG")

        # sTmp = tile index
        sMagicNum = writer.acquirePersistentConstSgpr(kernel, "MagicNumberItersPerTile")
        # Every caller hands in four temps and only sTmp..sTmp+2 are written here, so a
        # parked shift reads back into sTmp+3: PAP's next-tile setup runs this at the
        # kernel's SGPR peak and cannot always spare another register.
        sMagicShift = sTmp + 3 if writer.isPersistentConstantsToVgprEnabled(kernel, "MagicShiftItersPerTile") \
                      else "MagicShiftItersPerTile"
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sMagicNum), src=vgpr(writer.states.persistentConstVgprs["MagicNumberItersPerTile"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sMagicShift), src=vgpr(writer.states.persistentConstVgprs["MagicShiftItersPerTile"])))
        # SK5: mode bit (30) is already cleared at preLoop. Mask magic add
        # (bit 31) and the 5-bit shift into a temp. MagicShiftItersPerTile
        # aliases SKTiles and must keep that overlay.
        if hasHybridAssignment(kernel):
            # PAP calls skTileIndex inside the OptNLL window, where the SGPR pool
            # sits at its high-water mark. Let this scratch temp grow the pool
            # (see _fetchWorkItemAndBroadcast) instead of tripping the
            # preventOverflow guard and failing kernel generation outright.
            sMaskedShift = writer.sgprPool.checkOut(1, "SK5MaskedMagicShift", preventOverflow=False)
            module.add(SAndB32(dst=sgpr(sMaskedShift), src0=sgpr(sMagicShift), src1=hex(0x8000001F),
                               comment="SK5: magic add bit (31) + 5-bit shift in temp, keep SKTiles overlay"))
            sMagicShiftForDiv = sMaskedShift
        else:
            sMaskedShift = None
            sMagicShiftForDiv = sMagicShift
        module.add(sMagicDiv2(sgpr(sTmp), sgpr(sTmp+1), sgpr("PersistentIteration"), sgpr(sMagicNum), sgpr(sMagicShiftForDiv), sgpr(sTmp+2)))
        if sMaskedShift is not None:
            writer.sgprPool.checkIn(sMaskedShift)
        writer.releasePersistentConstSgpr(sMagicNum)
        # sTmp+1 = tile start, sTmp+2 = tile end
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        # The flat space is measured in padded tiles (see skPaddedItersPerTile),
        # so the tile is PADDED iterations wide here. sTmp+2 is free at this
        # point -- sMagicDiv2 is done with it -- and is reused for the padded
        # stride before being rewritten with the tile end.
        #
        # sTmp+2 ends up as the flat end of this tile, which nextStaticCursor
        # takes as the cursor the persistent loop moves to, so it has to be the
        # next tile's start: the real end would leave the workgroup short of it
        # by the padding, and it would map back into the same tile with an empty
        # range and never advance again.
        sIptPadded = skPaddedItersPerTile(module, kernel, sTmp+2, sIpt,
                                          comment="Padded tile stride (whole scale epochs)")
        module.add(SMulI32(dst=sgpr(sTmp+1), src0=sgpr(sTmp), src1=sgpr(sIptPadded), comment="Tile start iteration"))
        module.add(SAddU32(dst=sgpr(sTmp+2), src0=sgpr(sTmp+1), src1=sgpr(sIptPadded), comment="Tile end iteration"))
        # The padding is kept out of the WORK by a separate bound: the local end
        # is capped at the tile's real iteration count, so the up-to-(epoch-1)
        # padded iterations are assigned to no workgroup and never run. With an
        # epoch of one iteration the two bounds are the same register and this
        # is the code it always was.
        g = skKGranularity(kernel)
        sRealEnd = writer.sgprPool.checkOut(1, "skRealTileEnd") if g > 1 else sTmp+2
        if g > 1:
            module.add(SAddU32(dst=sgpr(sRealEnd), src0=sgpr(sTmp+1), src1=sgpr(sIpt),
                               comment="Tile end iteration (real count: bounds the work)"))
        writer.releasePersistentConstSgpr(sIpt)
        # StreamKLocalStart/End are the per-tile local iteration bounds. Under
        # StreamKForceDPOnly every WG spans complete tiles (PersistentIteration is always
        # a multiple of ItersPerTile), so StreamKLocalStart is always 0 and
        # StreamKLocalEnd is always ItersPerTile. These SGPRs are not allocated
        # in DP-only mode; readers use the constants directly.
        module.add(SSubU32(dst=sgpr("StreamKLocalStart"), src0=sgpr("PersistentIteration"), src1=sgpr(sTmp+1), comment="Local iteration start"))
        # A start inside an epoch selects the wrong half of every scale and
        # flips the dual-period tail's parity. The host packs SKItersPerWG so
        # this cannot happen; the assert catches a host built without it.
        if g > 1 and writer.asmAssert.enableAsserts:
            sPhase = writer.sgprPool.checkOut(1, "skLocalStartPhase", preventOverflow=False)
            vAssert = writer.vgprPool.checkOut(2, "skLocalStartEpochAssert")
            module.add(SAndB32(dst=sgpr(sPhase), src0=sgpr("StreamKLocalStart"), src1=g - 1,
                               comment="assert: local start on a scale epoch"))
            module.add(writer.asmAssert.eq(sgpr(sPhase), 0, vAssert))
            writer.vgprPool.checkIn(vAssert)
            writer.sgprPool.checkIn(sPhase)
        # local end (SK tile)
        module.add(SMinU32(dst=sgpr("StreamKLocalEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(sRealEnd), comment="1. (Local) iteration end (SK tile)"))
        module.add(SSubU32(dst=sgpr("StreamKLocalEnd"), src0=sgpr("StreamKLocalEnd"), src1=sgpr(sTmp+1), comment="2. Local iteration end (SK tile)"))
        if g > 1:
            writer.sgprPool.checkIn(sRealEnd)

        return module


    def skExtraIters(self, writer, kernel, sSkExtraIters, sTmp):
        # skExtraIters = skTiles * ItersPerTile - SKItersPerWG * skGrid
        # Use sSkExtraIters/sTmp as readfirstlane destinations to reduce SGPR pressure
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)
        module = Module("StreamK skExtraIters")

        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkExtraIters), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
        sT = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sT), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
            skTilesSrc = sSkExtraIters
        else:
            skTilesSrc = "skTiles"

        # The flat space the host split is in padded tiles, so the leftover is
        # measured against the padded length too. sTmp is free until the
        # SKItersPerWG readfirstlane below reclaims it.
        sTPadded = skPaddedItersPerTile(module, kernel, sTmp, sT)
        module.add(SMulI32(dst=sgpr(sSkExtraIters), src0=sgpr(skTilesSrc), src1=sgpr(sTPadded)))
        writer.releasePersistentConstSgpr(sT)

        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sTmp), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
        sT = writer.acquirePersistentConstSgpr(kernel, "skGrid")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sT), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
            skItersPerWgSrc = sTmp
        else:
            skItersPerWgSrc = "SKItersPerWG"

        module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr(skItersPerWgSrc), src1=sgpr(sT)))
        writer.releasePersistentConstSgpr(sT)

        module.add(SSubU32(dst=sgpr(sSkExtraIters), src0=sgpr(sSkExtraIters), src1=sgpr(sTmp), comment="skTiles * ItersPerTile - SKItersPerWG * skGrid"))

        return module

    def skAssignItersGlobal(self, writer, kernel, module, sIdx, sIpw, sSkExtraIters, sIter):
        """Historical mapping: first skExtraIters WGs get SKItersPerWG+1."""
        module.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr(sIdx), src1=sgpr(sIpw),
                           comment="StreamK starting iteration (case: after extra iters)"))
        module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(sSkExtraIters),
                           comment="Add extra iters"))
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"), src1=sgpr(sIpw),
                           comment="StreamK ending iteration (case: after extra iters)"))
        g = skKGranularity(kernel)
        module.add(SAddU32(dst=sgpr(sIter+1), src0=sgpr(sIpw), src1=g, comment="Spread out extra iterations"))
        module.add(SMulI32(dst=sgpr(sIter), src0=sgpr(sIdx), src1=sgpr(sIter+1),
                           comment="StreamK starting iteration (case: before extra iters)"))
        module.add(SAddU32(dst=sgpr(sIter+1), src0=sgpr(sIter), src1=sgpr(sIter+1),
                           comment="StreamK ending iteration (case: before extra iters)"))
        # sSkExtraIters has already been consumed as an iteration count above, so
        # it can be reduced in place to the workgroup count the compare wants.
        sExtraWgs = skExtraWgCount(module, kernel, sSkExtraIters, sSkExtraIters,
                                   "extra epochs = leftover iters / granularity")
        module.add(SCmpLtU32(src0=sgpr(sIdx), src1=sgpr(sExtraWgs),
                             comment="Check if lane gets an extra iteration"))
        module.add(SCSelectB32(dst=sgpr("PersistentIteration"), src0=sgpr(sIter), src1=sgpr("PersistentIteration"),
                               comment="Set start iter"))
        module.add(SCSelectB32(dst=sgpr("PersistentIterationEnd"), src0=sgpr(sIter+1), src1=sgpr("PersistentIterationEnd"),
                               comment="Set end iter"))

    def skAssignItersPerTile(self, writer, kernel, module, sIter, sF, skConstsInVgprs):
        """Per-tile extra-iters when skGrid % skTiles == 0.

        F is already in sIter from the skAssignIters gate (skGrid/skTiles) and is
        parked in sF (aliases sSkExtraIters, unused on this path). Uses only the
        caller sIter pair as scratch — no extra SGPR checkout.

        F = skGrid/skTiles, q = w/F, s = w%F, I = paddedItersPerTile, W = SKItersPerWG:
          start = q*I + s*W + min(s, I%F)
          end   = start + W + (s < I%F ? 1 : 0)
        Host still packs the global extraIters leftover; only the distribution changes.
        When I%F == 0 this matches the E==0 global mapping.

        I is the PADDED iteration count: the flat space is measured in tiles
        rounded up to a whole scale epoch so that every q*I is epoch-aligned
        (see skPaddedItersPerTile). That costs one temp SGPR, and only on a
        kernel that has scale reuse at all.
        """
        # sIter currently holds F; park it before reusing the pair for q/s.
        module.add(SMovB32(dst=sgpr(sF), src=sgpr(sIter), comment="F = skGrid / skTiles"))

        # Park W in PersistentIterationEnd on gfx1250 so SKItersPerWG does not stay live
        # across the later ItersPerTile checkout (named SGPR on other archs).
        if skConstsInVgprs:
            sIpw = writer.acquirePersistentConstSgpr(kernel, "SKItersPerWG")
            module.add(VReadfirstlaneB32(dst=sgpr(sIpw), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
            module.add(SMovB32(dst=sgpr("PersistentIterationEnd"), src=sgpr(sIpw), comment="park W"))
            writer.releasePersistentConstSgpr(sIpw)
            sW = "PersistentIterationEnd"
        else:
            sW = "SKItersPerWG"

        sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
        tmpVgpr = writer.vgprPool.checkOut(2, "skPerTileDiv")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        module.add(scalarUInt32DivideAndRemainder(
            qReg=sIter, dReg=sIdx, divReg=sF, rReg=sIter+1,
            tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
            comment="q = w/F, s = w%F"))
        writer.vgprPool.checkIn(tmpVgpr)
        writer.releasePersistentConstSgpr(sIdx)

        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        # start = q*I + s*W + min(s, remI)
        with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sP:
            module.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr(sIter), src1=sgpr(sP), comment="q * ItersPerTile"))
            module.add(SMulI32(dst=sgpr(sIter), src0=sgpr(sIter+1), src1=sgpr(sW), comment="s * SKItersPerWG"))
            module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(sIter),
                               comment="q*I + s*W"))
            # remI = I - F*W  (== I%F when W == floor(I/F)); reuse sIter
            module.add(SMulI32(dst=sgpr(sIter), src0=sgpr(sF), src1=sgpr(sW), comment="F * SKItersPerWG"))
            module.add(SSubU32(dst=sgpr(sIter), src0=sgpr(sP), src1=sgpr(sIter),
                               comment="remI = ItersPerTile - F*SKItersPerWG"))
        writer.releasePersistentConstSgpr(sIpt)
        # remI is a whole number of epochs because W is, so the leftover is
        # handed out an epoch at a time: min(s, remI/g) epochs, g iterations each.
        g = skKGranularity(kernel)
        skExtraWgCount(module, kernel, sIter, sIter, "remI in epochs")
        module.add(SMinU32(dst=sgpr(sF), src0=sgpr(sIter+1), src1=sgpr(sIter), comment="min(s, remI)"))
        if g > 1:
            module.add(SLShiftLeftB32(dst=sgpr(sF), src=sgpr(sF), shiftHex=log2(g),
                                      comment="extra epochs -> iterations"))
        module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(sF),
                           comment="start = q*I + s*W + min(s, remI)"))
        # end = start + W + (s < remI ? g : 0)
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"), src1=sgpr(sW),
                           comment="start + SKItersPerWG"))
        module.add(SCmpLtU32(src0=sgpr(sIter+1), src1=sgpr(sIter), comment="s < remI?"))
        module.add(SCSelectB32(dst=sgpr(sF), src0=g, src1=0, comment="extra iter within tile"))
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(sF),
                           comment="end = start + W + (s < remI)"))

    def skAssignIters(self, writer, kernel, module, sSkExtraIters, sIter, skConstsInVgprs):
        """Choose per-tile or global extra-iters mapping.

        Divergence site 1 of 3. When USO is on AND skTiles != 0 AND
        skGrid % skTiles == 0, distribute extras within each tile; otherwise
        keep the historical global first-E mapping. USO off must reproduce that
        global mapping exactly, so the USO test is outermost: a USO-off run reads
        neither skTiles nor skGrid and never executes the gate divide.

        Runs once per tile transition, never per K-iteration.

        Gate divide reuses the caller sIter pair (F, rem) instead of checking
        out extra SGPRs. sIdx / SKItersPerWG are acquired per path so they do
        not overlap the gate's skTiles/skGrid temps.
        """
        perTileLabel = Label(writer.labels.getNameInc("SK_PerTileExtraIters"), "")
        globalLabel = Label(writer.labels.getNameInc("SK_GlobalExtraIters"), "")
        doneLabel = Label(writer.labels.getNameInc("SK_AssignItersDone"), "")

        self.emitUsoBranchToGlobal(writer, kernel, module, globalLabel.getLabelName(),
                                   "USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global first-E mapping")

        sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        sGrid = writer.acquirePersistentConstSgpr(kernel, "skGrid")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sGrid), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
        noTilesLabel = Label(writer.labels.getNameInc("SK_AssignNoTiles"), "")
        module.add(SCmpEQU32(src0=sgpr(sSkt), src1=0, comment="skTiles == 0?"))
        module.add(SCBranchSCC1(labelName=noTilesLabel.getLabelName(), comment="no SK tiles -> global mapping"))
        tmpVgpr = writer.vgprPool.checkOut(2, "skGridModSkTilesVgpr")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        # F -> sIter, rem -> sIter+1 (already-live scratch; no extra SGPR checkout)
        module.add(scalarUInt32DivideAndRemainder(
            qReg=sIter, dReg=sGrid, divReg=sSkt, rReg=sIter+1,
            tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
            comment="F = skGrid / skTiles, rem = skGrid % skTiles"))
        writer.vgprPool.checkIn(tmpVgpr)
        writer.releasePersistentConstSgpr(sSkt)
        writer.releasePersistentConstSgpr(sGrid)
        module.add(SCmpEQU32(src0=sgpr(sIter+1), src1=0, comment="skGrid % skTiles == 0?"))
        module.add(SCBranchSCC1(labelName=perTileLabel.getLabelName(), comment="all-partial -> per-tile extras"))
        module.add(SBranch(labelName=globalLabel.getLabelName(), comment="ragged -> global mapping"))
        module.add(noTilesLabel)
        module.add(globalLabel)
        # Restore the historical mapping's register shape: W lives in sIter on
        # gfx1250 (sIter is scratch after the gate) so SKItersPerWG needs no extra checkout.
        sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sIter), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
            sIpw = sIter
        else:
            sIpw = "SKItersPerWG"
        self.skAssignItersGlobal(writer, kernel, module, sIdx, sIpw, sSkExtraIters, sIter)
        writer.releasePersistentConstSgpr(sIdx)
        module.add(SBranch(labelName=doneLabel.getLabelName(), comment="skip per-tile path"))
        module.add(perTileLabel)
        self.skAssignItersPerTile(writer, kernel, module, sIter, sSkExtraIters, skConstsInVgprs)
        module.add(doneLabel)

    def skPeerChunkSize(self, writer, kernel, module, sCtaIdx, sSkExtraIters, sIterCount, skConstsInVgprs):
        """sIterCount = iterations owned by workgroup sCtaIdx under the active mapping.

        No extra SGPR checkout. Gate remainder and per-tile F/s/remI reuse
        sIterCount / sSkExtraIters (never overwrite named kernarg SGPRs).
        W is acquired per path. chunk = W + (s < remI) uses SCSelect of 0/1
        then add, so s_add_u32's SCC-carry cannot clobber the compare.
        """
        perTileLabel = Label(writer.labels.getNameInc("SK_PeerPerTile"), "")
        globalLabel = Label(writer.labels.getNameInc("SK_PeerGlobal"), "")
        doneLabel = Label(writer.labels.getNameInc("SK_PeerDone"), "")

        # Divergence site 2 of 3, and the only one inside a runtime loop: it runs
        # once per peer of the fixup loop. Not hoisted out: the only way to hoist
        # is to duplicate the loop, whose body is the whole store path, an I-cache
        # cost far larger than the test.
        self.emitUsoBranchToGlobal(writer, kernel, module, globalLabel.getLabelName(),
                                   "USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global peer size")

        sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        sGrid = writer.acquirePersistentConstSgpr(kernel, "skGrid")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sGrid), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
        noTilesLabel = Label(writer.labels.getNameInc("SK_PeerNoTiles"), "")
        module.add(SCmpEQU32(src0=sgpr(sSkt), src1=0, comment="skTiles == 0?"))
        module.add(SCBranchSCC1(labelName=noTilesLabel.getLabelName(), comment="global peer size"))
        tmpVgpr = writer.vgprPool.checkOut(2, "peerDiv")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        # Remainder into sIterCount (temp). Quotient is discarded.
        module.add(scalarUInt32DivideAndRemainder(
            qReg=sIterCount, dReg=sGrid, divReg=sSkt, rReg=sIterCount,
            tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
            comment="skGrid % skTiles"))
        writer.vgprPool.checkIn(tmpVgpr)
        writer.releasePersistentConstSgpr(sSkt)
        writer.releasePersistentConstSgpr(sGrid)
        # The global (USO-off) arm is emitted LAST so it falls through to
        # doneLabel: a USO-off peer then pays one taken branch here instead of
        # two, per peer iteration of the fixup loop.
        module.add(SCmpEQU32(src0=sgpr(sIterCount), src1=0, comment="skGrid % skTiles == 0?"))
        module.add(SCBranchSCC0(labelName=globalLabel.getLabelName(), comment="ragged -> global peer"))
        module.add(perTileLabel)
        # Recompute F (gate remainder overwrote sIterCount). Named consts on
        # non-gfx1250; temps on gfx1250, released before W/I are acquired.
        sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        sGrid = writer.acquirePersistentConstSgpr(kernel, "skGrid")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sGrid), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
        tmpVgpr = writer.vgprPool.checkOut(2, "peerDiv")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        module.add(scalarUInt32DivideAndRemainder(
            qReg=sIterCount, dReg=sGrid, divReg=sSkt, rReg=sIterCount,
            tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False,
            comment="F = skGrid / skTiles"))
        writer.releasePersistentConstSgpr(sSkt)
        writer.releasePersistentConstSgpr(sGrid)
        module.add(SMovB32(dst=sgpr(sSkExtraIters), src=sgpr(sIterCount), comment="F = skGrid / skTiles"))
        sIpw = writer.acquirePersistentConstSgpr(kernel, "SKItersPerWG")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpw), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
        # s = cta % F; remainder overwrites quotient in sIterCount
        module.add(scalarUInt32DivideAndRemainder(
            qReg=sIterCount, dReg=sCtaIdx, divReg=sSkExtraIters, rReg=sIterCount,
            tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
            comment="s = cta % F"))
        writer.vgprPool.checkIn(tmpVgpr)
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        # remI = I - F*W into sSkExtraIters (temp). Do not write named ItersPerTile.
        module.add(SMulI32(dst=sgpr(sSkExtraIters), src0=sgpr(sSkExtraIters), src1=sgpr(sIpw),
                           comment="F * SKItersPerWG"))
        with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sP:
            module.add(SSubU32(dst=sgpr(sSkExtraIters), src0=sgpr(sP), src1=sgpr(sSkExtraIters),
                               comment="remI = ItersPerTile - F*W"))
        writer.releasePersistentConstSgpr(sIpt)
        # Must mirror skAssignItersPerTile exactly: leftover handed out in epochs.
        g = skKGranularity(kernel)
        skExtraWgCount(module, kernel, sSkExtraIters, sSkExtraIters, "remI in epochs")
        module.add(SCmpLtU32(src0=sgpr(sIterCount), src1=sgpr(sSkExtraIters), comment="s < remI?"))
        module.add(SCSelectB32(dst=sgpr(sIterCount), src0=g, src1=0, comment="extra iter within tile"))
        module.add(SAddU32(dst=sgpr(sIterCount), src0=sgpr(sIpw), src1=sgpr(sIterCount),
                           comment="chunk = W + (s < remI)"))
        writer.releasePersistentConstSgpr(sIpw)
        module.add(SBranch(labelName=doneLabel.getLabelName(), comment="skip global peer"))
        # Global (historical) peer size. Reached only by branch -- from the USO
        # test, from skTiles == 0, or from a ragged grid -- so the per-tile arm's
        # writes to sIterCount / sSkExtraIters never reach it.
        module.add(noTilesLabel)
        module.add(globalLabel)
        sIpw = writer.acquirePersistentConstSgpr(kernel, "SKItersPerWG")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpw), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
        # Must mirror skAssignItersGlobal exactly: one extra epoch, not one iter.
        module.add(SAddU32(dst=sgpr(sIterCount), src0=sgpr(sIpw),
                           src1=skKGranularity(kernel), comment="Add extra iter"))
        sExtraWgs = skExtraWgCount(module, kernel, sSkExtraIters, sSkExtraIters,
                                   "extra epochs = leftover iters / granularity")
        module.add(SCmpLtU32(src0=sgpr(sCtaIdx), src1=sgpr(sExtraWgs),
                             comment="Check if next WG had an extra iteration"))
        module.add(SCSelectB32(dst=sgpr(sIterCount), src0=sgpr(sIterCount), src1=sgpr(sIpw),
                               comment="Select correct number of iterations for next WG"))
        writer.releasePersistentConstSgpr(sIpw)
        module.add(doneLabel)

    @abc.abstractmethod
    def computeLoadSrd(self, writer, kernel, tP, sTmp):
        pass

    def computeLoadSrdCommon(self, writer, kernel, tP, sTmp):
        module = Module("StreamK Common computeLoadSrd")

        # DP-only: StreamKLocalStart == 0, so the partial-tile start offset is 0
        # and the load SRD is unchanged (no StreamKLocalStart SGPR to read).

        tileStart = sTmp + 2
        tc = tP["tensorChar"]
        depthU = self._depthUForTc(kernel, tc)
        # StreamK partial tile - offset to tile start index
        module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr("StreamKLocalStart"),
                           src1=depthU * self._preShuffleRows(kernel, tc),
                           comment="StreamK tile start offset"))
        strideL = self._summationStride(writer, kernel, tc)
        module.add(writer.s_mul_u64_u32(sgpr(sTmp), sgpr(sTmp+1), sgpr(sTmp), strideL, comment="StreamK tile start offset"))
        # Overflow check removed
        # if kernel["CheckDimOverflow"] >=2:
        #     kStr += self.assert_eq(sgpr(sTmp+1),0)
        module.add(SAddU32(dst=sgpr(tileStart+0), src0=sgpr(tileStart+0), src1=sgpr(sTmp+0), comment="accum GsuOffset term to tilestart"))
        module.add(SAddCU32(dst=sgpr(tileStart+1), src0=sgpr(tileStart+1), src1=sgpr(sTmp+1), comment="accum GsuOffset term to tilestart"))

        # The offset just folded into tileStart advances the SRD base, so the
        # dual-period scale windows must shrink by the same amount, or
        # base+num_records no longer ends at the scale allocation. computeLoadSrd
        # sizes them as (numLine+1)*span measured from the *tile* start, so for a
        # work item that begins mid-tile the window hangs over the end by exactly
        # this offset. MXSB's allocation is small enough to end on a mapping
        # boundary, so the first prefetch then reads unmapped memory and faults.
        # emitScaleGRPtrUpdate already maintains this invariant for the per-epoch
        # advances; this is the pre-loop advance it cannot see. A and B are left
        # alone: their Srd+2 is a tile-boundary window with its own slack, and
        # shrinking it clips legitimate top-group reads.
        if kernel.get("_DualPeriodMXFP8") and tc in ("MXSA", "MXSB"):
            module.add(SSubU32(dst=sgpr("Srd%s+2"%tc), src0=sgpr("Srd%s+2"%tc), src1=sgpr(sTmp+0),
                               comment="shrink num_records by the SK K-start base advance"))

        return module

    @abc.abstractmethod
    def computeStoreSrdStart(self, writer, kernel):
        pass

    def computeStoreSrdStartCommon(self, writer, kernel):
        module = Module("StreamK Common computeStoreSrdStart")
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)

        # Check for parallel reduction
        # Paralell reduction stores to SrdD in split format, fixup happens in post kernel
        skSplitSrd = Label("SK_SplitSrd", "")
        # Dynamic parallel reduction: always split, SkPartialIdx set per work
        # item (selectDynamicParallelSlot).
        dynamicParallel = self.usesDynamicParallel(writer, kernel)
        if dynamicParallel:
            skParallelSrd = Label(writer.labels.getNameInc("SK_ParallelSrd"), "")
            self.emitDynamicParallelBranch(writer, kernel, module, skParallelSrd,
                                           "dynamic parallel reduction: per-part output buffer")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        module.add(SCBranchSCC0(labelName=skSplitSrd.getLabelName(), comment="Skip this block if using single-kernel stream-k fixup"))
        # Alpha/Beta will be applied in post kernel if necessary
        # module.add(SMovB32(dst=sgpr("Alpha"), src=1.0, comment="For parallel reduction, alpha applied in post kernel"))
        # module.add(SMovB32(dst=sgpr("Beta"), src=0.0, comment="For parallel reduction, beta applied in post kernel"))

        indices = list(range(0, kernel["ProblemType"]["NumIndicesC"]))
        numDim = len(indices)

        sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
        module.add(SCmpEQU32(src0=sgpr(sSkt), src1=1, comment="split == 1 ?"))
        writer.releasePersistentConstSgpr(sSkt)
        module.add(SCBranchSCC1(labelName=skSplitSrd.getLabelName(), comment="branch if split == 1"))
        if dynamicParallel:
            module.add(skParallelSrd)
        # Parallel reduction: adjust output buffer address to per split buffer
        # One aligned pair and two single registers. When one block of 4 misses the SGPR limit
        # while free slots remain lower in the pool, each takes its own slot.
        if writer.tmpSgprFits(4, alignment=1):
            tmpSgprCtx = writer.allocTmpSgpr(4, alignment=1, tag="computeStoreSrdStartCommon_tmpSgprInfo")
        else:
            tmpSgprCtx = writer.allocTmpSgprList(nums=[2, 1, 1], tag="computeStoreSrdStartCommon_tmpSgprInfo")
        with tmpSgprCtx as tmpSgprInfo:
            if isinstance(tmpSgprInfo, list):
                tmpSgprX2  = tmpSgprInfo[0].idx
                tmpSgpr0   = tmpSgprInfo[0].idx
                tmpSgpr1   = tmpSgprInfo[0].idx+1
                tmpSgpr2   = tmpSgprInfo[1].idx
                tmpSgpr3   = tmpSgprInfo[2].idx
            elif tmpSgprInfo.idx % 2 == 0:
                tmpSgprX2  = tmpSgprInfo.idx+0
                tmpSgpr0   = tmpSgprInfo.idx+0
                tmpSgpr1   = tmpSgprInfo.idx+1
                tmpSgpr2   = tmpSgprInfo.idx+2
                tmpSgpr3   = tmpSgprInfo.idx+3
            else:
                tmpSgprX2  = tmpSgprInfo.idx+1
                tmpSgpr0   = tmpSgprInfo.idx+1
                tmpSgpr1   = tmpSgprInfo.idx+2
                tmpSgpr2   = tmpSgprInfo.idx+0
                tmpSgpr3   = tmpSgprInfo.idx+3
            module.addComment("Split Output Buffer offset: Free0 + (Free1-1)*StrideC1J + (Free2-1)*StrideCK * SplitIdx * bpe%s")
            # PartialIdx was saved in sgprBeta for re-use
            module.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmpSgpr0), sgpr(tmpSgpr1), sgpr("SizesFree+0"), sgpr("SkPartialIdx"), comment="Free0"))
            for i in range(1, numDim):
                module.add(SSubU32(dst=sgpr(tmpSgpr2), src0=sgpr("SizesFree+%u"%i), src1=1, comment="Free%u" % i))
                module.add(SMulI32(dst=sgpr(tmpSgpr2), src0=sgpr(tmpSgpr2), src1=sgpr("SkPartialIdx"), comment="Free%u" % i))
                module.addModuleAsFlatItems(writer.s_mul_u64_u32(sgpr(tmpSgpr2), sgpr(tmpSgpr3), sgpr(tmpSgpr2), sgpr("StrideC%s"%writer.states.indexChars[i]), comment="Free%u" % i))
                module.add(SAddU32(dst=sgpr(tmpSgpr0), src0=sgpr(tmpSgpr0), src1=sgpr(tmpSgpr2), comment="Free%u" % i))
                module.add(SAddCU32(dst=sgpr(tmpSgpr1), src0=sgpr(tmpSgpr1), src1=sgpr(tmpSgpr3), comment="Free%u" % i))
            module.add(SLShiftLeftB64(dst=sgpr(tmpSgprX2,2), src=sgpr(tmpSgprX2,2), shiftHex=log2(writer.states.bpeCinternal), comment="scale by bpe"))
            module.add(SAddU32(dst=sgpr("SrdD+0"), src0=sgpr("SrdD+0"), src1=sgpr(tmpSgprX2), comment="add lo GSU offset to SRD"))
            module.add(SAddCU32(dst=sgpr("SrdD+1"), src0=sgpr("SrdD+1"), src1=sgpr(tmpSgpr1), comment="add hi GSU offset to SRD"))

        module.add(skSplitSrd)

        return module

    @abc.abstractmethod
    def graAddresses(self, writer, kernel, tP, vTmp):
        pass

    def graAddressesCommon(self, writer, kernel, tP, vTmp):
        module = Module("StreamK Common graAddresses")

        tc = tP["tensorChar"]
        # DP-only: StreamKLocalStart == 0, so there is no partial-tile start
        # offset; the global-read address is just Address{tc} (no StreamKLocalStart
        # SGPR to read).

        depthU = self._depthUForTc(kernel, tc)
        # StreamK partial tile - offset to tile start index
        tmpOffset = writer.sgprPool.checkOut(2, "skStartOffset")
        module.add(SMulI32(dst=sgpr(tmpOffset), src0=sgpr("StreamKLocalStart"),
                           src1=int(depthU * tP["bpe"]) * self._preShuffleRows(kernel, tc),
                           comment="StreamK tile start offset"))
        strideL = self._summationStride(writer, kernel, tc)
        module.add(writer.s_mul_u64_u32(sgpr(tmpOffset), sgpr(tmpOffset+1), sgpr(tmpOffset), strideL, comment="StreamK tile start offset"))
        # Overflow check removed
        # if kernel["CheckDimOverflow"] >=2:
        #     kStr += self.assert_eq(sgpr(tmpOffset+1),0)
        module.add(SAddU32(dst=sgpr(tmpOffset+0), src0=sgpr(tmpOffset+0), src1=sgpr("Address%s+0" % tc), comment="accum skOffset term to tilestart"))
        module.add(SAddCU32(dst=sgpr(tmpOffset+1), src0=sgpr(tmpOffset+1), src1=sgpr("Address%s+1" % tc), comment="accum skOffset term to tilestart"))
        module.add(VMovB32(dst=vgpr(vTmp+0), src=sgpr(tmpOffset+0)))
        module.add(VMovB32(dst=vgpr(vTmp+1), src=sgpr(tmpOffset+1)))
        writer.sgprPool.checkIn(tmpOffset)

        return module

    @abc.abstractmethod
    def declareStaggerParms(self, writer, kernel):
        pass

    def declareStaggerParmsCommon(self, writer, kernel):
        module = Module("StreamK Common declareStaggerParms")

        # DP-only: tiles are always full (StreamKLocalStart == 0 and
        # StreamKLocalEnd == ItersPerTile), so neither partial-tile stagger
        # override fires. Nothing to do (no StreamKLocalStart/End SGPRs to read).

        # Set stagger=0 for partial tiles to avoid using stagger larger than workload
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if writer.isPersistentConstantsToVgprEnabled(kernel):
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        module.add(SCmpGtU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
        module.add(SCMovB32(dst=sgpr("StaggerUIter"), src=0, comment="set stagger=0 for partial tiles"))
        module.add(SCmpLtU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(sIpt), comment="does wg finish tile?"))
        module.add(SCMovB32(dst=sgpr("StaggerUIter"), src=0, comment="set stagger=0 for partial tiles"))
        writer.releasePersistentConstSgpr(sIpt)

        return module

    @abc.abstractmethod
    def tailLoopNumIter(self, writer, kernel, loopCounter):
        pass

    def tailLoopNumIterCommon(self, writer, kernel, loopCounter):
        module = Module("StreamK Common tailLoopNumIter")

        # DP-only: every WG processes the final iteration of its tile
        # (StreamKLocalEnd == ItersPerTile), so the "skip tail loop" adjustment
        # never fires. Nothing to do (no StreamKLocalEnd SGPR to read).

        # skip tail loop if StreamK WG not processing final iteration
        # Check if tile finished
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if writer.isPersistentConstantsToVgprEnabled(kernel):
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        module.add(SCmpLtU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(sIpt), comment="Check if WG processes final iteration of tile"))
        writer.releasePersistentConstSgpr(sIpt)
        module.add(SCMovB32(dst=loopCounter, src=0, comment="This WG not completing tile"))

        return module

    @abc.abstractmethod
    def calculateLoopNumIter(self, writer, kernel, loopCounterName, loopIdx, tmpSgprInfo):
        pass

    def calculateLoopNumIterCommon(self, writer, kernel, loopCounterName, loopIdx, tmpSgprInfo):
        module = Module("StreamK Common calculateLoopNumIter")

        # Use StreamK params for loop count. DP-only: StreamKLocalStart == 0 and
        # StreamKLocalEnd == ItersPerTile, so the loop count is exactly
        # ItersPerTile (no StreamKLocalStart/End SGPRs to read).
        module.add(SSubU32(dst=sgpr(loopCounterName), src0=sgpr("StreamKLocalEnd"), src1=sgpr("StreamKLocalStart"), comment="StreamK loop counter = localEnd - localStart"))
        if isStreamKSpatialCluster(kernel):
            module.add(SCmpEQU32(src0=sgpr("SizesSum+%u" % writer.states.unrollIdx), src1=0, comment="Empty summation"))
            module.add(SCSelectB32(dst=sgpr(loopCounterName), src0=0, src1=sgpr(loopCounterName), comment="K=0 stores without compute"))
        # Input-bias gradients reduce raw A/B even when GEMM alpha is zero.
        if not self.hasInputBiasPartials(kernel):
            # Short circuit if alpha==0 (set loopCounter to 0 to skip main loop)
            alphaLabel2 = Label(writer.labels.getNameInc("SKAlphaCheck"), "")
            module.add(BranchIfNotZero("Alpha", kernel["ProblemType"]["ComputeDataType"].toEnum(), alphaLabel2))
            module.add(SMovB32(dst=sgpr(loopCounterName), src=0, comment="Skip iterations"))
            module.add(alphaLabel2)

        # TailFolding: the partial last k-tile runs in the unroll loop, so the count stays LocalEnd - LocalStart
        # (the host's ItersPerTile is ceil(K/DepthU)); keep the tail adjust's clamp for an empty work unit
        if kernel.get("_TailFolding", False) and not kernel["ReuseAcrossPersistent"]:
            module.add(SMaxI32(dst=sgpr(loopCounterName), src0=sgpr(loopCounterName), src1=0, comment="TailFolding: an empty work unit runs no iteration"))

        # Adjust loop count for tail loop
        if not kernel["NoTailLoop"]:
            tmpSgpr = tmpSgprInfo.idx
            unrollIdx = writer.states.unrollIdx
            loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][unrollIdx]]

            assert kernel["DepthU"] % 2 == 0 # Assuming DepthU is power of 2, if odd DepthU were supported this divide would need 2 more temp registers for divide
            maxUnit = writer.states.tailloopInNllmaxUnit
            # tailloopInNll + maxUnit == 1 case, tailloopInNll is always used and no need to adjust loopCounter
            if not (writer.states.tailloopInNll and maxUnit == 1):
                if ((kernel["DepthU"] & (kernel["DepthU"] - 1)) == 0):
                    module.add(scalarStaticDivideAndRemainder(qReg=tmpSgpr, rReg=tmpSgpr+1, dReg=("SizesSum+%u" % unrollIdx), divisor=kernel["DepthU"], tmpSgprRes=None, doRemainder=2))
                else:
                    with writer.allocTmpSgpr(4, tag="calculateLoopNumIterCommon_tmpSgpr1") as tmpSgpr1:
                        module.add(scalarStaticDivideAndRemainder(qReg=tmpSgpr, rReg=tmpSgpr+1, dReg=("SizesSum+%u" % unrollIdx), divisor=kernel["DepthU"], tmpSgprRes=tmpSgpr1, doRemainder=2))
                module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="numIter%s == 0"%loopChar ))
                module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=0, src1=1, comment="check if size uses tail loop"))
                # DP-only: StreamKLocalEnd == ItersPerTile always, so this WG
                # always processes the tile's final iteration; keep the size-based
                # tail-loop decision unchanged (no StreamKLocalEnd SGPR to read).
                sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
                if writer.isPersistentConstantsToVgprEnabled(kernel):
                    module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
                module.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(sIpt), comment="Check if WG processes final iteration of tile"))
                writer.releasePersistentConstSgpr(sIpt)
                module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=0, comment="this WG runs tail loop"))

                if writer.states.tailloopInNll and maxUnit > 1:
                    # tailloopInNll + maxUnit > 1 case, we need to check if SizesSum is multiple of maxUnit at runtime.
                    # if SizesSum is not multiple of maxUnit, we do not use tailloopInNll and need to decrement loopCounter for StreamK
                    # if SizesSum is multiple of maxUnit, we  use tailloopInNll and need to increment loopCounter by 1.
                    # With considering both increment and decrement, we do not need to adjust loopCounter.
                    module.add(SAndB32(dst=sgpr(tmpSgpr+2), src0=sgpr("SizesSum+%u" % unrollIdx), src1=maxUnit-1, \
                                       comment="if summation is not multiple of %u, skip tailloopInNll"%maxUnit))
                    module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=0, comment="do not decrement in tailloopInNll case"))

                module.add(SSubU32(dst=sgpr(loopCounterName), src0=sgpr(loopCounterName), src1=sgpr(tmpSgpr), comment="Adjust loop counter for tail loop"))
                module.add(SMaxI32(dst=sgpr(loopCounterName), src0=sgpr(loopCounterName), src1=0, comment="Avoid setting negative value to loopCounter"))

        return module

    @abc.abstractmethod
    def storeBranches(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        pass

    def storeBranchesCommon(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        module = Module("StreamK Common storeBranches")

        # No branches when no StreamK partial/fixup path can be reached.
        if kernel["StreamKAtomic"] or isPersistentDataParallel(kernel):
            return module

        memOrder = Component.StreamKMemoryOrdering.find(writer)
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)
        skStoreLabel = Label(label=writer.labels.getNameInc("SK_Store"), comment="")

        if kernel["StreamKFixupTreeReduction"] == 1:
            skFixupTreeLabel = Label(label=writer.labels.getNameInc("SK_Fixup_Tree"), comment="")
            skFixupTreeLoopStart = Label(label=writer.labels.getNameInc("SK_Fixup_TreeLoop_Start"), comment="")
            skFixupWaitForFlag = Label(label=writer.labels.getNameInc("SK_Fixup_Wait_Flag"), comment="")
            endFixupLoop = Label(label=writer.labels.getNameInc("endFixupLoop"), comment="")
            skFixupCalcPartialIdx = Label(label=writer.labels.getNameInc("SK_Fixup_CalcPartialIdx"), comment="")

            # sIter = writer.sgprPool.checkOut(2, "SKIter")
            sPartialIdx = writer.sgprPool.checkOut(1, "SK_Fixup_Partial_idx")

            sSkExtraIters = writer.sgprPool.checkOut(1, "extraIters")
            tmpSgpr = writer.sgprPool.checkOut(1, tag="StreamKCommon_storeBranches_tmpSgpr")
            module.add(self.skExtraIters(writer, kernel, sSkExtraIters, tmpSgpr))
            writer.sgprPool.checkIn(tmpSgpr)

            # Skip to global write if WG started and finished tile
            module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
            module.add(SCBranchSCC0(labelName=skFixupTreeLabel.getLabelName(), comment="If we didn't start the tile, always to SK Tree fixup"))
            sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
            if skConstsInVgprs:
                module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
            module.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(sIpt), comment="does wg finish tile?"))
            writer.releasePersistentConstSgpr(sIpt)
            module.add(SCBranchSCC1(labelName=skStoreLabel.getLabelName(), comment="Branch if started and finished tile, go to regular store code"))

            # Start Tree Fixup
            module.add(skFixupTreeLabel)

            # partialIdx / coop-group start. Divergence site 3 of 3. When USO is
            # on and skGrid % skTiles == 0 the WGs of each tile are contiguous,
            # so partialIdx = PersistentWorkGroupIndex % F and coopEnd = PersistentWorkGroupIndex - partialIdx + F.
            # Otherwise reverse-engineer under the historical global first-E mapping.
            sCoopEnd = writer.sgprPool.checkOut(1, "SK_CoopEnd")
            # sCoopEnd is pre-zeroed unconditionally and only the per-tile arm
            # below writes it, so the past-tile termination check further down
            # needs no USO test of its own: its SCmpEQU32(sCoopEnd, 0) routes to
            # SK_Fixup_PastTileGlobal whenever this site took the global arm.
            # Removing this pre-zero silently desyncs the two.
            module.add(SMovB32(dst=sgpr(sCoopEnd), src=0, comment="0 => use global past-tile check"))

            tmpVgpr = writer.vgprPool.checkOutAligned(4, 2, tag="StreamKCommon_storeBranches_tmpVgpr")
            tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=4)
            tmpSgpr = writer.sgprPool.checkOut(3, tag="StreamKCommon_storeBranches_tmpSgpr2")

            perTilePartialLabel = Label(writer.labels.getNameInc("SK_Fixup_PerTilePartial"), "")
            globalPartialLabel = Label(writer.labels.getNameInc("SK_Fixup_GlobalPartial"), "")
            partialDoneLabel = Label(writer.labels.getNameInc("SK_Fixup_PartialDone"), "")

            # USO test outermost, exactly as in skAssignIters / skPeerChunkSize:
            # the mapping used here MUST match the one used for the iteration
            # assignment, or the fixup reads the wrong partials.
            self.emitUsoBranchToGlobal(writer, kernel, module, globalPartialLabel.getLabelName(),
                                       "USO on? (bit 29 of MagicShiftItersPerTile); off -> historical global partialIdx (leaves coopEnd == 0)")

            sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
            sGrid = writer.acquirePersistentConstSgpr(kernel, "skGrid")
            if skConstsInVgprs:
                module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
                module.add(VReadfirstlaneB32(dst=sgpr(sGrid), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
            module.add(SCmpEQU32(src0=sgpr(sSkt), src1=0, comment="skTiles == 0?"))
            noTilesPartial = Label(writer.labels.getNameInc("SK_Fixup_NoTilesPartial"), "")
            module.add(SCBranchSCC1(labelName=noTilesPartial.getLabelName(), comment="global partialIdx path"))
            module.add(scalarUInt32DivideAndRemainder(
                qReg=tmpSgpr, dReg=sGrid, divReg=sSkt, rReg=tmpSgpr+1,
                tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
                comment="F = skGrid/skTiles, rem = skGrid%skTiles"))
            writer.releasePersistentConstSgpr(sSkt)
            writer.releasePersistentConstSgpr(sGrid)
            module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="skGrid % skTiles == 0?"))
            module.add(SCBranchSCC1(labelName=perTilePartialLabel.getLabelName(), comment="per-tile partialIdx"))
            module.add(SBranch(labelName=globalPartialLabel.getLabelName(), comment="ragged -> global partialIdx"))
            module.add(noTilesPartial)
            module.add(SBranch(labelName=globalPartialLabel.getLabelName(), comment="no tiles -> global partialIdx"))

            module.add(perTilePartialLabel)
            # F in tmpSgpr+0; partialIdx = PersistentWorkGroupIndex % F; coopEnd = PersistentWorkGroupIndex - partialIdx + F
            sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
            if skConstsInVgprs:
                module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
            module.add(scalarUInt32DivideAndRemainder(
                qReg=tmpSgpr+1, dReg=sIdx, divReg=tmpSgpr, rReg=sPartialIdx,
                tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
                comment="partialIdx = PersistentWorkGroupIndex % F"))
            module.add(SSubU32(dst=sgpr(sCoopEnd), src0=sgpr(sIdx), src1=sgpr(sPartialIdx),
                               comment="coopStart = PersistentWorkGroupIndex - partialIdx"))
            module.add(SAddU32(dst=sgpr(sCoopEnd), src0=sgpr(sCoopEnd), src1=sgpr(tmpSgpr),
                               comment="coopEnd = coopStart + F"))
            writer.releasePersistentConstSgpr(sIdx)
            module.add(SBranch(labelName=partialDoneLabel.getLabelName(), comment="skip global partialIdx"))

            module.add(globalPartialLabel)
            # Compute dpSectionSize = (totalTiles - skTiles) * ItersPerTile
            sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
            sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
            sIpw = writer.acquirePersistentConstSgpr(kernel, "SKItersPerWG")
            if skConstsInVgprs:
                module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
                module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
                module.add(VReadfirstlaneB32(dst=sgpr(sIpw), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
            module.add(self.computeTotalTiles(writer, kernel, tmpSgpr))
            module.add(SSubU32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=sgpr(sSkt), comment="dpTiles = totalTiles - skTiles"))
            writer.releasePersistentConstSgpr(sSkt)
            # Section offset, tile index and tile start are all flat-space, and
            # the flat space is in padded tiles (see skPaddedItersPerTile).
            with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sIptPad:
                module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=sgpr(sIptPad), comment="Offset to first SK tile"))
                module.add(SSubU32(dst=sgpr(tmpSgpr), src0=sgpr("PersistentIteration"), src1=sgpr(tmpSgpr), comment="Iter relative to starting SK iter"))

                module.add(SSubU32(dst=sgpr(tmpSgpr+1), src0=sgpr(tmpSgpr), src1=1, comment="minus 1 to get Iter in current tile"))
                module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr+0, dReg=tmpSgpr+1, divReg=sIptPad, rReg=-1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False, comment="wgCount = tileStart / (itersPerTile)"))
                module.add(SMulI32(dst=sgpr(tmpSgpr+1), src0=sgpr(tmpSgpr+0), src1=sgpr(sIptPad), comment="tileStart=tileIdx * ItersPerTile"))
            writer.releasePersistentConstSgpr(sIpt)
            # Inverse of skAssignItersGlobal, so it carries the same quantum: the
            # long stride is W+g and the count of workgroups holding one is the
            # leftover in epochs. sSkExtraIters itself stays in iterations, which
            # is what the "tileStart - extraIters" term below needs.
            module.add(SAddU32(dst=sgpr(tmpSgpr+0), src0=sgpr(sIpw),
                               src1=skKGranularity(kernel), comment="ItersPerWG w/ extraIter"))
            module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr+2, dReg=tmpSgpr+1, divReg=tmpSgpr+0, rReg=-1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False, comment="wgCount = tileStart / (itersPerWG+1)"))
            sExtraWgs = skExtraWgCount(module, kernel, tmpSgpr+0, sSkExtraIters,
                                       "extra epochs = leftover iters / granularity")
            module.add(SCmpLtU32(src0=sgpr(tmpSgpr+2), src1=sgpr(sExtraWgs), comment="find co-op group start"))
            module.add(SCBranchSCC1(labelName=skFixupCalcPartialIdx.getLabelName(), comment="All WG have extra iter so far, skip following calcs"))
            module.add(SSubU32(dst=sgpr(tmpSgpr+0), src0=sgpr(tmpSgpr+1), src1=sgpr(sSkExtraIters), comment="tileStart - extraIters"))
            module.add(scalarUInt24DivideAndRemainder(qReg=tmpSgpr+2, dReg=tmpSgpr+0, divReg=sIpw, rReg=-1, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=False, comment="wgExtraIters = (tileStart - extraIters) / itersPerWG"))
            writer.releasePersistentConstSgpr(sIpw)
            module.add(skFixupCalcPartialIdx)

            sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
            if skConstsInVgprs:
                module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
            module.add(SSubU32(dst=sgpr(sPartialIdx), src0=sgpr(sIdx), src1=sgpr(tmpSgpr+2), comment="partialIdx = streamkidx - coopGroupStart"))
            writer.releasePersistentConstSgpr(sIdx)

            module.add(partialDoneLabel)
            tmpVgprRes = None
            writer.vgprPool.checkIn(tmpVgpr)

            sFlagIdx = writer.sgprPool.checkOut(1, "FlagIdx")
            sIdxOffset = writer.sgprPool.checkOut(1, "IdxOffset")
            module.add(SMovB32(dst=sgpr(sIdxOffset), src=1, comment="Init IdxOffset=1"))

            module.add(skFixupTreeLoopStart) # start tree fixup loop

            # First, jump to partial write if (partialIdx//2)*2 != partialIdx, i.e. branch if last bit is 1
            module.add(SAndB32(dst=sgpr(tmpSgpr+0), src0=sgpr(sPartialIdx), src1=1))
            module.add(SCmpEQU32(src0=sgpr(tmpSgpr+0), src1=1, comment="partialIdx&1==1?"))
            module.add(writer.longBranchScc1(skPartialsLabel, posNeg=1))
            module.add(SLShiftRightB32(dst=sgpr(sPartialIdx), src=sgpr(sPartialIdx), shiftHex=log2(2), comment="sPartialIdx // 2"))
            sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
            if writer.isPersistentConstantsToVgprEnabled(kernel):
                module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
            module.add(SAddU32(dst=sgpr(sFlagIdx), src0=sgpr(sIdx), src1=sgpr(sIdxOffset), comment="flagIdx=PersistentWorkGroupIndex+IdxOffset"))
            writer.releasePersistentConstSgpr(sIdx)

            # If the flag we're waiting for is past this tile we can finish the fixup step.
            # Per-tile (sCoopEnd != 0): flagIdx >= coopEnd. Otherwise the historical
            # LocalEnd + 1 + (sIdxOffset-1) * SKItersPerWG + (Extras) estimate.
            pastTileGlobal = Label(writer.labels.getNameInc("SK_Fixup_PastTileGlobal"), "")
            pastTileDone = Label(writer.labels.getNameInc("SK_Fixup_PastTileDone"), "")
            module.add(SCmpEQU32(src0=sgpr(sCoopEnd), src1=0, comment="per-tile coopEnd set?"))
            module.add(SCBranchSCC1(labelName=pastTileGlobal.getLabelName(), comment="global past-tile check"))
            module.add(SCmpGeU32(src0=sgpr(sFlagIdx), src1=sgpr(sCoopEnd), comment="flagIdx >= coopEnd?"))
            module.add(SCBranchSCC1(labelName=endFixupLoop.getLabelName(), comment="partner past this tile"))
            module.add(SBranch(labelName=pastTileDone.getLabelName(), comment="still in tile"))
            module.add(pastTileGlobal)
            sIpw = writer.acquirePersistentConstSgpr(kernel, "SKItersPerWG")
            if writer.isPersistentConstantsToVgprEnabled(kernel):
                module.add(VReadfirstlaneB32(dst=sgpr(sIpw), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
            module.add(SSubU32(dst=sgpr(tmpSgpr+1), src0=sgpr(sIdxOffset), src1=1, comment="Starting on next WG so offset-1"))
            module.add(SMulI32(dst=sgpr(tmpSgpr+2), src0=sgpr(sIpw), src1=sgpr(tmpSgpr+1), comment="Before extra iters"))
            writer.releasePersistentConstSgpr(sIpw)

            module.add(SSubU32(dst=sgpr(tmpSgpr+0), src0=sgpr(sFlagIdx), src1=sgpr(sSkExtraIters), comment="TargetWG-ExtraIters"))
            module.add(SMinU32(dst=sgpr(tmpSgpr+0), src0=sgpr(tmpSgpr+0), src1=sgpr(tmpSgpr+1), comment="min of above and (offset-1)"))
            module.add(SCmpLtU32(src0=sgpr(sFlagIdx), src1=sgpr(sSkExtraIters), comment="TargetWG < extraIters?"))
            module.add(SCSelectB32(dst=sgpr(tmpSgpr+0), src0=0, src1=sgpr(tmpSgpr+0), comment="If True, don't sub any iters"))
            module.add(SSubU32(dst=sgpr(tmpSgpr+1), src0=sgpr(tmpSgpr+1), src1=sgpr(tmpSgpr+0), comment="extras = (offset-1) - (possible extras)"))
            module.add(SAddU32(dst=sgpr(tmpSgpr+2), src0=sgpr(tmpSgpr+2), src1=sgpr(tmpSgpr+1), comment="Add possible extra iters"))
            module.add(SAddU32(dst=sgpr(tmpSgpr+0), src0=sgpr("StreamKLocalEnd"), src1=1, comment="Start of next wg"))
            module.add(SAddU32(dst=sgpr(tmpSgpr+2), src0=sgpr(tmpSgpr+0), src1=sgpr(tmpSgpr+2)))
            # Local, not flat: the real count is what a peer has to be past to
            # be in the next tile. No chunk starts inside the padding, so a peer
            # of this tile always estimates at or below the real count.
            sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
            if writer.isPersistentConstantsToVgprEnabled(kernel):
                module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
            module.add(SCmpGtU32(src0=sgpr(tmpSgpr+2), src1=sgpr(sIpt)))
            writer.releasePersistentConstSgpr(sIpt)
            module.add(SCBranchSCC1(labelName=endFixupLoop.getLabelName()))
            module.add(pastTileDone)
            writer.sgprPool.checkIn(tmpSgpr)

            # check flag
            tmpSgpr = writer.sgprPool.checkOut(3, "globalWriteElements")
            module.add(self.flagOffset(kernel, tmpSgpr, sgpr(sFlagIdx)))

            module.add(skFixupWaitForFlag) # loop to wait for flag
            module.add(memOrder.readFlag(writer, dst=tmpSgpr+1, soffset=sgpr(tmpSgpr)))
            if kernel["DebugStreamK"] & 2 == 0: # Don't wait for partials if not being written
                module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=1, comment="check if ready"))
                module.add(SCBranchSCC0(labelName=skFixupWaitForFlag.getLabelName(), comment="if flag not set, wait and check again"))
                module.add(memOrder.acquireFence(writer))

            module.add(SBarrier(comment="wait for all workgroups before resetting flag"))
            skipFlagReset = Label(label=writer.labels.getNameInc("SK_SkipFlagReset"), comment="")
            module.add(VReadfirstlaneB32(dst=sgpr(tmpSgpr+1), src=vgpr("Serial"), comment="Wave 0 updates flags"))
            module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="Check for wave 0"))
            module.add(SCBranchSCC0(labelName=skipFlagReset.getLabelName(), comment="Skip flag reset"))
            # Reuse the consumed ready-value register: (tmpSgpr+1) is 0 on wave 0 (Serial==0); use it to reset the flag
            module.add(self.emitFlagStore(writer, src=sgpr(tmpSgpr+1), soffset=sgpr(tmpSgpr), comment="reset flag"))
            module.add(skipFlagReset)

            writer.sgprPool.checkIn(tmpSgpr)

            # fixup step
            if kernel["DebugStreamK"] & 1 == 0: # Skip fixup reads if set, need to do the loop if partial writes are enabled
                fixupEdge = [False] # Test no edge variant
                module.add(self.fixupStep(writer, kernel, vectorWidths, elements, fixupEdge, tmpVgpr, cvtVgprStruct, sFlagIdx))

            # Could branch if our new offset puts us off the tile, but we essentially do that when calculating if our target wg is off the tile earlier
            module.add(SLShiftLeftB32(dst=sgpr(sIdxOffset), src=sgpr(sIdxOffset), shiftHex=log2(2), comment="IdxOffset *= 2 for Tree reduction"))
            module.add(SBranch(labelName=skFixupTreeLoopStart.getLabelName(), comment="Branch to continue fixup loop"))

            # If we started the tile, we reduced the partial results to that WG, so global write
            # Otherwise, partial write
            module.add(endFixupLoop)
            # Done fixup loop
            writer.sgprPool.checkIn(sIdxOffset)
            writer.sgprPool.checkIn(sFlagIdx)
            writer.sgprPool.checkIn(sCoopEnd)
            module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
            module.add(writer.longBranchScc0(skPartialsLabel, posNeg=1))
        else: # linear reduction
            skFixupLabel = Label(label=writer.labels.getNameInc("SK_Fixup"), comment="")

            # StreamK store branches
            # if we're doing parallel reduction, jump to global write
            # module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
            # module.add(SCBranchSCC1(labelName=skStoreLabel.getLabelName(), comment="Branch if using parallel reduction, go to regular store code"))

            tmpSgpr = writer.sgprPool.checkOut(4, "globalWriteElements")
            # if we did not start the tile, store partials
            # branch to beta == 0 store path
            module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
            module.add(writer.longBranchScc0(skPartialsLabel, posNeg=1))
            # module.add(SCBranchSCC0(labelName=skPartialsLabel.getLabelName(), comment="Branch if not start tile, store partials"))

            if kernel["DebugStreamK"] & 1 == 0:
                # if we started and finished the tile, regular store code
                # branch to regular store code, skip fixup step
                sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
                if skConstsInVgprs:
                    module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
                module.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(sIpt), comment="does wg finish tile?"))
                module.add(SCBranchSCC1(labelName=skStoreLabel.getLabelName(), comment="Branch if started and finished tile, go to regular store code"))

                # if we started the tile but did not finish it, fix up step
                # run fixup code before regular store code
                sCtaIdx = writer.sgprPool.checkOut(1, "CtaIdx") # self.defineSgpr("CtaIdx", 1)
                sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
                if skConstsInVgprs:
                    module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
                module.add(SAddU32(dst=sgpr(sCtaIdx), src0=sgpr(sIdx), src1=1, comment="input partial tile index"))
                writer.releasePersistentConstSgpr(sIdx)

                sFixupEnd = writer.sgprPool.checkOut(1, "FixupEnd") # self.defineSgpr("CtaEnd", 1)
                sMagicNum = writer.acquirePersistentConstSgpr(kernel, "MagicNumberItersPerTile")
                sMagicShift = writer.acquirePersistentConstSgpr(kernel, "MagicShiftItersPerTile")
                if skConstsInVgprs:
                    module.add(VReadfirstlaneB32(dst=sgpr(sMagicNum), src=vgpr(writer.states.persistentConstVgprs["MagicNumberItersPerTile"])))
                    module.add(VReadfirstlaneB32(dst=sgpr(sMagicShift), src=vgpr(writer.states.persistentConstVgprs["MagicShiftItersPerTile"])))
                module.add(sMagicDiv2(sgpr(tmpSgpr), sgpr(tmpSgpr+1), sgpr("PersistentIterationEnd"), sgpr(sMagicNum), sgpr(sMagicShift), sgpr(tmpSgpr+2)))
                writer.releasePersistentConstSgpr(sMagicNum)
                writer.releasePersistentConstSgpr(sMagicShift)
                # Flat-space tile start, so the padded stride: the magic division
                # just above recovers the tile index from the padded space, and
                # the subtraction below turns it back into a count of iterations
                # this workgroup completed inside the tile.
                with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sIptPad:
                    module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=sgpr(sIptPad), comment="start iteration of partial tile"))
                writer.releasePersistentConstSgpr(sIpt)
                module.add(SSubU32(dst=sgpr(sFixupEnd), src0=sgpr("PersistentIterationEnd"), src1=sgpr(tmpSgpr), comment="calc iterations completed by this WG"))

                module.add(skFixupLabel)

                # Check flag
                module.add(self.flagOffset(kernel, tmpSgpr, sgpr(sCtaIdx)))
                module.add(memOrder.readFlag(writer, dst=tmpSgpr+2, soffset=sgpr(tmpSgpr)))
                if kernel["DebugStreamK"] & 2 == 0:
                    module.add(SCmpEQU32(src0=sgpr(tmpSgpr+2), src1=1, comment="check if ready"))
                    module.add(SCBranchSCC0(labelName=skFixupLabel.getLabelName(), comment="if flag not set, wait and check again"))
                    module.add(memOrder.acquireFence(writer))

                # TODO Barrier here to sync all threads in workgroup, but maybe better to have separate flag for each wavefront (to be tested)
                module.add(SBarrier(comment="wait for all workgroups before resetting flag"))
                skipFlagReset = Label(label=writer.labels.getNameInc("SK_SkipFlagReset"), comment="")
                module.add(VReadfirstlaneB32(dst=sgpr(tmpSgpr+2), src=vgpr("Serial"), comment="Wave 0 updates flags"))
                module.add(SCmpEQU32(src0=sgpr(tmpSgpr+2), src1=0, comment="Check for wave 0"))
                module.add(SCBranchSCC0(labelName=skipFlagReset.getLabelName(), comment="Skip flag reset"))
                # (tmpSgpr+2) is 0 on wave 0 (Serial==0); use it to reset the flag
                module.add(self.emitFlagStore(writer, src=sgpr(tmpSgpr+2), soffset=sgpr(tmpSgpr), comment="reset flag"))
                module.add(skipFlagReset)
                writer.sgprPool.checkIn(tmpSgpr)

                fixupEdge = [False] # Test no edge variant
                # Fixup writes to workspace (no bias LDS barriers), safe to defer.
                deferFixup = (
                    kernel.get("UseSubtileImpl")
                )
                if deferFixup:
                    fixupDeferredLabel = Label(label=writer.labels.getNameInc("Fixup_E0_Deferred"), comment="")
                    fixupReturnLabel = Label(label=writer.labels.getNameInc("Fixup_E0_Deferred_Return"), comment="")
                    # Keep original Fixup_E0 label inline as a stub
                    fixupInlineLabel = Label(label=writer.labels.getNameInc("Fixup_E%u" % 0), comment="")
                    module.add(fixupInlineLabel)
                    with writer.allocTmpSgpr(3, tag="StreamKOn_fixupInline_tmpSgprInfo") as tmpSgprInfo:
                        module.add(SLongBranchPositive(fixupDeferredLabel, tmpSgprInfo, comment="jump to deferred fixup block"))
                    module.addComment0("=" * 60)
                    module.addComment0(" Fixup block deferred to after persistent loop")
                    module.addComment0(" (would have been inline here in non-deferred version)")
                    module.addComment0("=" * 60)
                    module.add(fixupReturnLabel)
                    # Collect fixup code in deferred module
                    fixupModule = Module("Fixup_DeferredBlock")
                    fixupModule.add(fixupDeferredLabel)
                    fixupModule.add(self.fixupStep(writer, kernel, vectorWidths, elements, fixupEdge, tmpVgpr, cvtVgprStruct, sCtaIdx))
                    with writer.allocTmpSgpr(3, tag="StreamKOn_fixupDeferred_tmpSgprInfo") as tmpSgprInfo:
                        posLabel = writer.labels.getNameInc("FixupDeferredReturnDir")
                        fixupModule.add(SLongBranch(fixupReturnLabel, tmpSgprInfo, posLabel, comment="return from deferred fixup block"))
                    writer.states.deferredFixupModule = fixupModule
                else:
                    fixupModule = None
                    module.add(self.fixupStep(writer, kernel, vectorWidths, elements, fixupEdge, tmpVgpr, cvtVgprStruct, sCtaIdx))

                if isPersistent(kernel):
                    sSkExtraIters = writer.sgprPool.checkOut(1, "extraIters")
                    sIterCount = writer.sgprPool.checkOut(1, "iterCount")
                    module.add(self.skExtraIters(writer, kernel, sSkExtraIters, sIterCount)) # sIterCount is a temp register
                    self.skPeerChunkSize(writer, kernel, module, sCtaIdx, sSkExtraIters, sIterCount,
                                         writer.isPersistentConstantsToVgprEnabled(kernel))
                    module.add(SAddU32(dst=sgpr(sFixupEnd), src0=sgpr(sFixupEnd), src1=sgpr(sIterCount), comment="next partial tile iteration"))
                    writer.sgprPool.checkIn(sSkExtraIters)
                    writer.sgprPool.checkIn(sIterCount)
                module.add(SAddU32(dst=sgpr(sCtaIdx), src0=sgpr(sCtaIdx), src1=1, comment="next partial tile index"))
                sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
                if writer.isPersistentConstantsToVgprEnabled(kernel):
                    module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
                # Real count: the loop has to stop once the peers cover the
                # tile's actual K. Their chunks sum to the padded length, so the
                # last one carries the comparison past the real end.
                module.add(SCmpLtU32(src0=sgpr(sFixupEnd), src1=sgpr(sIpt), comment="done loading partial tiles?"))
                writer.releasePersistentConstSgpr(sIpt)
                module.add(SCBranchSCC1(labelName=skFixupLabel.getLabelName(), comment="Branch to continue fixup loop"))

                writer.sgprPool.checkIn(sFixupEnd)
                writer.sgprPool.checkIn(sCtaIdx)

        module.add(skStoreLabel)

        return module

    @abc.abstractmethod
    def writePartials(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel):
        pass

    def writePartialsCommon(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel):
        module = Module("StreamK Common writePartials")

        # No partial writes for atomic or DP-only StreamK.
        if kernel["StreamKAtomic"] or isPersistentDataParallel(kernel):
            return module

        module.add(skPartialsLabel)
        if kernel["DebugStreamK"] & 2 != 0:
            return module

        # fixupEdge = [False] # Temporary hack to test no edge variant
        edges = [False]

        partialsLabels = {}
        for edge in edges:
            partialsLabels[edge] = Label(writer.labels.getNameInc("GW_Partials_E%u" % ( 1 if edge else 0)), comment="")

        if False in edges and True in edges:
            with self.allocTmpSgpr(4, tag="StreamKCommon_writePartials_tmpSgprInfo") as tmpSgprInfo:
                module.add(writer.checkIsEdge(kernel, tmpSgprInfo, partialsLabels[True], partialsLabels[True]))

        # WritePartials writes to workspace (no bias LDS barriers), safe to defer.
        deferPartials = (
            kernel.get("UseSubtileImpl")
        )
        if deferPartials:
            partialsDeferredLabel = Label(label=writer.labels.getNameInc("GW_Partials_E0_Deferred"), comment="")
            partialsReturnLabel = Label(label=writer.labels.getNameInc("GW_Partials_E0_Deferred_Return"), comment="")
            # Inline stub
            for edge in edges:
                module.add(partialsLabels[edge])
            with writer.allocTmpSgpr(3, tag="StreamKCommon_writePartials_tmpSgprInfo2") as tmpSgprInfo:
                module.add(SLongBranchPositive(partialsDeferredLabel, tmpSgprInfo, comment="writePartials (deferred)"))
            module.addComment0("=" * 60)
            module.addComment0(" WritePartials block deferred to after persistent loop")
            module.addComment0(" (would have been inline here in non-deferred version)")
            module.addComment0("=" * 60)
            module.add(partialsReturnLabel)
            module.add(SBranch(labelName=endLabel.getLabelName(), comment="jump to end"))
            # Deferred block
            partialsModule = Module("Partials_DeferredBlock")
            partialsModule.add(partialsDeferredLabel)
            # This block names its staging registers "ValuC+<absolute vgpr>" (see the
            # UseSubtileImpl arm of startVgprValuOffset below), so it is only correct
            # while vgprValuC is 0.  It is built here but emitted after the post-loop
            # code, which re-points vgprValuC at a freshly checked out base; without
            # pinning, every operand shifts up by that base, off the registers the
            # store checked out.  The shifted window lands on a live accumulator
            # when D tiles spilled from the agpr pool into the vgpr pool, and past
            # the last vgpr when the staging registers sit at the top of the pool.
            # Not with MIArchVgpr (see _partialsNamedAbsolute).
            if _partialsNamedAbsolute(kernel):
                partialsModule.add(RegSet("v", "vgprValuC", 0))
                writer.states.deferredPartialsValuCPinned = True
            for edge in edges:
                sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
                if writer.isPersistentConstantsToVgprEnabled(kernel):
                    partialsModule.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
                partialsModule.add(self.computeWorkspaceSrd(writer, kernel, sgpr(sIdx)))
                writer.releasePersistentConstSgpr(sIdx)
                partialsModule.add(self.partialsWriteProcedure(writer, kernel, vectorWidths, elements, False, False, edge, tmpVgpr, cvtVgprStruct, partialsReturnLabel))
            writer.states.deferredPartialsModule = partialsModule
        else:
            for edge in edges:
                module.add(partialsLabels[edge])
                sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
                if writer.isPersistentConstantsToVgprEnabled(kernel):
                    module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
                module.add(self.computeWorkspaceSrd(writer, kernel, sgpr(sIdx)))
                writer.releasePersistentConstSgpr(sIdx)
                module.add(self.partialsWriteProcedure(writer, kernel, vectorWidths, elements, False, False, edge, tmpVgpr, cvtVgprStruct, endLabel))

        return module

    def computeWorkspaceSrd(self, writer, kernel, sPartialIdx, tmpSgpr = None):
        module = Module("StreamK Common computeWorkspaceSrd")

        # Base Address
        module.add(SMovB64(dst=sgpr("SrdWS", 2), src=sgpr("AddressWS", 2)))
        module.add(SMovB32(dst=sgpr("SrdWS+2"), src="BufferOOB"))
        module.add(SMovB32(dst=sgpr("SrdWS+3"), src="Srd127_96"))
        module.add(writer.shiftSrd("WS"))

        tmpLocal = None
        if tmpSgpr == None:
            tmpLocal = writer.sgprPool.checkOut(1, "SKMappingTemp")
            tmpSgpr = tmpLocal

        assert kernel["BufferStore"]
        module.addSpaceLine()
        # 64-bit slot byte offset. The per-tile workspace stride
        # MacroTile0*MacroTile1*bpe times the StreamK partial index can exceed
        # 2^32 for large SK grids, so a 32-bit SMulI32 product would silently wrap
        # and the peer write / owner read SRD would alias the wrong workspace slot.
        # Compute the high word with SMulHIU32 and fold it (plus the lo-add carry)
        # into SrdWS+1 instead of adding only the carry.
        offBytes = hex(kernel["MacroTile0"]*kernel["MacroTile1"]*writer.states.bpeCinternal)
        tmpHi = writer.sgprPool.checkOut(1, "SKSlotOffsetHi")
        slotTmp = None
        if isStreamKSpatialCluster(kernel):
            slotTmp = writer.sgprPool.checkOut(1, "SKPhysicalSlot")
            module.add(ClusterTileMapping.physicalSlot(kernel, slotTmp, sPartialIdx))
            sPartialIdx = sgpr(slotTmp)
        module.add(SMulI32(dst=sgpr(tmpSgpr), src0=offBytes, src1=sPartialIdx, comment="Offset to correct partials tile (low word)"))
        module.add(SMulHIU32(dst=sgpr(tmpHi), src0=offBytes, src1=sPartialIdx, comment="partials tile offset (high word) for 64-bit SRD"))
        module.add(SAddU32(dst=sgpr("SrdWS+0"), src0=sgpr("SrdWS+0"), src1=sgpr(tmpSgpr), comment="add lo to SRD"))
        module.add(SAddCU32(dst=sgpr("SrdWS+1"), src0=sgpr("SrdWS+1"), src1=sgpr(tmpHi), comment="add hi (offset high word + lo carry) to SRD"))
        writer.sgprPool.checkIn(tmpHi)
        if slotTmp is not None:
            writer.sgprPool.checkIn(slotTmp)

        if tmpLocal is not None:
            writer.sgprPool.checkIn(tmpLocal)

        return module

    @staticmethod
    def hasInputBiasPartials(kernel):
        return (isStreamKSpatialCluster(kernel)
                and TileProcessingStrategy.needsInputBiasReduction(kernel))

    def inputBiasPartials(self, writer, kernel, logicalProducer, *, reduce=False):
        """Publish or accumulate the input-bias LDS payload during in-kernel fixup.

        The payload keeps SumUnroll's lane sums intact. The final tile owner
        uses the ordinary bias epilogue to reduce lanes and convert the result.
        Slots follow the GEMM partial region and reserve one wavefront of sums
        per bias element, a bound independent of the matrix-instruction layout.
        """
        module = Module("StreamK input bias partial reduction" if reduce
                        else "StreamK input bias partial publication")
        if not self.hasInputBiasPartials(kernel):
            return module
        tc = kernel["ProblemType"]["BiasSrc"]
        tile = kernel["ProblemType"]["Index01" + tc]
        macroTile = kernel["MacroTile%u" % tile]
        # One sum per K group of each LocalSplitU group, as SumUnroll.storeSumLDS lays them out.
        maxKId = writer.states.lraTileProperties[tile].maxKId * kernel["LocalSplitU"]
        ldsBias = DSModifiers(offset=kernel["LdsOffsetBias"])
        assert kernel["ProblemType"]["ComputeDataType"].isSingle()
        assert maxKId <= kernel["WavefrontSize"]
        payloadElements = macroTile * maxKId
        slotBytes = macroTile * kernel["WavefrontSize"] * writer.states.bpeCinternal
        cs, cn = kernel["ClusterDim"]
        clusterTileBytes = (cs * cn * kernel["MacroTile0"] * kernel["MacroTile1"]
                            * writer.states.bpeCinternal)
        memOrder = Component.StreamKMemoryOrdering.find(writer)
        tmpV = writer.vgprPool.checkOut(3, "StreamKBiasPartial")
        with writer.allocTmpSgpr(8, 4, tag="StreamKBiasPartial") as tmpS:
            srd, offsetLo, offsetHi, slot = tmpS.idx, tmpS.idx + 4, tmpS.idx + 5, tmpS.idx + 6
            grid = writer.acquirePersistentConstSgpr(kernel, "skGrid")
            if writer.isPersistentConstantsToVgprEnabled(kernel):
                module.add(VReadfirstlaneB32(dst=sgpr(grid), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
            module.add(SMovB64(dst=sgpr(srd, 2), src=sgpr("AddressWS", 2)))
            module.add(SMulI32(dst=sgpr(offsetLo), src0=sgpr(grid), src1=clusterTileBytes,
                              comment="bias workspace follows every GEMM partial slot"))
            module.add(SMulHIU32(dst=sgpr(offsetHi), src0=sgpr(grid), src1=clusterTileBytes))
            writer.releasePersistentConstSgpr(grid)
            module.add(SAddU32(dst=sgpr(srd), src0=sgpr(srd), src1=sgpr(offsetLo)))
            module.add(SAddCU32(dst=sgpr(srd + 1), src0=sgpr(srd + 1), src1=sgpr(offsetHi)))
            module.add(ClusterTileMapping.physicalSlot(kernel, slot, logicalProducer))
            module.add(SMulI32(dst=sgpr(offsetLo), src0=sgpr(slot), src1=slotBytes,
                              comment="input bias partial slot offset (low word)"))
            module.add(SMulHIU32(dst=sgpr(offsetHi), src0=sgpr(slot), src1=slotBytes,
                                comment="input bias partial slot offset (high word)"))
            module.add(SAddU32(dst=sgpr(srd), src0=sgpr(srd), src1=sgpr(offsetLo)))
            module.add(SAddCU32(dst=sgpr(srd + 1), src0=sgpr(srd + 1), src1=sgpr(offsetHi)))
            module.add(SMovB32(dst=sgpr(srd + 2), src=slotBytes))
            module.add(SMovB32(dst=sgpr(srd + 3), src="Srd127_96"))
            module.add(self.shiftSrd(writer, srd))
            module.add(SWaitCnt(dscnt=0, comment="finish local input bias sums"))
            module.add(SBarrier(comment="input bias LDS sums ready across waves"))
            module.add(memOrder.preVolatileVmem(writer, comment="drain xnacks before bias partials"))
            for start in range(0, payloadElements, kernel["NumThreads"]):
                module.add(VAddU32(dst=vgpr(tmpV), src0=vgpr("Serial"), src1=start))
                if start + kernel["NumThreads"] > payloadElements:
                    module.add(VCmpXLtU32(dst=EXEC(), src0=vgpr(tmpV), src1=payloadElements,
                                        comment="mask input bias payload tail"))
                module.add(vectorStaticMultiply(vgpr(tmpV), vgpr(tmpV), 4,
                                                ContinuousRegister(offsetLo, 1)))
                module.add(dsLoad(4, dst=vgpr(tmpV + 1), src=vgpr(tmpV), ds=ldsBias,
                                  comment="load local input bias partial"))
                if reduce:
                    module.add(BufferLoadB32(dst=vgpr(tmpV + 2), vaddr=vgpr(tmpV),
                                            saddr=sgpr(srd, 4), soffset=0,
                                            mubuf=memOrder.flagBufferMubuf(),
                                            comment="load peer input bias partial"))
                    module.add(SWaitCnt(dscnt=0, vlcnt=0, comment="wait for both input bias partials"))
                    module.add(VAddF32(dst=vgpr(tmpV + 1), src0=vgpr(tmpV + 1), src1=vgpr(tmpV + 2),
                                       comment="accumulate peer input bias partial"))
                    module.add(dsStore(4, dstAddr=vgpr(tmpV), src=vgpr(tmpV + 1), ds=ldsBias,
                                       comment="retain reduced input bias sum in LDS"))
                else:
                    module.add(SWaitCnt(dscnt=0, comment="wait for local input bias partial"))
                    module.add(BufferStoreB32(src=vgpr(tmpV + 1), vaddr=vgpr(tmpV),
                                             saddr=sgpr(srd, 4), soffset=0,
                                             mubuf=memOrder.flagBufferMubuf(),
                                             comment="publish input bias partial before ready flag"))
                if start + kernel["NumThreads"] > payloadElements:
                    move = SMovB32 if kernel["WavefrontSize"] == 32 else SMovB64
                    module.add(move(dst=EXEC(), src=-1, comment="restore all input bias lanes"))
            if reduce:
                module.add(SWaitCnt(dscnt=0, comment="finish reduced input bias LDS stores"))
                module.add(SBarrier(comment="reduced input bias ready for next tree edge or epilogue"))
        writer.vgprPool.checkIn(tmpV)
        return module

    def emitDynamicParallelBranch(self, writer, kernel, module, label, comment="", long=False):
        """Branch to ``label`` in the dynamic sub-mode with parallel reduction
        (``long`` for targets beyond the s_cbranch range); nothing for kernels
        without it. Store sites test this, not AddressFlags == 0, which the
        work queues keep non-zero."""
        if not self.usesDynamicParallel(writer, kernel):
            return
        module.add(SBitcmp1B32(src0=sgpr("WorkAssignmentMode"), src1=_HYBRID_PARALLEL_REDUCTION_FLAG_BIT,
                               comment="dynamic with parallel reduction?"))
        if long:
            module.add(writer.longBranchScc1(label, posNeg=0, comment=comment))
        else:
            module.add(SCBranchSCC1(labelName=label.getLabelName(), comment=comment))

    def partialsWriteProcedureInPlace(self, writer, kernel, vectorWidths, elements, edge, tmpVgpr, cvtVgprStruct, endLabel):
        """partialsWriteProcedure emitted where it runs, inside the post-loop code.

        A subtile kernel without MIArchVgpr names the staging registers of the
        block from ValuC base 0 (see writePartialsCommon, which defers the block
        and pins the base there), so the base is 0 for the block here as well
        and the post-loop base again behind it.
        """
        module = Module("StreamK partialsWriteProcedure in place")
        pinValuC = _partialsNamedAbsolute(kernel)
        if pinValuC:
            module.add(RegSet("v", "vgprValuC", 0))
        module.add(self.partialsWriteProcedure(writer, kernel, vectorWidths, elements, False, False, edge, tmpVgpr, cvtVgprStruct, endLabel))
        if pinValuC:
            module.add(RegSet("v", "vgprValuC", writer.states.c.startVgprValu))
        return module

    def partialsWriteProcedure(self, writer, kernel, vectorWidths, elements, alpha, beta, edge, tmpVgpr, cvtVgprStruct, endLabel):
        module = Module("StreamK Common partialsWriteProcedure")
        memOrder = Component.StreamKMemoryOrdering.find(writer)
        arrivalDone = None
        if self.hasInputBiasPartials(kernel):
            producer = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
            if writer.isPersistentConstantsToVgprEnabled(kernel):
                module.add(VReadfirstlaneB32(dst=sgpr(producer), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
            module.add(self.inputBiasPartials(writer, kernel, sgpr(producer)))
            writer.releasePersistentConstSgpr(producer)

        # PreLoopVmcntCaseStr = ""
        # # not generate Case 2 if StoreCInUnroll with StoreVectorWidth==1 (Case 2 will be same as Case 3)
        # if self.canOptimizePreLoopLWVmcnt:
        #     if beta:
        #         self.currPreLoopVmcntCase = PreLoopVmcntCase.OrdNLL_B1_Store
        #     elif edge or (kernel["StoreCInUnroll"] and kernel["StoreVectorWidth"]==1):
        #         self.currPreLoopVmcntCase = PreLoopVmcntCase.OrdNLL_E1_Store
        #     else:
        #         self.currPreLoopVmcntCase = PreLoopVmcntCase.OptNLL_Store
        #     PreLoopVmcntCaseStr = inst("s_mov_b32", sgpr("PreLoopLWVmcntCase"), hex(self.currPreLoopVmcntCase.value), \
        #         "for optimizing next PreLoop LW vmcnt, set to Case%u"%self.currPreLoopVmcntCase.value)
        #     # reset vmcnt if the dict has this key (OptNLL_Store, OrdNLL_E1_Store),
        #     # OrdNLL_B1_Store is excluded
        #     if self.currPreLoopVmcntCase in self.preLoopVmcntDict:
        #         self.preLoopVmcntDict[self.currPreLoopVmcntCase] = 0

        edgeI = edge
        #edgeI = True    # set to True to disable vector stores
        gwvw = vectorWidths[edgeI]
        #print "globalWriteElements: edge=", edge, "beta=", beta, "atomic=", atomic

        ########################################
        # Calculate Vgprs for Write Batching
        ########################################

        vectorDataTypes = VectorDataTypes()
        ss = StoreState(writer, kernel, gwvw, edge, beta, False, elements[edgeI], vectorDataTypes, dim=0, isWorkspace=True)

        #print self.vgprPool.state()
        # Use VGPR up to next occupancy threshold:
        maxVgprs, _ = writer.getMaxRegsForOccupancy(kernel["NumThreads"], writer.vgprPool.size(), writer.sgprPool.size(), \
            writer.getLdsSize(kernel), writer.agprPool.size(), writer.states.doubleVgpr)
        if writer.states.serializedStore: # get aggressive when serializedStore is on; not necessarily exclusive to this parameter
            # len(elements[edgeI])
            # tl = []
            # for i in range(self.vgprPool.size()-self.vgprPool.available(), maxVgprs):
            #     tl.append(self.vgprPool.checkOut(1, "grow-pool up to next occupancy for GlobalWrite"))
            # for t in tl:
            #     self.vgprPool.checkIn(t)
            writer.vgprPool.growPool(writer.vgprPool.size()-writer.vgprPool.available(), maxVgprs, 1, \
                "grow-pool up to next occupancy for GlobalWrite")
        # align = 1
        # # align adjustment
        # if self.ss.cfg.numVgprsPerAddr > 1:
        #     align = max(align, self.ss.cfg.numVgprsPerAddr)
        # if self.ss.cfg.numVgprPerValuC*gwvw > 1:
        #     align = max(align, self.ss.cfg.numVgprPerValuC*gwvw)
        # if int(ceil(self.ss.cfg.numVgprsPerDataPerVI * gwvw)) > 1:
        #     align = max(align, int(ceil(self.ss.cfg.numVgprsPerDataPerVI * gwvw)))
        numVgprAvailable = writer.vgprPool.availableBlock(ss.numVgprsPerElement, ss.align)

        # Grow the register pool if needed - we need enough regs for at least one element
        # Unfortunate since this means the write logic is setting the VGPR requirement
        # for the entire kernel but at least we have a functional kernel.
        # Before growing the pool, see if we can shrink the write vector width instead?
        # TODO : the vgprSerial is needed for-ever and if we grow here will split the
        # range of the tmps.    Maybe want to move vgprSerial to first vgpr?

        # TODO: Minimum elems for StoreRemap
        # TODO: Which of DataType or DestDataType is in a better sense? 0114: Check Using DestDataType + HSS
        minElements = 1
        if kernel["ProblemType"]["DataType"].isHalf() or kernel["ProblemType"]["DataType"].isBFloat16():
            minElements = 2
        elif kernel["ProblemType"]["DataType"].is8bitFloat():
            # TODO STREAM-K check if needed
            minElements = 4
        minNeeded = minElements * ss.numVgprsPerElement

        shrinkDb = 0
        if shrinkDb:
            print("numVgprAvailable=", numVgprAvailable, "minElements=", minElements, "minNeeded=", minNeeded)

        if numVgprAvailable < minNeeded:
            gwvwOrig = gwvw
            currentOccupancy = writer.getOccupancy(kernel["NumThreads"], writer.vgprPool.size(), \
                writer.sgprPool.size(), writer.getLdsSize(kernel), writer.agprPool.size(), writer.states.doubleVgpr)
            futureOccupancy = writer.getOccupancy(kernel["NumThreads"], writer.vgprPool.size() - numVgprAvailable + minNeeded, \
                writer.sgprPool.size(), writer.getLdsSize(kernel), writer.agprPool.size(), writer.states.doubleVgpr)

            if shrinkDb:
                print("currentOccupancy=%u futureOccupancy=%u VGPRs=%u numVgprAvail=%u vgprPerElem=%u" \
                    % (currentOccupancy, futureOccupancy, writer.vgprPool.size(), \
                    numVgprAvailable, minElements*ss.numVgprsPerElement))
            if futureOccupancy > currentOccupancy:
                if shrinkDb:
                    print("warning: %s growing VGPR for GlobalWrite batching - this may bloat VGPR usage" % \
                        (writer.states.kernelName))
                    print("     numVgprAvailable=", numVgprAvailable, \
                        "numVgprsPerElement=", ss.numVgprsPerElement, \
                        "beta=", beta, "gwvw=", gwvw)
            elif gwvw != gwvwOrig:
                ss.gwvw = gwvw # make both representations consistent
                if shrinkDb:
                    print2("info: %s shrank gwvw from %u to %u but kept occupancy same=%u." \
                        % (writer.states.kernelName, gwvwOrig, gwvw, currentOccupancy))

            if numVgprAvailable < minElements*ss.numVgprsPerElement:
                print2("info: growing pool += %d * %d for GlobalWrite\n" \
                    % (minElements,ss.numVgprsPerElement))
                print2(writer.vgprPool.state())
                # tl = []
                # for i in range(0,minElements):
                #     tl.append(self.vgprPool.checkOut(numVgprsPerElement, "grow-pool for GlobalWrite"))
                # for t in tl:
                #     self.vgprPool.checkIn(t)
                writer.vgprPool.growPool(0, minElements, ss.numVgprsPerElement, \
                    "grow-pool for GlobalWrite")
                numVgprAvailable = writer.vgprPool.available()
                print2(writer.vgprPool.state())

        # set atomicW after we potentially resize GWVW
        # atomicW = min(gwvw, kernel["VectorAtomicWidth"])
        atomicW = min(gwvw, writer.getVectorAtomicWidth(kernel))

        # print("NumVgprAvailable", numVgprAvailable)
        if ss.numVgprsPerElement:
            numElementsPerBatch = numVgprAvailable // ss.numVgprsPerElement
        else:
            numElementsPerBatch = len(elements[edgeI]) # max, do 'em all

        # Cap batch size to align on MIWaveTile[0] boundaries (see refineOccupancy).
        if kernel.get("UseSubtileImpl") and kernel.get("EnableMatrixInstruction"):
            miwt0 = kernel["MIWaveTile"][0]
            totalElems = kernel["MIWaveTile"][0] * kernel["MIWaveTile"][1]
            if numElementsPerBatch >= totalElems:
                numElementsPerBatch = totalElems
            elif miwt0 > 1 and numElementsPerBatch >= miwt0:
                numElementsPerBatch = (numElementsPerBatch // miwt0) * miwt0

        # assert(writer.states.numVgprValuC % gwvw == 0) # sanity check

        numElementsPerBatch = numElementsPerBatch if not kernel["NumElementsPerBatchStore"] else min(kernel["NumElementsPerBatchStore"],numElementsPerBatch)

        if shrinkDb:
            print("NumElementsPerBatch=", numElementsPerBatch, "LimitedBySgprs=", ss.cfg.numElementsPerBatchLimitedBySgprs, \
                "WARNING" if ss.cfg.numElementsPerBatchLimitedBySgprs < numElementsPerBatch else "okay")
        if ss.cfg.numElementsPerBatchLimitedBySgprs < numElementsPerBatch:
            numElementsPerBatch = ss.cfg.numElementsPerBatchLimitedBySgprs

        # TODO: Which of DataType or DestDataType is in a better sense? 0114: Check Using DestDataType + HSS
        if (kernel["ProblemType"]["DataType"].isHalf() or kernel["ProblemType"]["DataType"].isBFloat16()):
            # only do an even number of halves - since these share hi/lo pieces of some registers?
            if numElementsPerBatch > 1:
                numElementsPerBatch = int(numElementsPerBatch/2)*2
            elif not kernel["EnableMatrixInstruction"]:
                # (excluding MFMA+LSU case. It can work without an issue)
                # The globalWriteBatch routine below can't handle odd elements per batch
                # and 0 elements per batch is illegal.
                # so if we don't have *GPR resources to handle a larger batch then need
                # to mark overflowedResources rather than generate a kernel that won't work.
                # It might be possible to fix globalWriteBatch to handle this case but these
                # are likely to be low-performing so likely not worth optimizing.
                if shrinkDb:
                    print("WARNING: half requires at least two elements per batch")
                writer.setOverflowedResources(kernel, 3)
        #elif kernel["ProblemType"]["DataType"].is8bitFloat():
        #    if numElementsPerBatch > 1:
        #        numElementsPerBatch = int(numElementsPerBatch/4)*4

        assert numElementsPerBatch > 0, "numElementsPerBatch=0 for %s"%writer.states.kernelName

        #numElementsPerBatch=min(2,numElementsPerBatch) # hack to control number of batches
        # if atomic and (ss.optSingleColVgpr or ss.optSharedColVgpr):
        #     # hack to avoid re-using address vgpr across rows
        #     # atomics need to perform several memory operations
        #     # if the batch spans multiple rows, need multiple address vgpr
        #     # which is not currently supported in the two opt*ColVgpr modes
        #     firstRow = [e for e in elements[edgeI] if e[0]==0 and e[2]==0]
        #     numElementsPerBatch=min(len(firstRow),numElementsPerBatch)

            # Align NEPB to an N-group so CLS can compact.
        numElementsPerBatchPreCLS = numElementsPerBatch
        # Only align for LocalSplitU == 1: useCLS below requires it, so with LSU > 1 the shrink
        # would split the batch without ever forming a CLS loop.
        if kernel["CompactLoopStore"] and not kernel["NumElementsPerBatchStore"] and kernel["LocalSplitU"] == 1:
            numElementsPerBatch = self._skAlignNEPBForCLS(kernel, len(elements[edgeI]), numElementsPerBatch, gwvw, edge)

        numBatches = max(1, ceilDivide(len(elements[edgeI]),numElementsPerBatch))

        numSgprs = ss.cfg.numTempSgprPerBatch + ss.cfg.numMaskSgprPerBatch + ss.cfg.numMaskSgprPerElement * numElementsPerBatch
        if self.usesArrivalFixup(writer, kernel):
            # emitArrival borrows this block once the batches are done.
            numSgprs = max(numSgprs, 4)

        # TODO STREAM-K activation code

        if writer.db["PrintStoreRegisterDb"]:
            print("edgeI", edgeI, "NumBatches", numBatches, "NumElementsPerBatch", numElementsPerBatch, "numVgprsPerElement", ss.numVgprsPerElement, "len(elements[edgeI])", len(elements[edgeI]))
            print("numSgprs=", numSgprs, "sgprPool.size()=", writer.sgprPool.size(), "numTempSgprPerBatch=", ss.cfg.numTempSgprPerBatch,
                "numMaskSgprPerBatch=", ss.cfg.numMaskSgprPerBatch, "numMaskSgprPerElement=", ss.cfg.numMaskSgprPerElement)
            print(writer.sgprPool.state())
        module.addComment1("edge=%d, allocate %u sgpr. perBatchTmpS=%u perBatchMaskS=%u perElementMaskS=%u elementsPerBatch=%u" %
            (edgeI, numSgprs, ss.cfg.numTempSgprPerBatch, ss.cfg.numMaskSgprPerBatch, ss.cfg.numMaskSgprPerElement, numElementsPerBatch))
        #kStr += "// storeStats, %d, %d, %d\n"% (edgeI, numSgprs, numElementsPerBatch)
        # so if we don't have *GPR resources to handle a larger batch then need
        # to mark overflowedResources rather than generate a kernel that won't work.
        with writer.allocTmpSgpr(numSgprs, 2, tag="StreamKCommon_partialsWriteBatch_tmpSgprRes") as tmpSgprRes:
            tmpSgpr = tmpSgprRes.idx
            elementSgprs = tmpSgpr + ss.cfg.numTempSgprPerBatch

            codeAccVgprRead = deepcopy(writer.codes.accVgprRead) if writer.states.serializedStore else None
            # TODO STREAM-K remove this?
            useCodeMulAlpha = kernel["MIArchVgpr"] and alpha and not (kernel["GlobalSplitU"] > 1 or kernel["GlobalSplitU"] == -1)
            if useCodeMulAlpha: # do not set codeAccVgprRead=None if GSU>1
                codeAccVgprRead = None

            # Fold per-batch WS stores into one reused body + countdown.
            from .GlobalWriteBatch import GlobalWriteBatchWriter

            # Linear WS soffset; not bound by clsMaxNIter.
            clsBPB, clsIter, clsM0Step = GlobalWriteBatchWriter.computeCLSLayout(kernel, numBatches, numElementsPerBatch, gwvw, flatWorkspaceWalk=True)
            useCLS = kernel.get("CompactLoopStore", False) and clsIter > 1 \
                and codeAccVgprRead is not None and kernel["LocalSplitU"] == 1 and not edge

            clsLabel = clsCounter = clsM0Base = None
            if useCLS:
                from ..KernelWriterModules import getAccToArchLen
                module.addComment0("SK CLS clsMaxNIter=%u totalAccRegs=%u batchesPerCLSBody=%u" % (GlobalWriteBatchWriter.clsMaxNIter(kernel), getAccToArchLen(kernel), clsBPB))
                module.addComment0("SK CLS auto-adjust: numElementsPerBatch %u -> %u, numBatches=%u" %
                    (numElementsPerBatchPreCLS, numElementsPerBatch, numBatches))
                module.addComment0("SK CLS len(elements)=%u gwvw=%u numVgprsPerElement=%s sgprLimNEPB=%s NEPBS=%s" % (
                    len(elements[edgeI]), gwvw, str(ss.numVgprsPerElement),
                    str(getattr(ss.cfg, "numElementsPerBatchLimitedBySgprs", "?")),
                    str(kernel["NumElementsPerBatchStore"])))
                clsCounter, clsM0Base, clsLabel = self._skCLSLoopOpen(
                    writer, module, tmpSgpr, clsIter, clsM0Step,
                    self._skWsOffsetIncrement(writer, kernel), "SK_Partials_CLS")

            elementsEdge = elements[edgeI]
            for batchIdx in range(clsBPB if useCLS else numBatches):
                elementStartIdx = batchIdx * numElementsPerBatch
                elementStopIdx = min(elementStartIdx + numElementsPerBatch, len(elementsEdge))
                elementsThisBatch = elementsEdge[elementStartIdx:elementStopIdx]
                #print("BATCH[%u/%u]: elements[edgeI][%u:%u] VGPRs=%u" % (batchIdx, numBatches, elementStartIdx, elementStopIdx,numVgprsPerElement ))
                # elementVgprs can be large and should be perfectly tuned to the number of available
                # VGPRS.    We do not want to accidentally overflow and grow the pool here:

                module.add(self.partialsWriteBatch(writer, kernel, ss, batchIdx, alpha, beta, edge, gwvw, atomicW, \
                        elementsThisBatch, writer.vgprs.addrD, writer.vgprs.addrC, \
                        tmpVgpr, cvtVgprStruct, \
                        elementSgprs, tmpSgpr, codeAccVgprRead, \
                        elementStartIdx, clsLoop=useCLS))

            if useCLS:
                self._skCLSLoopClose(writer, module, clsCounter, clsM0Base, clsLabel)
            # delay PreLoopVmcntCase code after globalWrite
            # if self.canOptimizePreLoopLWVmcnt:
            #     kStr += PreLoopVmcntCaseStr

            # Set flag
            module.add(memOrder.releaseFence(writer))
            if self.usesArrivalFixup(writer, kernel):
                module.add(SWaitCnt(dscnt=0, comment="LDS idle before the arrival mailbox"))
            module.add(SBarrier(comment="store all data before setting flag"))

            dynamicArrival = hasDynamicAssignment(kernel) and self.usesArrivalFixup(writer, kernel)
            if dynamicArrival:
                # No per-part flag; emitArrival always branches away.
                # The batch sgprs are dead here, so lend them to it.
                arrivalDone = Label(writer.labels.getNameInc("SK_ArrivalDone"), "")
                module.add(self.emitArrival(writer, kernel, arrivalDone, (tmpSgpr, numSgprs)))
            elif hasDynamicAssignment(kernel):
                # TODO modularize this section into abstract function
                module.add(self.calculatePartialIdx(writer, kernel, tmpSgpr))
                module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr(tmpSgpr), shiftHex=log2(4), comment="flag offset based on partial index"))
                module.add(SAddU32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=Component.WorkAssignment.find(writer).flagsBaseOffset(writer, kernel), comment="Offset flags to come after the work queues"))
            elif hasHybridAssignment(kernel):
                # SK5 hybrid: dispatch on WorkAssignmentMode bit
                # (0 = static SK3 -> use PersistentWorkGroupIndex, 1 = dynamic SK4 -> use calculatePartialIdx).
                sk5FlagStatic = Label(writer.labels.getNameInc("SK5_PartialsFlagStatic"), "")
                sk5FlagDone   = Label(writer.labels.getNameInc("SK5_PartialsFlagDone"), "")
                module.add(SCmpEQU32(src0=sgpr("WorkAssignmentMode"), src1=0,
                                     comment="SK5: mode bit == 0 -> SK3 (static) flag offset"))
                module.add(SCBranchSCC1(labelName=sk5FlagStatic.getLabelName(),
                                        comment="SK5: branch to static flag offset"))
                if self.usesArrivalFixup(writer, kernel):
                    # No per-part flag; emitArrival always branches away.
                    # The batch sgprs are dead here, so lend them to it.
                    arrivalDone = Label(writer.labels.getNameInc("SK_ArrivalDone"), "")
                    module.add(self.emitArrival(writer, kernel, arrivalDone, (tmpSgpr, numSgprs)))
                else:
                    # Dynamic sub-mode flag offset
                    module.add(self.calculatePartialIdx(writer, kernel, tmpSgpr))
                    module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr(tmpSgpr), shiftHex=log2(4),
                                              comment="Hybrid dynamic: flag offset based on partial index"))
                    module.add(SAddU32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=Component.WorkAssignment.find(writer).flagsBaseOffset(writer, kernel),
                                       comment="Hybrid dynamic: offset flags to come after the work queues"))
                    module.add(SBranch(labelName=sk5FlagDone.getLabelName(),
                                       comment="Hybrid: skip static flag offset"))
                # StaticGrid sub-mode flag offset
                module.add(sk5FlagStatic)
                module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr("PersistentWorkGroupIndex"), shiftHex=log2(4),
                                          comment="SK5/SK3: flag offset based on CTA index"))
                module.add(sk5FlagDone)
            else:
                sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
                if writer.isPersistentConstantsToVgprEnabled(kernel):
                    module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
                module.add(self.flagOffset(kernel, tmpSgpr, sgpr(sIdx)))
                writer.releasePersistentConstSgpr(sIdx)

            if not dynamicArrival:
                with writer.allocTmpSgpr(1, tag="StreamKCommon_setFlag_tmpSgprRes") as flagSgprRes:
                    flagSgpr = flagSgprRes.idx
                    skipFlagSet = Label(label=writer.labels.getNameInc("SK_SkipFlagSet"), comment="")
                    module.add(VReadfirstlaneB32(dst=sgpr(flagSgpr), src=vgpr("Serial"), comment="Wave 0 updates flags"))
                    module.add(SCmpEQU32(src0=sgpr(flagSgpr), src1=0, comment="Check for wave 0"))
                    module.add(SCBranchSCC0(labelName=skipFlagSet.getLabelName(), comment="Skip flag set"))
                    module.add(SMovB32(dst=sgpr(flagSgpr), src=1, comment="flag data"))
                    module.add(self.emitFlagStore(writer, src=sgpr(flagSgpr), soffset=sgpr(tmpSgpr), comment="set flag"))
                    module.add(skipFlagSet)
                if memOrder.useSmemFlags():
                    module.add(SWaitCnt(kmcnt=0, comment="wait for flag")) # TODO just for testing

        if arrivalDone is not None:
            module.add(arrivalDone)

        if "Deferred" in endLabel.getLabelName():
            posLabel = writer.labels.getNameInc("PartialsDeferredReturnDir")
            with writer.allocTmpSgpr(3, tag="StreamKCommon_partialsDeferredReturn_tmpSgprInfo") as tmpSgprInfo:
                module.add(SLongBranch(endLabel, tmpSgprInfo, posLabel, comment="jump to end"))
        else:
            module.add(SBranch(labelName=endLabel.getLabelName(), comment="jump to end"))

        # Finish one write path, reset currPreLoopVmcntCase to Undefined
        # self.currPreLoopVmcntCase = PreLoopVmcntCase.Undefined

        return module

    def emitFlagStore(self, writer, src, soffset, comment=""):
        """Write the StreamK completion flag.

        `src` is an SGPR holding the flag value (1 = ready, 0 = reset).
        The caller must select one wave per flag. The VMEM path selects one
        active lane within that wave, restores incoming EXEC, and clobbers SCC.
        gfx950 uses VMEM even when HasScalarStore is available, because
        SMEM stores are not coherent across XCD-split L2.
        """
        module = Module("StreamK emitFlagStore")
        memOrder = Component.StreamKMemoryOrdering.find(writer)
        if writer.states.asmCaps["HasScalarStore"] and memOrder.useSmemFlags():
            module.add(SStoreB32(src=src, base=sgpr("AddressFlags", 2), soffset=soffset,
                                 smem=SMEMModifiers(glc=True), comment=comment))
        else:
            tmpVgpr = writer.vgprPool.checkOut(1, "flagVal")
            module.add(VMovB32(dst=vgpr(tmpVgpr), src=src, comment="move flag value to vgpr"))
            module.add(self.setFlagValue(writer, src=vgpr(tmpVgpr), soffset=soffset, comment=comment))
            writer.vgprPool.checkIn(tmpVgpr)
        return module

    def setFlagValue(self, writer, src, soffset, comment=""):
        """Store a wave-uniform flag value through the first active lane.

        The caller selects one wave per flag. EXEC is restored; SCC is clobbered.
        """
        module = Module("Buffer Store Flag Value")
        memOrder = Component.StreamKMemoryOrdering.find(writer)
        tmpSgprBuffer = writer.sgprPool.checkOutAligned(4, 4, tag="StreamKCommon_setFlagValue_tmpSgprBuffer", preventOverflow=False)
        tmpVgprOff = writer.vgprPool.checkOut(1, "vaddr_off")
        module.add(VMovB32(dst=vgpr(tmpVgprOff), src=0, comment="zero vaddr offset"))
        module.add(SMovB64(dst=sgpr(tmpSgprBuffer, 2), src=sgpr("AddressFlags", 2)))
        module.add(SMovB32(dst=sgpr(tmpSgprBuffer+2), src="BufferOOB"))
        module.add(SMovB32(dst=sgpr(tmpSgprBuffer+3), src="Srd127_96"))
        module.add(self.shiftSrd(writer, tmpSgprBuffer))
        module.add(memOrder.preVolatileVmem(writer, comment="drain xnacks before volatile VMEM store"))
        laneCount = writer.states.laneSGPRCount
        with writer.allocTmpSgpr(laneCount, alignment=laneCount,
                                tag="StreamK_flagStoreExec") as execRegs:
            mask = execRegs.idx
            # Do not rely on duplicate lane writes becoming visible as one publication.
            # EXEC & -EXEC selects the first active lane and keeps an empty EXEC empty.
            module.add(SSubU32(dst=sgpr(mask), src0=0, src1="exec_lo"))
            if laneCount == 2:
                module.add(SSubBU32(dst=sgpr(mask+1), src0=0, src1="exec_hi"))
            andSaveExec = SAndSaveExecMask
            # AND_SAVEEXEC reads the mask before saving EXEC in the same registers.
            module.add(andSaveExec(dst=sgpr(mask, laneCount), src=sgpr(mask, laneCount)))
            module.add(BufferStoreB32(src=src, vaddr=vgpr(tmpVgprOff), saddr=sgpr(tmpSgprBuffer, 4), soffset=soffset,
                                      mubuf=memOrder.flagBufferMubuf(), comment=keepInstrComment(writer, comment)))
            # Complete the flag store before restoring EXEC, including replay.
            module.add(memOrder.releaseFence(writer))
            movExec = SMovMask
            module.add(movExec(dst=EXEC(), src=sgpr(mask, laneCount)))
        writer.vgprPool.checkIn(tmpVgprOff)
        writer.sgprPool.checkIn(tmpSgprBuffer)

        return module

    def getFlagValue(self, writer, dst, soffset, comment=""):
        """Buffer-load primitive for the StreamK flag.

        Used by VMEM flag paths (`StreamKMemoryOrderingDevScopeFences` and
        `StreamKMemoryOrderingGfx9Xcd`) to perform a coherent flag load.
        Default arches read the flag via SMEM in
        `StreamKMemoryOrderingDefault.readFlag` and never call this helper.
        """
        module = Module("Buffer Load Flag Value")
        memOrder = Component.StreamKMemoryOrdering.find(writer)
        # Acquire before the read so this (and every spin re-read) sees device memory.
        module.add(memOrder.acquireFence(writer))
        tmpSgprBuffer = writer.sgprPool.checkOutAligned(4, 4, tag="StreamKCommon_getFlagValue_tmpSgprBuffer", preventOverflow=False)
        tmpVgprOff = writer.vgprPool.checkOut(1, "vaddr_off")
        module.add(VMovB32(dst=vgpr(tmpVgprOff), src=0, comment="zero vaddr offset"))
        module.add(SMovB64(dst=sgpr(tmpSgprBuffer, 2), src=sgpr("AddressFlags", 2)))
        module.add(SMovB32(dst=sgpr(tmpSgprBuffer+2), src="BufferOOB"))
        module.add(SMovB32(dst=sgpr(tmpSgprBuffer+3), src="Srd127_96"))
        module.add(self.shiftSrd(writer, tmpSgprBuffer))
        module.add(memOrder.preVolatileVmem(writer, comment="drain xnacks before volatile VMEM load"))
        module.add(BufferLoadB32(dst=dst, vaddr=vgpr(tmpVgprOff), saddr=sgpr(tmpSgprBuffer, 4), soffset=soffset,
                                 mubuf=memOrder.flagBufferMubuf(),
                                 comment=keepInstrComment(writer, comment)))
        writer.vgprPool.checkIn(tmpVgprOff)
        writer.sgprPool.checkIn(tmpSgprBuffer)

        return module

    def _skWsOffsetIncrement(self, writer, kernel):
        """
        Per-element byte stride of the flat Stream-K workspace (CLS preamble sets `offset = -inc`).
        """
        if kernel["EnableMatrixInstruction"]:
            waveNum = kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1] * kernel["WorkGroup"][2]
        else:
            waveNum = kernel["NumThreads"] // kernel["WavefrontSize"]
        return (kernel["WavefrontSize"] * waveNum) * kernel["StoreVectorWidth"] * writer.states.bpeCinternal

    def _skAlignNEPBForCLS(self, kernel, nElem, numElementsPerBatch, gwvw, edge):
        from .GlobalWriteBatch import GlobalWriteBatchWriter
        return GlobalWriteBatchWriter.alignNEPBForCLS(kernel, nElem, numElementsPerBatch, gwvw, edge)

    def _skCLSLoopOpen(self, writer, module, tmpS01, iterCount, m0Step, increment, labelBase):
        """CLS loop preamble + label + per-iter M0 header. Pair with _skCLSLoopClose around the batch for-loop."""
        clsCounter = writer.sgprPool.checkOut(1, tag="SKCLSLoopCounter", preventOverflow=False)
        clsM0Base  = writer.sgprPool.checkOut(1, tag="SKCLSm0Base", preventOverflow=False)
        module.add(SMovB32(dst=sgpr(clsM0Base), src=0, comment="SK CLS M0 base = 0"))
        module.add(SMovB32(dst=sgpr(clsCounter), src=iterCount, comment="SK CLS loop iter count = %u" % iterCount))
        # Prime offset=-inc so the body's first per-element add lands on 0.
        module.add(SMovB32(dst=sgpr(tmpS01), src=hex((-increment) & 0xFFFFFFFF),
                           comment="Init sgpr offset = -inc (body adds inc first)"))
        clsLabel = Label(writer.labels.getNameInc(labelBase), "")
        module.add(clsLabel)
        module.add(SMovB32(dst=mgpr(0), src=sgpr(clsM0Base),
                           comment="SK CLS M0 = base (v_movrelsd src/dst offset)"))
        module.add(SAddU32(dst=sgpr(clsM0Base), src0=sgpr(clsM0Base), src1=m0Step,
                           comment="SK CLS M0 step = %u (src coef of CLS iter dim)" % m0Step))
        return clsCounter, clsM0Base, clsLabel

    def _skCLSLoopClose(self, writer, module, clsCounter, clsM0Base, clsLabel):
        """CLS loop countdown + branch back. Closes a loop opened by _skCLSLoopOpen."""
        module.add(SSubU32(dst=sgpr(clsCounter), src0=sgpr(clsCounter), src1=1, comment="SK CLS countdown"))
        module.add(SCmpEQU32(src0=sgpr(clsCounter), src1=0, comment="CLS loop done?"))
        # 32-bit backward branch: the CLS body can exceed simm16 for large tiles.
        module.add(writer.longBranchScc0(clsLabel, posNeg=-1, comment="loop while counter != 0"))
        writer.sgprPool.checkIn(clsM0Base)
        writer.sgprPool.checkIn(clsCounter)

    def partialsWriteBatch(self, writer, kernel, ss, batchIdx, applyAlpha, beta, edge, gwvw, atomicW, \
            batchElements, addrD, addrC, \
            tmpVgpr, cvtVgprStruct, batchElementSgprs, tmpSgpr, codeAccVgprRead, \
            elementStartIdx=0, clsLoop=False):
        module = Module("StreamK Common partialsWriteBatch")

        module.addComment0("optSingleColVgpr=%u optSharedColVgpr=%u optSGPRUsage=%s optSrdIncForRow=%u" % \
            (ss.optSingleColVgpr, ss.optSharedColVgpr, ss.optSGPRUsage, ss.optSrdIncForRow))

        if kernel["StoreSyncOpt"]:
            module.add(SSleep(kernel["StoreSyncOpt"] - 1, "optimization: sync and wait"))
            module.add(SBarrier())

        # comment tt1, tt0, vc1, vc0
        # tt = thread tile, vc=vector component
        commentStr = "Partials Write%s%s%s Batch #%u (d1,d0,vc1,vc0) =\n     " \
            % (" Alpha" if applyAlpha else "", " Beta" if beta else "", " Edge" if edge else "", batchIdx)
        for elementIdx in range(0, len(batchElements)):
            element = batchElements[elementIdx]
            commentStr += "(%u,%u,%u,%u:vw%u)" % (element[0], element[1], element[2], element[3], gwvw)
            if elementIdx < len(batchElements)-1:
                commentStr += "; "
        module.addComment2(commentStr)

        # allow expanding vgpr pool for OptNLL
        # preventOverflow = (not isOptNLL)
        # ss.setupStoreElementsForBatch(kernel, gwvw, batchElements, batchElementSgprs, isOptNLL=isOptNLL, isWorkspace=True)
        # elementStartIdx advances the source accumulator base across batches when LocalSplitU > 1.
        ss.setupStoreElementsForBatch(kernel, gwvw, batchElements, batchElementSgprs, isOptNLL=False, factorDim=0, isWorkspace=True, elementStartIdx=elementStartIdx)

        storesIssued = 0
        tmpS01 = tmpSgpr # scratch sgprs

        ########################################
        # calculate addr and masks
        module.addComment1("calc coords, apply mask, and issue loads (if necessary)")
        # On input, coord0 and coord1 are VGPRs computed in the pre-batch code, based
        # on the thread and tid number.    These are ELEMENT offsets from start of tensor C
        # for the top-left corner this thread will write.    These are not changed
        # across all the store loop iters.
        if writer.db["ConservativeWaitCnt"] & 0x10:
            module.add(SBarrier(comment="debug"))
            module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="ConservativeWaitCnt"))
            module.add(SBarrier(comment="debug"))

        if not edge and writer.db["ForceEdgeStores"]>=2:
            module.add(writer.getBomb()) # should not get here
        if edge and writer.db["AssertNoEdge"]:
            module.add(writer.getBomb()) # should not get here

        ## create code Module to push mov vgpr,acc instructions
        # if kernel["StoreCInUnroll"] and not edge:
        #     accVgprRead = Code.Module("movaccVgpr")
        #     self.StoreCUnrollLoadCWaitComment = "waitcnt for LoadC" # this will be used later to identify waitcnt for loadC

        ########################################
        # AccVgpr read
        # if kernel.enabledSetPrioSplitLDS:
        #     kStr += inst("s_setprio", "0", "")
        if codeAccVgprRead is not None and kernel["LocalSplitU"] == 1:
            # Outside CLS, accVgprRead still uses v_movrelsd_2_b32; stale M0
            # would scramble src. clsLoop: header owns M0 — do not reset.
            if kernel.get("CompactLoopStore", False) and not clsLoop:
                module.add(SMovB32(dst=mgpr(0), src=0,
                    comment="reset M0 for v_movrelsd_2_b32 outside CLS loop"))
            regsPerScalar = writer.states.bpeCinternal // writer.states.bpr # register per scalar
            # loop over store instructions within one batch
            for elementIdx in range(0, len(batchElements)):
                # loop over scalars within one store instruction
                for vi in range(0, gwvw):
                    # loop over registers within one scalar
                    for rIdx in range(0, regsPerScalar):
                        # A subtile kernel names the staging register by its absolute
                        # index.  That is the register itself where vgprValuC is 0 for
                        # this block (_partialsNamedAbsolute; deferred: writePartialsCommon,
                        # in place: partialsWriteProcedureInPlace); with MIArchVgpr the
                        # base stays and the WS store below adds it as well.  The
                        # regular path keeps the assembler macro's base.
                        startVgprValuOffset = 0 if kernel.get("UseSubtileImpl") else writer.states.c.startVgprValu
                        holder = ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx - startVgprValuOffset
                        if _partialsNamedAbsolute(kernel):
                            writer.assertNotSpilledDTile(holder, 1, "writePartials accvgpr read")
                        module.add(replaceHolder(codeAccVgprRead.popFirstItem(), holder))
                        # if kernel["StoreCInUnroll"] and not edge:
                        #     tempStr = tempStr.replace("__placeholder__",str(elementIdx*gwvw*regsPerScalar + regsPerScalar*vi + rIdx))
                        #     accVgprRead.addCode(tempStr.replace("ValuC","L2GC"))

            if not kernel["MIArchVgpr"]:
                module.add(SNop(1, "2 wait states required before reading vgpr"))

        ########################################
        # Not Atomic
        ########################################
        # else:
        # edge has v_cndmask so loads or stores may not issue, hard to track vmcnt:
        for elementIdx in range(len(batchElements)):
            for vi in range(gwvw):
                sumIdxV = ss.elementSumIdx[elementIdx] + vi
                # TODO STREAM-K is start value needed now?
                # TODO KUPO!!!!!!!!!!!!!!!!
                # newSumIdxV = sumIdxV - writer.states.c.startVgprValu
                # covers sgemm, gemm_ex(HHS/HSS/BBS/BSS (HPA=T)), int8 (int8x4?)
                if kernel["ProblemType"]["ComputeDataType"].isInt32() or kernel["ProblemType"]["ComputeDataType"].isSingle():
                    if writer.db["ForceExpectedValue"]:
                        module.add(VMovB32(dst=vgpr("ValuC+%u"%sumIdxV), src=writer.db["ValueCExpectedValue"], comment="force expected value"))
                        # module.add(VMovB32(dst=vgpr("ValuC+%u"%newSumIdxV), src=self.debugConfig["ValueCExpectedValue"], comment="force expected value" ))
                    if writer.db["ForceVSerial"]:
                        module.add(VMovB32(dst=vgpr("ValuC+%u"%sumIdxV), src=vgpr("Serial"), comment="force expected value to serial"))
                        # module.add(VMovB32(dst=vgpr("ValuC+%u"%newSumIdxV), src=vgpr("Serial"), comment="force expected value to serial" ))
                    if writer.db["CheckValueC"]:
                        module.add(SMovB32(dst=sgpr(tmpS01), src=writer.db["ValueCExpectedValue"], comment="Move expected value"))
                        module.add(writer.getCmpAssert(writer.asmAssert.eq, vgpr("ValuC+%u"%sumIdxV), sgpr(tmpS01)))

        module.addComment1("apply mask, calc new C and issue writes")

        # if kernel["ProblemType"]["DestDataType"].isBFloat16() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
        #     vgprBf16Temp = tmpCVTVgpr
        #     vgprBf16Mask = vgprBf16Temp + 1
        #     vgprFp32Nan = vgprBf16Temp + 2
        #     vgprBf16Inc = vgprBf16Temp + 3
        #     kStr += inst("v_mov_b32", vgpr(vgprBf16Mask), "0xffff0000", comment="mask for pack two bfloat16 element to 32bit" )
        #     kStr += inst("v_mov_b32", vgpr(vgprFp32Nan), "0x7fff0000", comment="fp32 Nan" )
        #     kStr += inst("v_mov_b32", vgpr(vgprBf16Inc), "0x7fff", comment="rounding bias for bfloat16" )
        if kernel["ProblemType"]["DestDataType"].isBFloat16() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBf16Mask), "0xffff0000", comment="mask for pack two bfloat16 element to 32bit" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp32Nan), "0x7fff0000", comment="fp32 Nan" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBf16Inc), "0x7fff", comment="rounding bias for bfloat16" ))
        elif kernel["ProblemType"]["DestDataType"].isFloat8_fnuz() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8NanInf), "0x207", comment="Nan and +/- inf" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Max), "0x43700000", comment="Fp8 Max value 240 as float32" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Min), "0xc3700000", comment="Fp8 Min value -240 as float32" ))
        elif kernel["ProblemType"]["DestDataType"].isFloat8() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8NanInf), "0x207", comment="Nan and +/- inf" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Max), "0x43E00000", comment="Fp8 Max value 448 as float32" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Min), "0xc3E00000", comment="Fp8 Min value -448 as float32" ))
        elif kernel["ProblemType"]["DestDataType"].isAnyBFloat8() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBF8NanInf), "0x207", comment="Nan and +/- inf" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBF8Max), "0x47600000", comment="BF8 Max value 57344 as float32" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBF8Min), "0xc7600000", comment="BF8 Min value -57344 as float32" ))

        if kernel["EnableMatrixInstruction"]:
            WaveNum = kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1] * kernel["WorkGroup"][2]
        else:
            WaveNum = kernel["NumThreads"] // kernel["WavefrontSize"]

        storeCode = Module("Partials GroupLoadStore")
        # Keep the shared scalar offset updates beside the stores that consume them.
        offsetCode = storeCode if kernel["GroupLoadStore"] else module
        for elementIdx in range(len(batchElements)):
            element = batchElements[elementIdx]
            addrCalc: AddrCalculation = ss.elementAddr[elementIdx]
            addr = addrCalc.addrDVgpr
            # elementSumIdx is an absolute vgpr index (vgprPool checkOut) and
            # chooseGlobalWrite renders it as a raw register: the WS store reads
            # the registers the accumulators were staged in.  A subtile kernel
            # with MIArchVgpr staged them one ValuC base higher (the base cannot
            # be 0 for its block, see _partialsNamedAbsolute), so its store
            # follows them there.
            sumIdx = ss.elementSumIdx[elementIdx]
            if kernel.get("UseSubtileImpl") and not _partialsNamedAbsolute(kernel):
                sumIdx += writer.states.c.startVgprValu
            if _partialsNamedAbsolute(kernel):
                writer.assertNotSpilledDTile(sumIdx, gwvw * (writer.states.bpeCinternal // writer.states.bpr),
                                             "writePartials WS store")
            storeWidth = gwvw  # pitch must match store/load width gwvw, not StoreVectorWidth (differ on source kernels)
            # storeWidth = 2
            increment = (kernel["WavefrontSize"] * WaveNum) * storeWidth * writer.states.bpeCinternal
            if batchIdx == 0 and elementIdx == 0:
                # clsLoop: multiply scratch is tmpS01+1 so the primed WS offset is kept.
                scratchIdx = (tmpS01 + 1) if clsLoop else tmpS01
                tmpSgprRes = ContinuousRegister(idx=scratchIdx, size=1)
                module.add(vectorStaticMultiply(vgpr(addr), vgpr("Serial"), storeWidth * writer.states.bpeCinternal, tmpSgprRes))
                # kStr += inst("v_mul_lo_u32", , "Partials buffer address")
                if clsLoop:
                    offsetCode.add(SAddU32(dst=sgpr(tmpS01), src0=sgpr(tmpS01), src1=increment, comment="Inc sgpr offset"))
                else:
                    offsetCode.add(SMovB32(dst=sgpr(tmpS01), src=0, comment="Init sgpr offset"))
            else:
                # module.addComment1("WavefrontSize={}, WaveNum={}, storeWidth={}, bpeC={}".format(kernel["WavefrontSize"], WaveNum, storeWidth, writer.states.bpeCinternal))
                offsetCode.add(SAddU32(dst=sgpr(tmpS01), src0=sgpr(tmpS01), src1=increment, comment="Inc sgpr offset"))

            # TODO StreamK need this packing code???
            # if self.asmCaps["HasWMMA"] and kernel["EnableMatrixInstructionStore"] and kernel["ProblemType"]["DestDataType"].isHalf() and (not kernel["ProblemType"]["HighPrecisionAccumulate"]):
            #     for vi in range(0, gwvw):
            #         sumIdxV = ss.elementSumIdx[elementIdx] + vi
            #         if vi%2 == 1:
            #             d = ss.elementSumIdx[elementIdx] + vi//2
            #             kStr += inst("v_pack_b32_f16", vgpr(d), vgpr("ValuC+%u"%(sumIdxV-1)), vgpr("ValuC+%u"%sumIdxV), "Pack with neighbor" )

            # if not kernel["StoreRemapVectorWidth"]:
            tmpStoreCode = writer.addStore(kernel, ss, 'WS', addrCalc, sumIdx, tmpS01, edge, wsOffset=sgpr(tmpS01))
            if kernel["GroupLoadStore"]:
                storeCode.add(tmpStoreCode)
            else:
                module.add(tmpStoreCode)
            storesIssued += 1

        module.add(storeCode)

        # return registers to pool:
        lastData = -1
        for elementIdx in range(0, len(batchElements)):
            if not ss.sharedColDVgprs:
                addrCalc: AddrCalculation = ss.elementAddr[elementIdx]
                addrDVgpr = addrCalc.addrDVgpr
                addrCVgpr = addrCalc.addrCVgpr
                writer.vgprPool.checkIn(addrDVgpr)
                if addrCVgpr != addrDVgpr:
                    writer.vgprPool.checkIn(addrCVgpr)

            data = ss.elementData[elementIdx]
            if data != 0:
                if data != lastData:
                    writer.vgprPool.checkIn(data)
                lastData = data

        ss.firstBatch = False
        ss.checkInTempVgprC()

        if writer.states.serializedStore:
            module.add(SNop(0, "1 wait state required when next inst writes vgprs held by previous dwordx4 store inst"))

        # Update the store cnt to preLoopVmcntDict for Case2/3
        # (No need to update for Case0:'Undefined' or Case4:'OrdNLL_B1_Store')
        # TODO STREAM-K Need this?
        # if self.currPreLoopVmcntCase in self.preLoopVmcntDict:
        #     if not self.archCaps["SeparateVscnt"]:
        #         self.preLoopVmcntDict[self.currPreLoopVmcntCase] += storesIssued

        return module

    # ------------------------------------------------------------------
    # Fixup by last arrival on the dynamic path (DynamicWorkQueue, and the
    # dynamic sub-mode of Hybrid).
    #
    # Each part of a split tile writes and releases its partial, then counts
    # in on a per-tile counter in the flag region. The part that completes
    # the count sums the partials and stores the tile, so no part waits on one
    # that may not be dispatched yet. The counter is an s_atomic_inc bounded by
    # SKSplit-1, so the last part wraps it back to 0 and no reset is needed.
    # Summation order: see arrivalStoreBranches.
    # ------------------------------------------------------------------
    # Sgpr holding the number of split tiles on the dynamic path; set by the
    # strategies that have one.
    splitTilesSgpr = None

    def usesArrivalFixup(self, writer, kernel):
        # Only the strategies with a dynamic path split tiles for it. Gating:
        # see usesStreamKArrivalFixup.
        if self.splitTilesSgpr is None:
            return False
        uses = usesStreamKArrivalFixup(kernel["DebugStreamK"],
                                       writer.states.asmCaps["HasSAtomic"],
                                       writer.isPrefetchAcrossPersistentEnabled(kernel))
        # Must match the SupportStreamKArrivalFixup the host splits on.
        _assertAdvertised(kernel, "SupportStreamKArrivalFixup", uses)
        return uses

    def dynamicPartRange(self, writer, kernel):
        """StreamKLocalStart/End of part StreamKPartialIdx of a split tile on the
        dynamic path, once per work item (StreamK::Dynamic::partIterRange()).

        SKSplit parts of SKItersPerWI iterations; the K units (skKGranularity
        iterations each) the padded tile has beyond SKSplit*SKItersPerWI go one
        each to the first parts. Clamped at zero, so an equal-parts split
        (SKSplit*SKItersPerWI covers the tile) decodes as PartialIdx*SKItersPerWI.
        """
        # The host packs uneven parts only for kernels that advertise this decode.
        _assertAdvertised(kernel, "SupportStreamKDynamicUnevenParts", True)
        module = Module("StreamK dynamic part range")
        g = skKGranularity(kernel)
        sExtra = writer.sgprPool.checkOut(1, "skExtraUnits")
        sTmp = writer.sgprPool.checkOut(1, "skPartTmp")
        module.add(SMulI32(dst=sgpr(sExtra), src0=sgpr("SKSplit"), src1=sgpr("SKItersPerWI"),
                           comment="iterations of SKSplit base parts"))
        sIptPad = skPaddedItersPerTile(module, kernel, sTmp, "ItersPerTile")
        module.add(SSubU32(dst=sgpr(sExtra), src0=sgpr(sIptPad), src1=sgpr(sExtra),
                           comment="leftover iterations"))
        module.add(SMaxI32(dst=sgpr(sExtra), src0=sgpr(sExtra), src1=0,
                           comment="none for an equal-parts split"))
        skExtraWgCount(module, kernel, sExtra, sExtra, "leftover K units")
        module.add(SMinU32(dst=sgpr(sTmp), src0=sgpr("StreamKPartialIdx"), src1=sgpr(sExtra),
                           comment="earlier parts with an extra unit"))
        if g > 1:
            module.add(SLShiftLeftB32(dst=sgpr(sTmp), src=sgpr(sTmp), shiftHex=log2(g),
                                      comment="units -> iterations"))
        module.add(SMulI32(dst=sgpr("StreamKLocalStart"), src0=sgpr("StreamKPartialIdx"),
                           src1=sgpr("SKItersPerWI"), comment="PartialIdx * SKItersPerWI"))
        module.add(SAddU32(dst=sgpr("StreamKLocalStart"), src0=sgpr("StreamKLocalStart"),
                           src1=sgpr(sTmp), comment="StreamKLocalStart"))
        module.add(SAddU32(dst=sgpr("StreamKLocalEnd"), src0=sgpr("StreamKLocalStart"),
                           src1=sgpr("SKItersPerWI"), comment="base part end"))
        module.add(SCmpLtU32(src0=sgpr("StreamKPartialIdx"), src1=sgpr(sExtra),
                             comment="part has an extra unit?"))
        module.add(SCSelectB32(dst=sgpr(sTmp), src0=g, src1=0))
        module.add(SAddU32(dst=sgpr("StreamKLocalEnd"), src0=sgpr("StreamKLocalEnd"),
                           src1=sgpr(sTmp), comment="StreamKLocalEnd"))
        module.add(SMinU32(dst=sgpr("StreamKLocalEnd"), src0=sgpr("StreamKLocalEnd"),
                           src1=sgpr("ItersPerTile"), comment="Cap ending iter at ItersPerTile"))
        writer.sgprPool.checkIn(sTmp)
        writer.sgprPool.checkIn(sExtra)
        return module

    def calculatePartialTile(self, writer, kernel, sPartialTile):
        """sPartialTile = index of the current tile among the split (last
        splitTilesSgpr) tiles, counted across batches as in
        _computeNextTileIdentity. Shared by the partial index and the arrival
        counter so they agree."""
        module = Module("StreamK calculatePartialTile")
        module.add(self.computeTotalTiles(writer, kernel, sPartialTile))
        module.add(SSubU32(dst=sgpr(sPartialTile),
                           src0=sgpr(sPartialTile), src1=sgpr(self.splitTilesSgpr),
                           comment="Number of full tiles"))
        module.add(SSubU32(dst=sgpr(sPartialTile),
                           src0=sgpr("StreamKTileIdx"), src1=sgpr(sPartialTile),
                           comment="PartialTile = (TileIdx - #FullTiles)"))
        return module

    def arrivalMailboxHoldsEpilogueLds(self, writer, kernel):
        """Whether the arrival mailbox, LDS[0, WavefrontSize*4), may hold the
        epilogue vectors (bias, scaleAlphaVec, scaleA/B) staged for the store."""
        pt = kernel["ProblemType"]
        staged = (writer.states.useBias == DataDirection.READ
                  or pt["UseScaleAlphaVec"]
                  or pt["UseScaleAB"] == "Vector")
        return bool(staged) and kernel["LdsOffsetBias"] < kernel["WavefrontSize"] * 4

    def emitArrival(self, writer, kernel, arrivalDone, tmpSgprBlock=None):
        """Count this part in on its tile after its partial is released.
        Always branches away: to the storeBranches fixup entry if last, else
        to ``arrivalDone``. The caller drains LDS and barriers first.
        ``tmpSgprBlock``: optional dead (idx, size) scratch block, used
        instead of new sgprs if 2-aligned with at least 4."""
        module = Module("StreamK arrival")
        memOrder = Component.StreamKMemoryOrdering.find(writer)
        fixupEntry = writer.states.skArrivalFixupLabel
        # The last part's store reads the epilogue vectors back from LDS, so
        # wave 0 saves its mailbox slot and restores it on that path.
        saveLds = self.arrivalMailboxHoldsEpilogueLds(writer, kernel)

        # Layout: sAddr (2, aligned) | sTicket | sTmp. All four are dead once
        # the last-part compare is done, so SLongBranchNegative takes its 3
        # scratch sgprs from sAddr on.
        ownSgprs = tmpSgprBlock is None or tmpSgprBlock[1] < 4 or tmpSgprBlock[0] % 2 != 0
        if ownSgprs:
            base = writer.sgprPool.checkOutAligned(4, 2, "Arrival", preventOverflow=False)
        else:
            base = tmpSgprBlock[0]
        sAddr, sTicket, sTmp = base, base + 2, base + 3

        vAddr = writer.vgprPool.checkOut(1, "ArrivalLdsAddr")
        vVal = writer.vgprPool.checkOut(1, "ArrivalVal")
        vSave = writer.vgprPool.checkOut(1, "ArrivalLdsSave") if saveLds else None

        # Same per-wave mailbox slot as the work-queue pop.
        skipAtomic = Label(writer.labels.getNameInc("SK_ArrivalSkipAtomic"), "")
        _emitMailboxAddressAndWave0Skip(writer, module, vAddr, skipAtomic,
                                        scratchSgprs=(sAddr, sAddr + 1))
        # Counter address: AddressFlags + flagsBase + 4 * partialTile.
        module.add(self.calculatePartialTile(writer, kernel, sTmp))
        module.add(SLShiftLeftB32(dst=sgpr(sTmp), src=sgpr(sTmp), shiftHex=log2(4), comment="arrival counter offset"))
        module.add(SAddU32(dst=sgpr(sTmp), src0=sgpr(sTmp),
                           src1=Component.WorkAssignment.find(writer).flagsBaseOffset(writer, kernel),
                           comment="counters come after the work queues"))
        module.add(SAddU32(dst=sgpr(sAddr), src0=sgpr("AddressFlags+0"), src1=sgpr(sTmp)))
        module.add(SAddCU32(dst=sgpr(sAddr+1), src0=sgpr("AddressFlags+1"), src1=0))
        module.add(SSubU32(dst=sgpr(sTicket), src0=sgpr("SKSplit"), src1=1, comment="wrap bound = SKSplit-1"))
        # A returning (glc) scalar atomic runs at the device coherence point
        # (unlike plain SMEM flags, see emitFlagStore), so all XCDs share the
        # counter. The release/acquire fences order the partials.
        module.add(SAtomicInc(dst=sgpr(sTicket), base=sgpr(sAddr, 2), soffset=0,
                              smem=SMEMModifiers(glc=True),
                              comment="arrive: ticket = parts in before us; wraps to 0 on the last"))
        if saveLds:
            saveInst = DSLoadB32(dst=vgpr(vSave), src=vgpr(vAddr), ds=DSModifiers(offset=0),
                                 comment="save the epilogue LDS under the mailbox")
            saveInst.setMemToken(_mailboxLds0Token(writer))
            module.add(saveInst)
        module.add(SWaitCnt(kmcnt=0, comment="wait for arrival ticket"))
        module.add(VMovB32(dst=vgpr(vVal), src=sgpr(sTicket), comment="ticket"))
        # Publish, barrier, every wave reads, barrier: the slot is free after.
        _emitWorkItemMailbox(writer, module, vAddr, vVal, skipAtomic, sWorkItemIdx=sTicket)
        module.add(SSubU32(dst=sgpr(sTmp), src0=sgpr("SKSplit"), src1=1))
        module.add(SCmpEQU32(src0=sgpr(sTicket), src1=sgpr(sTmp), comment="last part in?"))
        writer.vgprPool.checkIn(vVal)

        module.add(writer.longBranchScc0(arrivalDone, posNeg=1, comment="not last: this part is done"))
        if saveLds:
            skipRestore = Label(writer.labels.getNameInc("SK_ArrivalSkipRestore"), "")
            module.add(VReadfirstlaneB32(dst=sgpr(sTmp), src=vgpr("Serial"), comment="Wave 0 restores the mailbox"))
            module.add(SCmpEQU32(src0=sgpr(sTmp), src1=0, comment="Check for wave 0"))
            module.add(SCBranchSCC0(labelName=skipRestore.getLabelName(), comment="Skip restore"))
            restoreInst = DSStoreB32(dstAddr=vgpr(vAddr), src=vgpr(vSave), ds=DSModifiers(offset=0),
                                     comment="restore the epilogue LDS under the mailbox")
            restoreInst.setMemToken(_mailboxLds0Token(writer))
            module.add(restoreInst)
            module.add(SWaitCnt(dscnt=0))
            module.add(skipRestore)
            module.add(SBarrier(comment="mailbox restored before the store reads LDS"))
            writer.vgprPool.checkIn(vSave)
        writer.vgprPool.checkIn(vAddr)
        # Last: every other part released its partial before counting in.
        module.add(memOrder.acquireFence(writer))
        module.add(SLongBranchNegative(fixupEntry, ContinuousRegister(idx=sAddr, size=3),
                                       comment="last: fix the tile up and store it"))
        if ownSgprs:
            writer.sgprPool.checkIn(base)
        return module

    def arrivalStoreBranches(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        """Dynamic-path store branches under the arrival fixup."""
        module = Module("StreamK arrivalStoreBranches")
        # Split tile parts go to writePartials -> emitArrival; the last
        # one returns to SK_ArrivalFixup and falls through to the store.
        skStoreLabel = Label(writer.labels.getNameInc("SK_Store"), "")
        fixupEntry = Label(writer.labels.getNameInc("SK_ArrivalFixup"), "")
        fixupLoop = Label(writer.labels.getNameInc("SK_Fixup"), "")
        writer.states.skArrivalFixupLabel = fixupEntry

        module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
        module.add(writer.longBranchScc0(skPartialsLabel, posNeg=1))
        module.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr("ItersPerTile"), comment="does wg finish tile?"))
        module.add(writer.longBranchScc0(skPartialsLabel, posNeg=1))
        module.add(SBranch(labelName=skStoreLabel.getLabelName(), comment="full tile: regular store"))

        module.add(fixupEntry)
        # Sum in part order, ((p0 + p1) + p2) + ..., so the bits do not
        # depend on which part arrived last. A last part 0 or 1 starts from
        # its accumulators (p0 + p1 == p1 + p0) and adds the other; a later
        # one starts from p0 (overwrite) and re-reads its own partial in
        # turn. SKSplit >= 2 here.
        fixupOwn01 = Label(writer.labels.getNameInc("SK_FixupOwn01"), "")
        sPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
        sFixupLast = writer.sgprPool.checkOut(1, "FixupLast")
        sFixupThird = writer.sgprPool.checkOut(1, "FixupThird")
        module.add(self.calculateFirstPartialIdx(writer, kernel, sPartialIdx))
        module.add(SAddU32(dst=sgpr(sFixupLast), src0=sgpr(sPartialIdx), src1=sgpr("SKSplit"),
                           comment="one past the tile's last partial"))
        module.add(SSubU32(dst=sgpr(sFixupLast), src0=sgpr(sFixupLast), src1=1,
                           comment="the tile's last partial"))
        module.add(SAddU32(dst=sgpr(sFixupThird), src0=sgpr(sPartialIdx), src1=2,
                           comment="the tile's partial 2"))
        module.add(SCmpGeU32(src0=sgpr("StreamKPartialIdx"), src1=2, comment="own part is 0 or 1?"))
        module.add(SCBranchSCC0(labelName=fixupOwn01.getLabelName(),
                                comment="own part 0/1: start from the accumulators"))
        module.add(self.fixupStep(writer, kernel, vectorWidths, elements,
                                  [False], tmpVgpr, cvtVgprStruct, sPartialIdx, overwrite=True))
        module.add(SAddU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=1,
                           comment="then add p1, p2, ..."))
        module.add(SBranch(labelName=fixupLoop.getLabelName(), comment="add the rest in order"))
        module.add(fixupOwn01)
        module.add(SSubU32(dst=sgpr(sPartialIdx), src0=sgpr(sFixupThird), src1=1))
        module.add(SSubU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=sgpr("StreamKPartialIdx"),
                           comment="the other of p0/p1"))
        module.add(fixupLoop)
        module.add(self.fixupStep(writer, kernel, vectorWidths, elements,
                                  [False], tmpVgpr, cvtVgprStruct, sPartialIdx))
        module.add(SAddU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=1,
                           comment="next partial tile index"))
        module.add(SMaxU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=sgpr(sFixupThird),
                           comment="after p0/p1 comes p2"))
        module.add(SCmpLeU32(src0=sgpr(sPartialIdx), src1=sgpr(sFixupLast),
                             comment="done loading partial tiles?"))
        module.add(SCBranchSCC1(labelName=fixupLoop.getLabelName(),
                                comment="Branch to continue fixup loop"))
        writer.sgprPool.checkIn(sFixupThird)
        writer.sgprPool.checkIn(sFixupLast)
        writer.sgprPool.checkIn(sPartialIdx)
        module.add(skStoreLabel)
        return module

    def fixupStep(self, writer, kernel, vectorWidths, elements, edges, tmpVgpr, cvtVgprStruct, sPartialIdx, overwrite=False):
        """Add partial tile ``sPartialIdx`` into the accumulators.

        ``overwrite``: replace the accumulators with the partial instead (the
        first step of a fixed-order sum; see fixupBatch).
        """
        module = Module("StreamK Common fixupStep")
        module.add(self.inputBiasPartials(writer, kernel, sgpr(sPartialIdx), reduce=True))

        fixupLabels = {}
        for edge in edges:
            fixupLabels[edge] = Label(writer.labels.getNameInc("Fixup_E%u" % ( 1 if edge else 0)), comment="")

        # branch if Edge0 or Edge1
        if False in edges and True in edges:
            module.add(writer.checkIsEdge(kernel, tmpSgprInfo, fixupLabels[True], fixupLabels[True]))

        # by now we either jumped to E1 or stayed at E0
        for edge in edges:
            # write label for batch case
            module.add(fixupLabels[edge])

            # PreLoopVmcntCaseStr = ""
            # # not generate Case 2 if StoreCInUnroll with StoreVectorWidth==1 (Case 2 will be same as Case 3)
            # if self.canOptimizePreLoopLWVmcnt:
            #     if edge or (kernel["StoreCInUnroll"] and kernel["StoreVectorWidth"]==1):
            #         self.currPreLoopVmcntCase = PreLoopVmcntCase.OrdNLL_E1_Store
            #     else:
            #         self.currPreLoopVmcntCase = PreLoopVmcntCase.OptNLL_Store
            #     PreLoopVmcntCaseStr = inst("s_mov_b32", sgpr("PreLoopLWVmcntCase"), hex(self.currPreLoopVmcntCase.value), \
            #         "for optimizing next PreLoop LW vmcnt, set to Case%u"%self.currPreLoopVmcntCase.value)
            #     # reset vmcnt if the dict has this key (OptNLL_Store, OrdNLL_E1_Store),
            #     # OrdNLL_B1_Store is excluded
            #     if self.currPreLoopVmcntCase in self.preLoopVmcntDict:
            #         self.preLoopVmcntDict[self.currPreLoopVmcntCase] = 0

            edgeI = edge
            #edgeI = True    # set to True to disable vector stores
            gwvw = vectorWidths[edgeI]

            ########################################
            # Calculate Vgprs for Write Batching
            ########################################

            vectorDataTypes = VectorDataTypes()
            ss = StoreState(writer, kernel, gwvw, edge, True, False, elements[edgeI], vectorDataTypes, dim=0, isWorkspace=True)

            # how many vgprs are needed for zero elements
            # 2 for addressC in vgpr for addition - already checked out
            # 2 for coord0,1 of thread - already checked out
            # 2 for tmp - already checked out

            # 5 = how many vgprs are needed per element (flat)
            #    - 2 for addr
            #    - 3 for GLOBAL_OFFSET_C calculation (can overlap below, therefore max)
            #    - if beta gwvw*rpe for new value
            #    - if atomic 2*rpe for old and cmp values

            # print("numVgprsPerAddr=%u, numVgprsPerDataPerVI=%u, numVgprPerValuC=%u"%(self.ss.cfg.numVgprsPerAddr, self.ss.cfg.numVgprsPerDataPerVI, self.ss.cfg.numVgprPerValuC))
            # numVgprsPerElement = self.ss.cfg.numVgprPerValuC*gwvw + self.ss.cfg.numVgprsPerAddr + int(ceil(self.ss.cfg.numVgprsPerDataPerVI * gwvw))

            # if kernel["GroupLoadStore"] and kernel["ProblemType"]["UseBeta"]:
            #     numVgprsPerElement += self.ss.cfg.numVgprsPerAddr

            #print self.vgprPool.state()
            # Use VGPR up to next occupancy threshold:
            maxVgprs, _ = writer.getMaxRegsForOccupancy(kernel["NumThreads"], writer.vgprPool.size(), writer.sgprPool.size(), \
                writer.getLdsSize(kernel), writer.agprPool.size(), writer.states.doubleVgpr)
            if writer.states.serializedStore: # get aggressive when serializedStore is on; not necessarily exclusive to this parameter
                # len(elements[edgeI])
                # tl = []
                # for i in range(self.vgprPool.size()-self.vgprPool.available(), maxVgprs):
                #     tl.append(self.vgprPool.checkOut(1, "grow-pool up to next occupancy for GlobalWrite"))
                # for t in tl:
                #     self.vgprPool.checkIn(t)
                writer.vgprPool.growPool(writer.vgprPool.size()-writer.vgprPool.available(), maxVgprs, 1, \
                    "grow-pool up to next occupancy for GlobalWrite")
            # align = 1
            # # align adjustment
            # if self.ss.cfg.numVgprsPerAddr > 1:
            #     align = max(align, self.ss.cfg.numVgprsPerAddr)
            # if self.ss.cfg.numVgprPerValuC*gwvw > 1:
            #     align = max(align, self.ss.cfg.numVgprPerValuC*gwvw)
            # if int(ceil(self.ss.cfg.numVgprsPerDataPerVI * gwvw)) > 1:
            #     align = max(align, int(ceil(self.ss.cfg.numVgprsPerDataPerVI * gwvw)))
            numVgprAvailable = writer.vgprPool.availableBlock(ss.numVgprsPerElement, ss.align)

            # Grow the register pool if needed - we need enough regs for at least one element
            # Unfortunate since this means the write logic is setting the VGPR requirement
            # for the entire kernel but at least we have a functional kernel.
            # Before growing the pool, see if we can shrink the write vector width instead?
            # TODO : the vgprSerial is needed for-ever and if we grow here will split the
            # range of the tmps.    Maybe want to move vgprSerial to first vgpr?

            # TODO: Minimum elems for StoreRemap
            # TODO: Which of DataType or DestDataType is in a better sense? 0114: Check Using DestDataType + HSS
            minElements = 1
            if kernel["ProblemType"]["DataType"].isHalf() or kernel["ProblemType"]["DataType"].isBFloat16():
                minElements = 2
            elif kernel["ProblemType"]["DataType"].is8bitFloat():
                minElements = 4
            minNeeded = minElements * ss.numVgprsPerElement

            shrinkDb = 0
            if shrinkDb:
                print("numVgprAvailable=", numVgprAvailable, "minElements=", minElements, "minNeeded=", minNeeded)

            if numVgprAvailable < minNeeded:
                gwvwOrig = gwvw
                currentOccupancy = writer.getOccupancy(kernel["NumThreads"], writer.vgprPool.size(), \
                        writer.sgprPool.size(), writer.getLdsSize(kernel), writer.agprPool.size(), writer.states.doubleVgpr)
                futureOccupancy = writer.getOccupancy(kernel["NumThreads"], writer.vgprPool.size() - numVgprAvailable + minNeeded, \
                        writer.sgprPool.size(), writer.getLdsSize(kernel), writer.agprPool.size(), writer.states.doubleVgpr)

                if shrinkDb:
                    print("currentOccupancy=%u futureOccupancy=%u VGPRs=%u numVgprAvail=%u vgprPerElem=%u" \
                        % (currentOccupancy, futureOccupancy, writer.vgprPool.size(), \
                        numVgprAvailable, minElements*ss.numVgprsPerElement))
                if futureOccupancy > currentOccupancy:
                    if shrinkDb:
                        print("warning: %s growing VGPR for GlobalWrite batching - this may bloat VGPR usage" % \
                            (writer.states.kernelName))
                        print("     numVgprAvailable=", numVgprAvailable, \
                            "numVgprsPerElement=", ss.numVgprsPerElement, \
                            "gwvw=", gwvw)
                elif gwvw != gwvwOrig:
                    ss.gwvw = gwvw # make both representations consistent
                    if shrinkDb:
                        print2("info: %s shrank gwvw from %u to %u but kept occupancy same=%u." \
                            % (writer.states.kernelName, gwvwOrig, gwvw, currentOccupancy))

                if numVgprAvailable < minElements*ss.numVgprsPerElement:
                    print2("info: growing pool += %d * %d for GlobalWrite\n" \
                        % (minElements,ss.numVgprsPerElement))
                    print2(writer.vgprPool.state())
                    # tl = []
                    # for i in range(0,minElements):
                    #     tl.append(self.vgprPool.checkOut(numVgprsPerElement, "grow-pool for GlobalWrite"))
                    # for t in tl:
                    #     self.vgprPool.checkIn(t)
                    writer.vgprPool.growPool(0, minElements, ss.numVgprsPerElement, \
                        "grow-pool for GlobalWrite")
                    numVgprAvailable = writer.vgprPool.available()
                    print2(writer.vgprPool.state())

            # print("NumVgprAvailable", numVgprAvailable)
            if ss.numVgprsPerElement:
                numElementsPerBatch = numVgprAvailable // ss.numVgprsPerElement
            else:
                numElementsPerBatch = len(elements[edgeI]) # max, do 'em all

            # assert(self.numVgprValuC % gwvw == 0) # sanity check

            numElementsPerBatch = numElementsPerBatch if not kernel["NumElementsPerBatchStore"] else min(kernel["NumElementsPerBatchStore"],numElementsPerBatch)

            if shrinkDb:
                print("NumElementsPerBatch=", numElementsPerBatch, "LimitedBySgprs=", ss.cfg.numElementsPerBatchLimitedBySgprs, \
                        "WARNING" if ss.cfg.numElementsPerBatchLimitedBySgprs < numElementsPerBatch else "okay")
            if ss.cfg.numElementsPerBatchLimitedBySgprs < numElementsPerBatch:
                numElementsPerBatch = ss.cfg.numElementsPerBatchLimitedBySgprs

            # TODO: Which of DataType or DestDataType is in a better sense? 0114: Check Using DestDataType + HSS
            if (kernel["ProblemType"]["DataType"].isHalf() or kernel["ProblemType"]["DataType"].isBFloat16()):
                # only do an even number of halves - since these share hi/lo pieces of some registers?
                if numElementsPerBatch > 1:
                    numElementsPerBatch = int(numElementsPerBatch/2)*2
                elif not kernel["EnableMatrixInstruction"]:
                    # (excluding MFMA+LSU case. It can work without an issue)
                    # The globalWriteBatch routine below can't handle odd elements per batch
                    # and 0 elements per batch is illegal.
                    # so if we don't have *GPR resources to handle a larger batch then need
                    # to mark overflowedResources rather than generate a kernel that won't work.
                    # It might be possible to fix globalWriteBatch to handle this case but these
                    # are likely to be low-performing so likely not worth optimizing.
                    if shrinkDb:
                        print("WARNING: half requires at least two elements per batch")
                    writer.setOverflowedResources(kernel, 3)
            #elif kernel["ProblemType"]["DataType"].is8bitFloat():
            #    if numElementsPerBatch > 1:
            #        numElementsPerBatch = int(numElementsPerBatch/4)*4

            assert numElementsPerBatch > 0, "numElementsPerBatch=0 for %s"%writer.states.kernelName

            # if no atomics and no edge, then write whole vectors
            # ERROR commented out in globalWriteELements, causes numVectorsPerBatch to not be int
            # if not edge: # not atomic and
            #    numVectorsPerBatch = numElementsPerBatch / kernel["GlobalWriteVectorWidth"]
            #    #print "    NumVectorsPerBatch", numVectorsPerBatch
            #    numElementsPerBatch = numVectorsPerBatch * kernel["GlobalWriteVectorWidth"]
            # Align NEPB to an N-group so CLS can compact (same as partials).
            numElementsPerBatchPreCLS = numElementsPerBatch
            # Only align for LocalSplitU == 1 (see partialsWriteProcedure): with LSU > 1 useCLS is
            # never set, and the shrink would split the peer-partial loads into several wait rounds.
            if kernel["CompactLoopStore"] and not kernel["NumElementsPerBatchStore"] and kernel["LocalSplitU"] == 1:
                numElementsPerBatch = self._skAlignNEPBForCLS(kernel, len(elements[edgeI]), numElementsPerBatch, gwvw, edge)
            numBatches = max(1, ceilDivide(len(elements[edgeI]),numElementsPerBatch))

            numSgprs = ss.cfg.numTempSgprPerBatch + ss.cfg.numMaskSgprPerBatch + ss.cfg.numMaskSgprPerElement * numElementsPerBatch

            if writer.db["PrintStoreRegisterDb"]:
                print("edgeI", edgeI, "NumBatches", numBatches, "NumElementsPerBatch", numElementsPerBatch, "numVgprsPerElement", ss.numVgprsPerElement, "len(elements[edgeI])", len(elements[edgeI]))
                print ("numSgprs=", numSgprs, "sgprPool.size()=", writer.sgprPool.size(), "numTempSgprPerBatch=", ss.cfg.numTempSgprPerBatch,
                    "numMaskSgprPerBatch=", ss.cfg.numMaskSgprPerBatch, "numMaskSgprPerElement=", ss.cfg.numMaskSgprPerElement)
                print(writer.sgprPool.state())
            module.addComment1("edge=%d, allocate %u sgpr. perBatchTmpS=%u perBatchMaskS=%u perElementMaskS=%u elementsPerBatch=%u" %
                    (edgeI, numSgprs, ss.cfg.numTempSgprPerBatch, ss.cfg.numMaskSgprPerBatch, ss.cfg.numMaskSgprPerElement, numElementsPerBatch))
            #kStr += "// storeStats, %d, %d, %d\n"% (edgeI, numSgprs, numElementsPerBatch)
            # so if we don't have *GPR resources to handle a larger batch then need
            # to mark overflowedResources rather than generate a kernel that won't work.

            with writer.allocTmpSgpr(numSgprs, 2, tag="StreamKCommon_fixupStep_tmpSgprRes") as tmpSgprRes:
                tmpSgpr = tmpSgprRes.idx
                elementSgprs = tmpSgpr + ss.cfg.numTempSgprPerBatch

                codeAccVgprRead = deepcopy(writer.codes.accVgprRead) if writer.states.serializedStore else None
                # codeAccVgprRead = deepcopy(writer.codes.codeAccVgprRead) if writer.states.serializedStore else None
                codeAccVgprWrite = deepcopy(writer.codes.accVgprWrite) if writer.states.serializedStore else None

                module.add(self.computeWorkspaceSrd(writer, kernel, sgpr(sPartialIdx), tmpSgpr))

                # Fold fixup (load / acc / write-back) into one CLS countdown.
                from .GlobalWriteBatch import GlobalWriteBatchWriter
                # Linear WS soffset; strided D-store still uses clsMaxNIter.
                clsBPB, clsIter, clsM0Step = GlobalWriteBatchWriter.computeCLSLayout(kernel, numBatches, numElementsPerBatch, gwvw, flatWorkspaceWalk=True)
                useCLS = kernel.get("CompactLoopStore", False) and clsIter > 1 \
                    and codeAccVgprRead is not None and codeAccVgprWrite is not None \
                    and kernel["LocalSplitU"] == 1 and not edge

                clsLabel = clsCounter = clsM0Base = None
                if useCLS:
                    from ..KernelWriterModules import getAccToArchLen
                    module.addComment0("SK CLS (fixup) clsMaxNIter=%u totalAccRegs=%u batchesPerCLSBody=%u" % (GlobalWriteBatchWriter.clsMaxNIter(kernel), getAccToArchLen(kernel), clsBPB))
                    module.addComment0("SK CLS (fixup) auto-adjust: numElementsPerBatch %u -> %u, numBatches=%u" %
                        (numElementsPerBatchPreCLS, numElementsPerBatch, numBatches))
                    module.addComment0("SK CLS (fixup) len(elements)=%u gwvw=%u numVgprsPerElement=%s sgprLimNEPB=%s NEPBS=%s" % (
                        len(elements[edgeI]), gwvw, str(ss.numVgprsPerElement),
                        str(getattr(ss.cfg, "numElementsPerBatchLimitedBySgprs", "?")),
                        str(kernel["NumElementsPerBatchStore"])))
                    clsCounter, clsM0Base, clsLabel = self._skCLSLoopOpen(
                        writer, module, tmpSgpr, clsIter, clsM0Step,
                        self._skWsOffsetIncrement(writer, kernel), "SK_Fixup_CLS")

                elementsEdge = elements[edgeI]
                for batchIdx in range(clsBPB if useCLS else numBatches):
                    elementStartIdx = batchIdx * numElementsPerBatch
                    elementStopIdx = min(elementStartIdx + numElementsPerBatch, len(elementsEdge))
                    elementsThisBatch = elementsEdge[elementStartIdx:elementStopIdx]
                    #print("BATCH[%u/%u]: elements[edgeI][%u:%u] VGPRs=%u" % (batchIdx, numBatches, elementStartIdx, elementStopIdx,numVgprsPerElement ))
                    # elementVgprs can be large and should be perfectly tuned to the number of available
                    # VGPRS.    We do not want to accidentally overflow and grow the pool here:

                    module.add(self.fixupBatch(writer, kernel, ss, batchIdx, edge, gwvw, \
                            elementsThisBatch, writer.vgprs.addrD, writer.vgprs.addrC, \
                            tmpVgpr, cvtVgprStruct, \
                            elementSgprs, tmpSgpr, codeAccVgprRead, codeAccVgprWrite,
                            elementStartIdx, clsLoop=useCLS, overwrite=overwrite))

                if useCLS:
                    self._skCLSLoopClose(writer, module, clsCounter, clsM0Base, clsLabel)
                # delay PreLoopVmcntCase code after globalWrite
                # if self.canOptimizePreLoopLWVmcnt:
                #     kStr += PreLoopVmcntCaseStr

            # Finish one write path, reset currPreLoopVmcntCase to Undefined
            # self.currPreLoopVmcntCase = PreLoopVmcntCase.Undefined

            # kStr += inst("s_branch", skStoreLabel, "jump to store")

        return module

    def fixupBatch(self, writer, kernel, ss, batchIdx, edge, gwvw, \
            batchElements, addrD, addrC, \
            tmpVgpr, cvtVgprStruct, batchElementSgprs, tmpSgpr, codeAccVgprRead, codeAccVgprWrite,
            elementStartIdx=0, clsLoop=False, overwrite=False):
        module = Module("StreamK Common fixupBatch")

        # overwrite: set each add's destination to -0.0 (0 for integers) first.
        # -0 + x == x bit for bit, so every add path stays unchanged. A register
        # several adds share (packed f16 at gwvw 1) is set once, before the first.
        prefilled = set()
        def prefill(regIdx, numRegs=1, isInt=False, isPackedHalf=False, is64=False):
            if not overwrite:
                return
            for r in range(numRegs):
                if regIdx + r in prefilled:
                    continue
                prefilled.add(regIdx + r)
                if isInt:
                    val = 0
                elif isPackedHalf:
                    val = "0x80008000"
                elif is64:
                    val = "0x80000000" if r % 2 else 0
                else:
                    val = "0x80000000"
                module.add(VMovB32(dst=vgpr("ValuC+%u" % (regIdx + r)), src=val,
                                   comment="fixed-order fixup: start from the first partial"))

        module.addComment0("optSingleColVgpr=%u optSharedColVgpr=%u optSGPRUsage=%s optSrdIncForRow=%u" % \
            (ss.optSingleColVgpr, ss.optSharedColVgpr, ss.optSGPRUsage, ss.optSrdIncForRow))

        if kernel["StoreSyncOpt"]:
            module.add(SSleep(kernel["StoreSyncOpt"] - 1, "optimization: sync and wait"))
            module.add(SBarrier())

        # comment tt1, tt0, vc1, vc0
        # tt = thread tile, vc=vector component
        commentStr = "Fixup%s Batch #%u (d1,d0,vc1,vc0) =\n     " \
            % (" Edge" if edge else "", batchIdx)
        for elementIdx in range(0, len(batchElements)):
            element = batchElements[elementIdx]
            commentStr += "(%u,%u,%u,%u:vw%u)" % (element[0], element[1], element[2], element[3], gwvw)
            if elementIdx < len(batchElements)-1:
                commentStr += "; "
        module.addComment2(commentStr)
        # print(self.kernelName)
        # print(commentStr)

        # allow expanding vgpr pool for OptNLL
        # preventOverflow = True #(not isOptNLL)
        # ss.setupStoreElementsForBatch(kernel, gwvw, batchElements, batchElementSgprs, preventOverflow=preventOverflow, isWorkspace=True)
        ss.setupStoreElementsForBatch(kernel, gwvw, batchElements, batchElementSgprs, False, 0, True, elementStartIdx)

        loadsIssued = 0
        storesIssued = 0
        tmpS01 = tmpSgpr # scratch sgprs

        # laneSGPRC = writer.states.laneSGPRCount
        # always use gwvw for buffer load C for atomic_cmpswap
        # bpm = self.bpeCexternal * atomicW
        # bpm = self.bpeCexternal * gwvw
        # vgprLoadDW = 1*(bpm//4)
        # atomic oparation width. 1 for b32, 2 for b64
        # atomicOpW = (atomicW * self.bpeCexternal) // 4
        # if atomicOpW > 2:
        #     # should not exceeding 2.
        #     atomicOpW = 2

        ########################################
        # calculate addr and masks
        module.addComment1("calc coords, apply mask, and issue loads (if necessary)")
        # On input, coord0 and coord1 are VGPRs computed in the pre-batch code, based
        # on the thread and tid number.    These are ELEMENT offsets from start of tensor C
        # for the top-left corner this thread will write.    These are not changed
        # across all the store loop iters.
        if writer.db["ConservativeWaitCnt"] & 0x10:
            module.add(SBarrier(comment="debug"))
            module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="ConservativeWaitCnt"))
            module.add(SBarrier(comment="debug"))

        if not edge and writer.db["ForceEdgeStores"]>=2:
            module.add(writer.getBomb()) # should not get here
        if edge and writer.db["AssertNoEdge"]:
            module.add(writer.getBomb()) # should not get here

        # atomicAddC = kernel["AtomicAddC"] and not edge

        ## create code Module to push mov vgpr,acc instructions
        # if kernel["StoreCInUnroll"] and not edge:
        #     accVgprRead = Code.Module("movaccVgpr")
        #     self.StoreCUnrollLoadCWaitComment = "waitcnt for LoadC" # this will be used later to identify waitcnt for loadC

        if kernel["EnableMatrixInstruction"]:
            WaveNum = kernel["MIWaveGroup"][0] * kernel["MIWaveGroup"][1] * kernel["WorkGroup"][2]
        else:
            WaveNum = kernel["NumThreads"] // kernel["WavefrontSize"]

        for elementIdx in range(0, len(batchElements)):
            element = batchElements[elementIdx]
            addrCVgpr = ss.elementAddr[elementIdx].addrCVgpr
            # addrDVgpr = ss.elementAddr[elementIdx].addrDVgpr
            addrCalc = ss.elementAddr[elementIdx]
            data = ss.elementData[elementIdx]
            # mask = ss.elementMask[elementIdx]
            # sumIdx = ss.elementSumIdx[elementIdx]
            # d1 = element[0]
            # d0 = element[1]
            # vc1 = element[2]
            vc0 = element[3]

            storeWidth = gwvw  # pitch must match store/load width gwvw, not StoreVectorWidth (differ on source kernels)
            # storeWidth = 2
            increment = (kernel["WavefrontSize"] * WaveNum) * storeWidth * writer.states.bpeCinternal
            if batchIdx == 0 and elementIdx == 0:
                # clsLoop: multiply scratch is tmpS01+1 so the primed WS offset is kept.
                scratchIdx = (tmpS01 + 1) if clsLoop else tmpS01
                tmpS01Res = ContinuousRegister(idx=scratchIdx, size=1)
                module.add(vectorStaticMultiply(vgpr(addrCVgpr), vgpr("Serial"), storeWidth * writer.states.bpeCinternal, tmpS01Res))
                # kStr += inst("v_mul_lo_u32", , "Partials buffer address")
                if clsLoop:
                    module.add(SAddU32(dst=sgpr(tmpS01), src0=sgpr(tmpS01), src1=increment, comment="Inc sgpr offset"))
                else:
                    module.add(SMovB32(dst=sgpr(tmpS01), src=0, comment="Init sgpr offset"))
            else:
                # module.addComment1("WavefrontSize={}, WaveNum={}, storeWidth={}, bpeC={}".format(kernel["WavefrontSize"], WaveNum, storeWidth, writer.states.bpeCinternal))
                module.add(SAddU32(dst=sgpr(tmpS01), src0=sgpr(tmpS01), src1=increment, comment="Inc sgpr offset"))

            module.add(writer.readInput(kernel, ss, 'WS', kernel["ProblemType"]["ComputeDataType"], addrCalc, vc0, data, gwvw, addrCVgpr, sgpr(tmpS01)))
            loadsIssued += 1

        ########################################
        # AccVgpr read
        # if kernel.enabledSetPrioSplitLDS:
        #     kStr += inst("s_setprio", "0", "")
        if codeAccVgprRead is not None and kernel["LocalSplitU"] == 1:
            # Same M0 reset as partials: outside CLS, stale M0 would scramble
            # accVgprRead. clsLoop: header owns M0[9:0] — do not reset.
            if kernel.get("CompactLoopStore", False) and not clsLoop:
                module.add(SMovB32(dst=mgpr(0), src=0,
                    comment="reset M0 for v_movrelsd_2_b32 outside CLS loop"))
            regsPerScalar = writer.states.bpeCinternal // writer.states.bpr # register per scalar
            # loop over store instructions within one batch
            for elementIdx in range(0, len(batchElements)):
                # loop over scalars within one store instruction
                for vi in range(0, gwvw):
                    # loop over registers within one scalar
                    for rIdx in range(0, regsPerScalar):
                        module.add(replaceHolder(codeAccVgprRead.popFirstItem(), ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx - writer.states.c.startVgprValu))
                        # tempStr = str(codeAccVgprRead.popFirstItem())
                        # kStr += tempStr.replace("__placeholder__", str(ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx))
                        # if kernel["StoreCInUnroll"] and not edge:
                        #     tempStr = tempStr.replace("__placeholder__",str(elementIdx*gwvw*regsPerScalar + regsPerScalar*vi + rIdx))
                        #     accVgprRead.addCode(tempStr.replace("ValuC","L2GC"))

            if not kernel["MIArchVgpr"]:
                module.add(SNop(1, "2 wait states required before reading vgpr"))

        ########################################
        # Not Atomic
        ########################################
        # edge has v_cndmask so loads or stores may not issue, hard to track vmcnt:
        interleaveStoreVmcnt = writer.states.interleaveStoreVmcnt and not edge
        for elementIdx in range(0, len(batchElements)):
            for vi in range(0, gwvw):
                sumIdxV = ss.elementSumIdx[elementIdx] + vi
                # covers sgemm, gemm_ex(HHS/HSS/BBS/BSS (HPA=T)), int8 (int8x4?)
                if kernel["ProblemType"]["ComputeDataType"].isInt32() or kernel["ProblemType"]["ComputeDataType"].isSingle():
                    if writer.db["ForceExpectedValue"]:
                        module.add(VMovB32(dst=vgpr("ValuC+%u"%sumIdxV), src=writer.db["ValueCExpectedValue"], comment="force expected value"))
                    if writer.db["ForceVSerial"]:
                        module.add(VMovB32(dst=vgpr("ValuC+%u"%sumIdxV), src=vgpr("Serial"), comment="force expected value to serial"))
                    if writer.db["CheckValueC"]:
                        module.add(SMovB32(dst=sgpr(tmpS01), src=writer.db["ValueCExpectedValue"], comment="Move expected value"))
                        module.add(writer.getCmpAssert(writer.asmAssert.eq, vgpr("ValuC+%u"%sumIdxV), sgpr(tmpS01)))

        ########################################
        # wait for batched load
        if not interleaveStoreVmcnt: # beta and
            module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="wait C"))

            # PreLoop LWVmcnt: When a vmcnt(cnt) is inserted here, means the GlobalLoad for PAP is finished
            # So the preLoopVmcntDict value is meaningless since we no longer need to wait in next PreLoop
            # And this only occurs when beta=true, so case must not be 2 or 3
            # assert self.currPreLoopVmcntCase not in self.preLoopVmcntDict, \
            #     "PreLoopVmcntCase 2 or 3 shouldn't enter the beta true case"

        module.addComment1("apply mask, calc new C and issue writes")

        # if kernel["ProblemType"]["DestDataType"].isBFloat16() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
        #     vgprBf16Temp = tmpCVTVgpr
        #     vgprBf16Mask = vgprBf16Temp + 1
        #     vgprFp32Nan = vgprBf16Temp + 2
        #     vgprBf16Inc = vgprBf16Temp + 3
        #     kStr += inst("v_mov_b32", vgpr(vgprBf16Mask), "0xffff0000", comment="mask for pack two bfloat16 element to 32bit" )
        #     kStr += inst("v_mov_b32", vgpr(vgprFp32Nan), "0x7fff0000", comment="fp32 Nan" )
        #     kStr += inst("v_mov_b32", vgpr(vgprBf16Inc), "0x7fff", comment="rounding bias for bfloat16" )
        if kernel["ProblemType"]["DestDataType"].isBFloat16() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBf16Mask), "0xffff0000", comment="mask for pack two bfloat16 element to 32bit" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp32Nan), "0x7fff0000", comment="fp32 Nan" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBf16Inc), "0x7fff", comment="rounding bias for bfloat16" ))
        elif kernel["ProblemType"]["DestDataType"].isFloat8() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8NanInf), "0x207", comment="Nan and +/- inf" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Max), "0x43E00000", comment="OCP Fp8 Max value 448 as float32" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Min), "0xc3E00000", comment="OCP Fp8 Min value -448 as float32" ))
        elif kernel["ProblemType"]["DestDataType"].isFloat8_fnuz() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8NanInf), "0x207", comment="Nan and +/- inf" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Max), "0x43700000", comment="Fp8 Max value 240 as float32" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprFp8Min), "0xc3700000", comment="Fp8 Min value -240 as float32" ))
        elif kernel["ProblemType"]["DestDataType"].isAnyBFloat8() and kernel["ProblemType"]["HighPrecisionAccumulate"]:
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBF8NanInf), "0x207", comment="Nan and +/- inf" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBF8Max), "0x47600000", comment="BF8 Max value 57344 as float32" ))
            module.add(VMovB32(vgpr(cvtVgprStruct.vgprBF8Min), "0xc7600000", comment="BF8 Min value -57344 as float32" ))

        for elementIdx in range(0, len(batchElements)):
            element = batchElements[elementIdx]
            addr = ss.elementAddr[elementIdx].addrDVgpr
            mask = ss.elementMask[elementIdx]
            addrCalc = ss.elementAddr[elementIdx]
            # d1 = element[0]
            # d0 = element[1]
            # vc1 = element[2]
            vc0 = element[3]
            sumIdx = ss.elementSumIdx[elementIdx]

            # apply in-bounds exec mask
            if edge and not kernel["BufferStore"]:
                module.add(writer.getEdgeMovInstType()(EXEC(), sgpr(mask, writer.states.laneSGPRC), "sgprs -> exec"))
                # kStr += inst("s_mov_b{}".format(wavelen), self.exec, sgpr(mask,laneSGPRC), "sgprs -> exec" )

            # if beta:
            # if GWVW=1 the half path still assumes we have
            # at least two stores so does some combining across VI -
            # for example assuming we can have two elements and can use pk_mul
            # here:
            if interleaveStoreVmcnt: # beta and
                vlcnt = loadsIssued - elementIdx - 1
                # we are waiting for loads to finish, so no need to wait for stores if counted separately
                if writer.states.asmCaps["SeparateVscnt"] or writer.states.asmCaps["SeparateVMcnt"]:
                    vscnt = -1
                    vmComment = "{} = {} - {} - 1".format(vlcnt, loadsIssued, elementIdx)
                else:
                    waitStoreCnt = storesIssued if not kernel["GroupLoadStore"] else 0
                    vscnt = waitStoreCnt
                    vmComment = "{} = {} - {} + {} - 1".format(vlcnt, loadsIssued, elementIdx, waitStoreCnt)

                #print "wmvcnt=", vmcnt
                module.addSpaceLine()
                # if not atomicAddC:
                module.add(SWaitCnt(vlcnt=vlcnt, vscnt=vscnt, comment="wait C (interleaved) {}".format(vmComment)))

                # PreLoop LWVmcnt: When a vmcnt(cnt) is inserted here, means the GlobalLoad for PAP is finished
                # So the preLoopVmcntDict value is meaningless since we no longer need to wait in next PreLoop
                # And this only occurs when beta=true, so case must not be 2 or 3
                # assert self.currPreLoopVmcntCase not in self.preLoopVmcntDict, "PreLoopVmcntCase 2 or 3 shouldn't enter the beta true case"

            for vi in range(0, gwvw):
                dataV = ss.elementData[elementIdx] + int(vi*ss.cfg.numVgprsPerDataPerVI)
                sumIdxV = ss.elementSumIdx[elementIdx] + vi
                if kernel["ProblemType"]["ComputeDataType"].isHalf():
                    if not kernel["ProblemType"]["HighPrecisionAccumulate"]:
                        if writer.states.asmCaps["HasWMMA"] and kernel["EnableMatrixInstructionStore"]:
                            dataV = ss.elementData[elementIdx] + int(vi / 2 * ss.cfg.numVgprsPerDataPerVI)
                            # if (vi % 2) == 0:
                            #         kStr += inst("v_pk_mul_f16", vgpr(dataV), sgpr("Beta"), vgpr(dataV+0), \
                            #                 "%s = C*beta ei=%u vi=%u"%(vgpr(dataV),elementIdx, vi))
                            # else:
                            if (vi % 2) != 0:
                                module.add(VLShiftRightB32(dst=vgpr(dataV), shiftHex=16, src=vgpr(dataV), \
                                    comment="shift 16bit to get next half of packed ValueC"))
                            # dataV+0 = new c = old c*beta + rC
                            prefill(sumIdxV, isPackedHalf=True)
                            module.add(VAddPKF16(dst=vgpr("ValuC+%u"%(sumIdxV)), src0=vgpr(dataV), src1=vgpr("ValuC+%u"%(sumIdxV)), \
                                comment="sum*alpha + C*beta"))
                        elif sumIdxV%2==0 or (not ss.cfg.halfDataRegPerVI and gwvw==1):
                            newSumIdxV = sumIdxV // 2 - writer.states.c.startVgprValu
                            # dataV+0 = new c = old c*beta
                            # kStr += inst("v_pk_mul_f16", vgpr(dataV), sgpr("Beta"), vgpr(dataV+0), \
                            #         "%s = C*beta ei=%u vi=%u"%(vgpr(dataV),elementIdx, vi))
                            # dataV+0 = new c = old c*beta + rC
                            prefill(newSumIdxV, isPackedHalf=True)
                            module.add(VAddPKF16(dst=vgpr("ValuC+%u"%(newSumIdxV)), src0=vgpr(dataV), src1=vgpr("ValuC+%u"%(newSumIdxV)), \
                                comment="sum*alpha + C*beta"))
                        else:
                            pass # add will have been done previously
                    else: # HPA
                        newSumIdxV = sumIdxV - writer.states.c.startVgprValu
                        # dataV+0 = new c = old c*beta + rC
                        # src0 = beta = f32 = opsel 00
                        # src1 = dataV = f16.lo = opsel 10 or 11 depending on even/odd
                        # src2 = sumIdxV = f32 = opsel 00
                        dataCExternal = ss.elementData[elementIdx] + vi//2
                        hi16 = (vi + gwvw*vc0) % 2
                        # TODO try to replace with add? need opsel for f16 src
                        # kStr += inst(self.mixinst, vgpr("ValuC+%u"%sumIdxV), sgpr("Beta"), \
                        # module.add(writer.states.mixinst(dst=vgpr("ValuC+%u"%newSumIdxV), src0=sgpr("Beta"), \
                        #     src1=vgpr(dataCExternal), src2=vgpr("ValuC+%u"%newSumIdxV), \
                        #     vop3=VOP3PModifiers(op_sel=[0,hi16,0], op_sel_hi=[0,1,0]),
                        #     comment="//C*=beta"))
                        prefill(newSumIdxV)
                        module.add(writer.states.mixinst(dst=vgpr("ValuC+%u"%newSumIdxV), src0=1, \
                            src1=vgpr(dataCExternal), src2=vgpr("ValuC+%u"%newSumIdxV), \
                            vop3=VOP3PModifiers(op_sel=[0,hi16,0], op_sel_hi=[0,1,0]),
                            comment="//C*=beta"))
                        # kStr += inst(self.mixinst, vgpr("ValuC+%u"%sumIdxV), 1, \
                        #         vgpr(dataCExternal), vgpr("ValuC+%u"%sumIdxV), \
                        #         "op_sel:[0,%u,0] op_sel_hi:[0,1,0]" % (hi16), \
                        #         "//C*=beta")

                elif kernel["ProblemType"]["ComputeDataType"].isBFloat16():
                    if kernel["ProblemType"]["HighPrecisionAccumulate"]:
                        # dataV+0 = new c = old c*beta + rC
                        # src0 = beta = f32 = opsel 00
                        # src1 = dataV = f16.lo = opsel 10 or 11 depending on even/odd
                        # src2 = sumIdxV = f32 = opsel 00
                        dataCExternal = ss.elementData[elementIdx] + vi//2
                        # if (vi%2) == 1:
                        #     kStr += inst("v_and_b32", vgpr(tmpVgpr), vgpr(dataCExternal), vgpr(vgprBf16Mask), "convert bf16 to fp32")
                        # else:
                        #     kStr += inst("v_lshlrev_b32", vgpr(tmpVgpr), "16", vgpr(dataCExternal), "convert bf16 to fp32" )
                        module.add(VCvtBF16toFP32(dst=vgpr(tmpVgpr), src=vgpr(dataCExternal), vgprMask=vgpr(cvtVgprStruct.vgprBf16Mask), vi=(vi)))
                        newSumIdxV = sumIdxV - writer.states.c.startVgprValu
                        prefill(sumIdxV)
                        module.add(VAddF32(dst=vgpr("ValuC+%u"%sumIdxV), src0=vgpr("ValuC+%u"%sumIdxV), src1=vgpr(tmpVgpr), comment="accum partials"))

                elif kernel["ProblemType"]["ComputeDataType"].isSingle():
                    if kernel["ProblemType"]["DataType"].isInt8():
                        newSumIdxV = sumIdxV - writer.states.c.startVgprValu
                        prefill(newSumIdxV, isInt=True)
                        module.add(VAddU32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(dataV+0), src1=vgpr("ValuC+%u"%newSumIdxV), comment="accum partials"))
                    else:
                        newSumIdxV = sumIdxV - writer.states.c.startVgprValu
                        prefill(newSumIdxV)
                        module.add(VAddF32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr("ValuC+%u"%newSumIdxV), src1=vgpr(dataV+0), comment="accum partials"))

                elif kernel["ProblemType"]["ComputeDataType"].isInt32():
                    newSumIdxV = sumIdxV - writer.states.c.startVgprValu
                    # assume we will need to replace v_mac_f32 with v_add_u32 and s_mul_lo_i32
                    # v_mad_i32_i24
                    prefill(newSumIdxV, isInt=True)
                    module.add(VAddU32(dst=vgpr("ValuC+%u"%newSumIdxV), src0=vgpr(dataV+0), src1=vgpr("ValuC+%u"%newSumIdxV), comment="accum partials"))

                elif kernel["ProblemType"]["ComputeDataType"].isDouble():
                    newSumIdxV = sumIdxV * 2 - writer.states.c.startVgprValu
                    # dataV+0 = new c = old c*beta
                    prefill(newSumIdxV, 2, is64=True)
                    module.add(VAddF64(dst=vgpr("ValuC+%u"%(newSumIdxV),2), src0=vgpr("ValuC+%u"%(newSumIdxV),2), src1=vgpr(dataV+0,2), comment="accum partials"))

                # single precision complex
                elif kernel["ProblemType"]["ComputeDataType"].isSingleComplex():
                    newSumIdxV = sumIdxV * 2 - writer.states.c.startVgprValu
                    prefill(newSumIdxV, 2)
                    module.add(VAddF32(dst=vgpr("ValuC+%u"%(newSumIdxV)), src0=vgpr("ValuC+%u"%(newSumIdxV)), src1=vgpr(dataV+0), comment="accum partials real"))
                    module.add(VAddF32(dst=vgpr("ValuC+%u"%(newSumIdxV+1)), src0=vgpr("ValuC+%u"%(newSumIdxV+1)), src1=vgpr(dataV+1), comment="accum partials imag"))

                # double precision complex
                elif kernel["ProblemType"]["ComputeDataType"].isDoubleComplex():
                    newSumIdxV = sumIdxV * 4 - writer.states.c.startVgprValu
                    prefill(newSumIdxV, 4, is64=True)
                    module.add(VAddF64(dst=vgpr("ValuC+%u"%(newSumIdxV+0),2), src0=vgpr("ValuC+%u"%(newSumIdxV+0),2), src1=vgpr(dataV+0,2), comment="accum partials real"))
                    module.add(VAddF64(dst=vgpr("ValuC+%u"%(newSumIdxV+2),2), src0=vgpr("ValuC+%u"%(newSumIdxV+2),2), src1=vgpr(dataV+2,2), comment="accum partials imag"))

        ########################################
        # AccVgpr write
        # if kernel.enabledSetPrioSplitLDS:
        #     kStr += inst("s_setprio", "0", "")
        if codeAccVgprWrite is not None and kernel["LocalSplitU"] == 1:
            # CLS write-back: move M0[9:0] (read) up to M0[25:16] (write dst); keep vreg src at 0.
            if kernel.get("CompactLoopStore", False):
                if clsLoop:
                    module.add(SLShiftLeftB32(dst=mgpr(0), src=mgpr(0), shiftHex=16,
                        comment="M0[9:0] -> M0[25:16]: drive v_movrelsd_2_b32 dst (acc) index"))
                else:
                    module.add(SMovB32(dst=mgpr(0), src=0,
                        comment="reset M0 for v_movrelsd_2_b32 outside CLS loop"))
            regsPerScalar = writer.states.bpeCinternal // writer.states.bpr # register per scalar
            # loop over store instructions within one batch
            for elementIdx in range(0, len(batchElements)):
                # loop over scalars within one store instruction
                for vi in range(0, gwvw):
                    # loop over registers within one scalar
                    for rIdx in range(0, regsPerScalar):
                        module.add(replaceHolder(codeAccVgprWrite.popFirstItem(), ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx - writer.states.c.startVgprValu))
                        # tempStr = str(codeAccVgprWrite.popFirstItem())
                        # kStr += tempStr.replace("__placeholder__", str(ss.elementSumIdx[elementIdx]*regsPerScalar + regsPerScalar*vi + rIdx))
                        # if kernel["StoreCInUnroll"] and not edge:
                        #     tempStr = tempStr.replace("__placeholder__",str(elementIdx*gwvw*regsPerScalar + regsPerScalar*vi + rIdx))
                        #     accVgprRead.addCode(tempStr.replace("ValuC","L2GC"))

            # Multi-batch body: restore M0[9:0] for the next accVgprRead.
            if kernel.get("CompactLoopStore", False) and clsLoop:
                module.add(SLShiftRightB32(dst=mgpr(0), src=mgpr(0), shiftHex=16,
                    comment="M0[25:16] -> M0[9:0]: restore acc src index for next batch's read"))

            if not kernel["MIArchVgpr"]:
                module.add(SNop(1, "2 wait states required before reading vgpr"))

        # if self.db["CheckStoreC"]>=0:
        #     useBuffer = kernel["BufferStore"]
        #     # Note - CheckStoreC won't work for EDGE store cases since they load 0 for OOB, would need more sophisticated check
        #     # Note - TODO- CheckStoreC also won't work for StoreRemap
        #     kStr += inst("s_waitcnt", "vmcnt(0)", "CheckStoreC, wait for stores to complete" )
        #     if self.archCaps["SeparateVscnt"]:
        #         kStr += inst("s_waitcnt_vscnt", -2, "0", "writes")
        #     for elementIdx in range(0, len(batchElements)):
        #         addr = ss.elementAddr[elementIdx].addrDVgpr
        #         sumIdx = ss.elementSumIdx[elementIdx]

        #         bps = kernel["ProblemType"]["DestDataType"].numBytes() * gwvw
        #         if kernel["BufferStore"]:
        #             addr0 = vgpr(addr)
        #             addr1 = sgpr("SrdC", 4)
        #         else:
        #             addr0 = vgpr(addr,2)
        #             addr1 = ""

        #         if kernel["ProblemType"]["DestDataType"].isHalf() or kernel["ProblemType"]["DestDataType"].isBFloat16():
        #             if not kernel["ProblemType"]["HighPrecisionAccumulate"]:
        #                 kStr += self.chooseGlobalRead(useBuffer, bps, sumIdx//2, \
        #                                     addr0, addr1, soffset=0, offset=0, extraFields="", dtlNoDestVgpr=False, hi16=sumIdx%2).toStr()
        #             else:
        #                 kStr += self.chooseGlobalRead(useBuffer, bps, sumIdx, \
        #                                     addr0, addr1, soffset=0, offset=0, extraFields="", dtlNoDestVgpr=False, hi16=0).toStr()
        #         elif kernel["ProblemType"]["DestDataType"].isInt32() or kernel["ProblemType"]["DestDataType"].isSingle():
        #             kStr += self.chooseGlobalRead(useBuffer, bps, sumIdx, \
        #                                 addr0, addr1, soffset=0, offset=0, extraFields="", dtlNoDestVgpr=False).toStr()
        #         elif kernel["ProblemType"]["DestDataType"].isDouble() or kernel["ProblemType"]["DestDataType"].isSingleComplex() :
        #             kStr += self.chooseGlobalRead(useBuffer, bps, sumIdx*2, \
        #                                 addr0, addr1, soffset=0, offset=0, extraFields="", dtlNoDestVgpr=False).toStr()
        #         elif kernel["ProblemType"]["DestDataType"].isDoubleComplex():
        #             kStr += self.chooseGlobalRead(useBuffer, bps, sumIdx*4, \
        #                                 addr0, addr1, soffset=0, offset=0, extraFields="", dtlNoDestVgpr=False).toStr()
        #     kStr += inst("s_waitcnt", "vmcnt(0)", "CheckStoreC, wait for stores to complete" )
        #     if self.archCaps["SeparateVscnt"]:
        #         kStr += inst("s_waitcnt_vscnt", -2, "0", "writes")

        #     # Add checks for expected values:
        #     kStr += inst("s_mov_b32", sgpr(tmpS01), self.db["CheckStoreC"], "expected value")
        #     for elementIdx in range(0, len(batchElements)):
        #         sumIdx = ss.elementSumIdx[elementIdx]
        #         # Need to fix for other types:
        #         assert (kernel["ProblemType"]["DestDataType"].isSingle() or kernel["ProblemType"]["DestDataType"].isInt32())
        #         kStr += self.assert_eq(vgpr(sumIdx), sgpr(tmpS01))


        if edge and (not kernel["BufferStore"]): # atomic or
            # subsequent batch must start with full exec mask
            # BufferStore doesn't need exec since it used buffer range checking when
            # possible
            module.add(self.getEdgeMovInstType()(EXEC(), -1, "full mask -> exec"))

        if writer.db["ConservativeWaitCnt"] & 0x40:
            module.add(SBarrier(comment="debug"))
            module.add(SWaitCnt(vlcnt=0, vscnt=0, comment="ConservativeWaitCnt"))
            module.add(SBarrier(comment="debug"))

        ########################################
        # End Not Atomic
        ########################################

        # return registers to pool:
        lastData = -1
        for elementIdx in range(0, len(batchElements)):
            if not ss.sharedColDVgprs:
                addrCalc: AddrCalculation = ss.elementAddr[elementIdx]
                addrDVgpr = addrCalc.addrDVgpr
                addrCVgpr = addrCalc.addrCVgpr
                writer.vgprPool.checkIn(addrDVgpr)
                if addrCVgpr != addrDVgpr:
                    writer.vgprPool.checkIn(addrCVgpr)

            data = ss.elementData[elementIdx]
            if data != 0:
                if data != lastData:
                    writer.vgprPool.checkIn(data)
                lastData = data

        ss.firstBatch = False
        ss.checkInTempVgprC()

        if writer.states.serializedStore:
            module.add(SNop(0, "1 wait state required when next inst writes vgprs held by previous dwordx4 store inst"))

        # Update the store cnt to preLoopVmcntDict for Case2/3
        # (No need to update for Case0:'Undefined' or Case4:'OrdNLL_B1_Store')
        # if self.currPreLoopVmcntCase in self.preLoopVmcntDict:
        #     if not self.archCaps["SeparateVscnt"]:
        #         self.preLoopVmcntDict[self.currPreLoopVmcntCase] += storesIssued

        return module
    
    def stridedBatchOrGeneralBatch(self, writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel):
        module = Module("StreamK stridedBatchOrGeneralBatch")
        if kernel["ProblemType"]["SupportUserArgs"]:
            writer.cmpNamedArgTypeEq(module, 3, "ArgType == 3 for General Batched GEMM")
            module.add(SCBranchSCC0(labelName=stridedBatchedGemmLoad.getLabelName())) 
            # Check for StreamK Kernel when ArgType == 3 (General Batched GEMM)
            # AddressFlags == 0, then parallel reduction in StreamK and SrdC/D is not dereferenced as pointer array
            # AddressFlags != 0, then not parallel reduction in StreamK and SrdC/D is dereferenced as pointer array                   
            module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
            module.add(SCBranchSCC0(labelName=generalBatchedGemmLoad.getLabelName()))
        return module

    @abc.abstractmethod
    def initializeSrdAddressFlagsCheck(self, GeneralBatchedGemmSrdInitiation):
        pass

    @abc.abstractmethod
    def routeToGeneralBatchedOrStridedBatched(self, writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel):
        pass

    @abc.abstractmethod
    def kernelEnd(self, writer, kernel):
        pass


class StreamKTwoTileDPFirst(StreamK):
    kernel = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "StaticGrid"}
    emitsParallelReductionSgprAliases = True
    borrowsSrdWsInEpilogue = True
    emitsWorkspaceReductionBpe = True
    requiresWorkspaceReductionStorePath = True
    supportsSubtileImpl = True


    def initializePartition(self, writer, kernel):
        module = Module("StreamK static partition")
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)
        # Two-tile SK (DP first)
        # Do DP tiles before SK
        skInitDone = Label("SK_InitDone", "")

        # Choose reduction strategy
        # If synchronizer buffer exists, then do single-kernel stream-k fixup step with tree reduction
        # If there's no synchronizer, parallel reduction is done in a post-kernel
        skSplitInit = Label("SK_SplitInit", "")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        module.add(SCBranchSCC0(labelName=skSplitInit.getLabelName(), comment="Jump to single kernel init"))

        ################
        # Parallel reduction init
        ################
        # WGsPerTile = skTiles (would be WGsPerTile = grid / tiles)
        # tile = Idx / WGsPerTile
        # partialIndex = Idx % WGsPerTile
        stmpTileIdx = writer.sgprPool.checkOut(1, "TileIdx")
        stmpPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        # SkSplit aliases a reusable SGPR when persistent constants live in VGPRs.
        # Keep the restored split count live through partition and remainder setup.
        sSplit = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSplit), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
        module.add(scalarUInt32DivideAndRemainder(qReg=stmpTileIdx, dReg=sIdx, divReg=sSplit, rReg=stmpPartialIdx, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, comment="TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile"))
        writer.releasePersistentConstSgpr(sIdx)
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)

        # if (partialIdx < extraIters) then (skIter = partialIdx * (itersPerWG + 1)) else (skIter = partialIdx * itersPerWG + extraIters)
        skHasExtraLabel = Label("SK_HasExtra", "")
        skDoneExtraLabel = Label("SK_DoneExtra", "")

        # PartialIdx = itersPerTile % skSplit (skSplit is passed as SkSplit)
        # extraIters = ItersPerTile - SkSplit * skItersPerWG
        sSkExtraIters = writer.sgprPool.checkOut(1, "extraIters")
        sIpw = writer.acquirePersistentConstSgpr(kernel, "SKItersPerWG")
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpw), src=vgpr(writer.states.persistentConstVgprs["SKItersPerWG"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        # Both the leftover and the tile offset below are flat-space, and the
        # flat space counts tiles padded to a whole scale epoch.
        gPad = skKGranularity(kernel)
        sIptPadTmp = writer.sgprPool.checkOut(1, "skPaddedIters") if gPad > 1 else None
        sIptPad = skPaddedItersPerTile(module, kernel, sIptPadTmp, sIpt)
        module.add(SMulI32(dst=sgpr(sSkExtraIters), src0=sgpr(sSplit), src1=sgpr(sIpw)))
        writer.releasePersistentConstSgpr(sSplit)
        module.add(SSubU32(dst=sgpr(sSkExtraIters), src0=sgpr(sIptPad), src1=sgpr(sSkExtraIters), comment="extraIters = itersPerTile - SkSplit * skItersPerWG"))

        module.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr(stmpPartialIdx), src1=sgpr(sIpw), comment="StreamK starting iteration (case: after extra iters)"))
        # Same quantum as the static mappings: the leftover is whole epochs, so
        # it is the epoch count that decides how many workgroups carry an extra
        # one, and each of those carries g iterations rather than one.
        g = skKGranularity(kernel)
        sExtraTmp = writer.sgprPool.checkOut(1, "skExtraEpochs") if g > 1 else None
        sExtraWgs = skExtraWgCount(module, kernel, sExtraTmp, sSkExtraIters,
                                   "extra epochs = leftover iters / granularity")
        module.add(SCmpLtU32(src0=sgpr(stmpPartialIdx), src1=sgpr(sExtraWgs), comment="Check if WG gets an extra iteration"))
        module.add(SCBranchSCC1(labelName=skHasExtraLabel.getLabelName(), comment="Has extra iter"))
        # No extra
        module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(sSkExtraIters), comment="This WG does not have an extra iteration"))
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"), src1=sgpr(sIpw), comment="StreamK ending iteration (case: after extra iters)"))
        module.add(SBranch(labelName=skDoneExtraLabel.getLabelName(), comment="Done init for parallel reduction"))
        # Has extra
        module.add(skHasExtraLabel)
        if g > 1:
            module.add(SLShiftLeftB32(dst=sgpr(sExtraTmp), src=sgpr(stmpPartialIdx),
                                      shiftHex=log2(g), comment="partialIdx epochs -> iterations"))
        module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(sExtraTmp if g > 1 else stmpPartialIdx), comment="This WG has an extra iteration"))
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"), src1=sgpr(sIpw), comment="StreamK ending iteration (case: after extra iters)"))
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=g, comment="StreamK ending iteration (case: after extra iters)"))
        module.add(skDoneExtraLabel)
        if sExtraTmp is not None:
            writer.sgprPool.checkIn(sExtraTmp)
        writer.releasePersistentConstSgpr(sIpw)
        # Offset to tile
        module.add(SMulI32(dst=sgpr(stmpTileIdx), src0=sgpr(stmpTileIdx), src1=sgpr(sIptPad), comment="Tile offset = tilesIdx * itersPerTile"))
        if sIptPadTmp is not None:
            writer.sgprPool.checkIn(sIptPadTmp)
        writer.releasePersistentConstSgpr(sIpt)
        module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(stmpTileIdx), comment="Offset to correct tile"))
        module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(stmpTileIdx), comment="Offset to correct tile"))
        # Save partial idx for later
        module.add(SMovB32(dst=sgpr("SkPartialIdx"), src=sgpr(stmpPartialIdx), comment="Save partial idx for SrdD calculation"))
        # Done init
        module.add(SBranch(labelName=skInitDone.getLabelName(), comment="Done init for parallel reduction"))

        # # Save PratialIdx for later, skExtraIters is unused for partial reduction
        # module.add(SMovB32(dst=sgpr("skExtraIters"), src=sgpr(stmpPartialIdx), comment="Save partial idx for SrdD calculation"))
        # # PersistentIteration = tile * itersPerTile + itersPerWG * partialIndex
        # module.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr(stmpTileIdx), src1=sgpr("ItersPerTile"), comment="Tile offset = tilesIdx * itersPerTile"))
        # module.add(SMulI32(dst=sgpr(stmpPartialIdx), src0=sgpr("SKItersPerWG"), src1=sgpr(stmpPartialIdx), comment="Offset within tile = itersPerWG * partialIdx"))
        # module.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"), src1=sgpr(stmpPartialIdx), comment="PersistentIteration = tileIdx * itersPerTile + partialIdx * itersPerWG"))
        # # if itersPerWG * partialIndex > itersPerTile jump to end
        # module.add(SCmpLtU32(src0=sgpr(stmpPartialIdx), src1=sgpr("ItersPerTile"), comment="Make sure there's work to do"))
        # module.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))
        # # PersistentIterationEnd = PersistentIteration + itersPerWG
        # module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"), src1=sgpr("SKItersPerWG"), comment="PersistentIterationEnd = PersistentIteration + itersPerWG"))
        # # tileEnd = (tile + 1) * itersPerTile
        # module.add(SAddU32(dst=sgpr(stmpTileIdx), src0=sgpr(stmpTileIdx), src1=1, comment="Find end of tile"))
        # module.add(SMulI32(dst=sgpr(stmpTileIdx), src0=sgpr(stmpTileIdx), src1=sgpr("ItersPerTile"), comment="Find end of tile"))
        # # PersistentIterationEnd = min(PersistentIterationEnd, tileEnd)
        # # TODO SMin instruciton
        # module.add(SCmpLtU32(src0=sgpr("PersistentIterationEnd"), src1=sgpr(stmpTileIdx), comment="PersistentIterationEnd = min(PersistentIterationEnd, tileEnd)"))
        # module.add(SCSelectB32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(stmpTileIdx), comment="Set start iter"))
        # # Done init
        # module.add(SBranch(labelName=skInitDone.getLabelName(), comment="Done init for parallel reduction"))
        module.add(skSplitInit)
        writer.sgprPool.checkIn(sSkExtraIters)
        writer.sgprPool.checkIn(stmpPartialIdx)
        writer.sgprPool.checkIn(stmpTileIdx)

        ################
        # Tree reduction init
        ################
        sIdx = writer.acquirePersistentConstSgpr(kernel, "PersistentWorkGroupIndex")
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIdx), src=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        # Flat-space again, for both the DP start and the SK section length:
        # padded tiles (computeTotalIters pads the total to match).
        gPad = skKGranularity(kernel)
        sIptPadTmp = writer.sgprPool.checkOut(1, "skPaddedIters") if gPad > 1 else None
        sIptPad = skPaddedItersPerTile(module, kernel, sIptPadTmp, sIpt)
        module.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr(sIdx), src1=sgpr(sIptPad), comment="DP starting iteration (case: DP work to do)"))
        writer.releasePersistentConstSgpr(sIdx)
        with writer.allocTmpSgpr(1, tag="TotalIters") as sTmpRes:
            sTmp = sTmpRes.idx
            module.add(self.computeTotalIters(writer, kernel, sTmp))
            module.add(SMovB32(dst=sgpr("PersistentIterationEnd"), src=sgpr(sTmp), comment="DP ending iteration (case: only DP work to do)"))
            sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
            if skConstsInVgprs:
                module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
            module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr(sSkt), src1=sgpr(sIptPad), comment="Total SK iters"))
            writer.releasePersistentConstSgpr(sSkt)
            module.add(SCmpLtU32(src0=sgpr(sTmp), src1=sgpr("PersistentIterationEnd"), comment="Check if there are DP tiles to do"))
        if sIptPadTmp is not None:
            writer.sgprPool.checkIn(sIptPadTmp)
        writer.releasePersistentConstSgpr(sIpt)
        module.add(SCBranchSCC1(labelName=skInitDone.getLabelName(), comment="Done init"))

        # If there are no DP tiles to do, regular SK init.
        # When skGrid % skTiles == 0, extras are distributed within each tile;
        # otherwise the historical global first-E mapping.
        with writer.allocTmpSgpr(1, tag="extraIters") as extraItersRes, \
             writer.allocTmpSgpr(2, alignment=1, tag="SKIter") as skIterRes:
            sSkExtraIters = extraItersRes.idx
            sIter = skIterRes.idx
            module.add(self.skExtraIters(writer, kernel, sSkExtraIters, sIter)) # sIter used as tmp
            self.skAssignIters(writer, kernel, module, sSkExtraIters, sIter, skConstsInVgprs)
        sTmp = writer.sgprPool.checkOut(1, "TotalSKIters")
        sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
        # Flat-space length of the SK section, so padded tiles: a cap computed
        # from the real count would fall short of the last workgroup's range and
        # leave it ending inside its tile, which makes it write a partial and
        # wait for a finisher that does not exist.
        with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sIptPad:
            module.add(SMulI32(dst=sgpr(sTmp), src0=sgpr(sSkt), src1=sgpr(sIptPad), comment="Total SK iters"))
        writer.releasePersistentConstSgpr(sSkt)
        writer.releasePersistentConstSgpr(sIpt)
        module.add(SMinU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(sTmp), comment="Cap ending iter at total SK iters"))
        writer.sgprPool.checkIn(sTmp)

        module.add(skInitDone)
        # check if this WG has no work to do
        with writer.allocTmpSgpr(1, tag="TotalIters") as sTmpRes:
            sTmp = sTmpRes.idx
            module.add(self.computeTotalIters(writer, kernel, sTmp))
            module.add(SCmpLtU32(src0=sgpr("PersistentIteration"), src1=sgpr(sTmp), comment="Make sure there's work to do"))
        module.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))

        return module


    def nextStaticCursor(self, writer, kernel, sTmp):
        module = Module("StreamK next static partition")
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)
        skUpdateDone = Label("SK_UpdateDone", "")

        # Choose reduction strategy
        skSplitUpdate = Label("SK_SplitUpdate", "")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        module.add(SCBranchSCC0(labelName=skSplitUpdate.getLabelName(), comment="Jump to single kernel update"))
        # Parallel reduction doesn't cross tile boundaries, move to end
        module.add(SMovB32(dst=sgpr(sTmp+1), src=sgpr("PersistentIterationEnd"), comment="Parallel reduction, work contained to single partial tile"))
        # Done update
        module.add(SBranch(labelName=skUpdateDone.getLabelName(), comment="Done update for parallel reduction"))
        module.add(skSplitUpdate)

        module.add(self.computeTotalTiles(writer, kernel, sTmp+3))
        sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sSkt), src=vgpr(writer.states.persistentConstVgprs["skTiles"])))
        module.add(SSubU32(dst=sgpr(sTmp+3), src0=sgpr(sTmp+3), src1=sgpr(sSkt), comment="dpTiles = totalTiles - skTiles"))
        writer.releasePersistentConstSgpr(sSkt)

        sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
        sGrid = writer.acquirePersistentConstSgpr(kernel, "skGrid")
        if skConstsInVgprs:
            module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
            module.add(VReadfirstlaneB32(dst=sgpr(sGrid), src=vgpr(writer.states.persistentConstVgprs["skGrid"])))
        # The DP section and the shift across it are both flat-space lengths,
        # so both are in padded tiles.
        with skPaddedItersPerTileTmp(writer, kernel, module, sIpt) as sIptPad:
            module.add(SMulI32(dst=sgpr(sTmp+3), src0=sgpr(sTmp+3), src1=sgpr(sIptPad), comment="dpSectionSize = dpTiles * ItersPerTile"))

            # If in DP, add dpShift
            module.add(SMulI32(dst=sgpr(sTmp+1), src0=sgpr(sGrid), src1=sgpr(sIptPad), comment="DP iterations shift"))
        writer.releasePersistentConstSgpr(sGrid)
        writer.releasePersistentConstSgpr(sIpt)
        module.add(SAddU32(dst=sgpr(sTmp+1), src0=sgpr(sTmp+1), src1=sgpr("PersistentIteration"), comment="Add DP shift"))
        # if sTmp+1 < sTmp+3, continue DP (add dpShift)
        module.add(SCmpLtU32(src0=sgpr(sTmp+1), src1=sgpr(sTmp+3), comment="Check if still in DP section"))
        module.add(SCBranchSCC1(labelName=skUpdateDone.getLabelName(), comment="Done update"))
        # if PersistentIteration >= sTmp+3, continue SK (add skShift?)
        module.add(SMovB32(dst=sgpr(sTmp+1), src=sgpr(sTmp+2), comment="SK iterations shift"))
        module.add(SCmpLeU32(src0=sgpr(sTmp+3), src1=sgpr("PersistentIteration"), comment="Check if continuing in SK section"))
        module.add(SCBranchSCC1(labelName=skUpdateDone.getLabelName(), comment="Done update"))
        # if sTmp+1 > sTmp+3 and PersistentIteration < sTmp+3, switch from DP to SK (add dpShift)
        # Per-tile extras when skGrid % skTiles == 0.
        # Release the 4-wide SKMappingTemp across extra-iters mapping (gfx1250
        # TDM Stream-K is SGPR-budget tight). tileIndexToWorkGroup below still needs the
        # *current* tile index in sTmp+0 — that is the DP tile this WG is
        # finishing, not the SK range skAssignIters just wrote. Park it with
        # dpSectionSize so the re-checkout does not hand tileIndexToWorkGroup a fresh
        # uninitialized SGPR (batched two-tile SK3: one DP tile per WG, so
        # every DP tile took this path and wrote the wrong output tile).
        with writer.allocTmpSgpr(2, tag="dpSectionAndTileIdx") as parkRes:
            sDp = parkRes.idx
            sTile = parkRes.idx + 1
            module.add(SMovB32(dst=sgpr(sDp), src=sgpr(sTmp+3), comment="park dpSectionSize"))
            module.add(SMovB32(dst=sgpr(sTile), src=sgpr(sTmp), comment="park current tile idx"))
            writer.sgprPool.checkIn(sTmp)
            with writer.allocTmpSgpr(1, tag="extraIters") as extraItersRes, \
                 writer.allocTmpSgpr(2, alignment=1, tag="SKIter") as skIterRes:
                sSkExtraIters = extraItersRes.idx
                sIter = skIterRes.idx
                module.add(self.skExtraIters(writer, kernel, sSkExtraIters, sIter)) # sIter used as tmp
                self.skAssignIters(writer, kernel, module, sSkExtraIters, sIter, skConstsInVgprs)
            sTmp = writer.sgprPool.checkOutAligned(4, 2, "SKMappingTemp", preventOverflow=not kernel.get("UseSubtileImpl", False))
            module.add(SMovB32(dst=sgpr(sTmp), src=sgpr(sTile), comment="restore current tile idx"))
            module.add(SAddU32(dst=sgpr(sTmp+1), src0=sgpr("PersistentIteration"), src1=sgpr(sDp), comment="Offset to start of SK section"))
            module.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(sDp), comment="Offset to start of SK section"))
        with writer.allocTmpSgpr(1, tag="TotalIters") as tmpTotalIters:
            sTotalIters = tmpTotalIters.idx
            module.add(self.computeTotalIters(writer, kernel, sTotalIters))
            # TODO maybe remove clamp, since extra iters code should guarantee total iterations match
            module.add(SMinU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"), src1=sgpr(sTotalIters), comment="Cap ending iter at total SK iters"))
            # check if this WG has no work to do
            module.add(SCmpLtU32(src0=sgpr("PersistentIteration"), src1=sgpr(sTotalIters), comment="Make sure there's work to do"))
        module.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))

        # If in SK, next iteration is sTmp+2
        # Increment StreamK iteration
        module.add(skUpdateDone)
        return module, sTmp

    def finishStaticTile(self, writer, kernel, tPA, tPB, sTmp):
        module = Module("StreamK static tile completion")
        # Map SK index to WG
        module.add(self.tileIndexToWorkGroup(writer, kernel, sTmp))

        # Every input-bias producer must retain its K interval and tree role.
        if not self.hasInputBiasPartials(kernel):
            # Short circuit if alpha==0 (skip main loop and reading A/B, only do beta * C)
            # To skip main loop in stream-k, we check if this WG is responsible for writing results (ie: WG starts tile)
            # If WG starts tile then set LocalEnd=ItersPerTile to skip fixup step, and set loopCounter to 0 to skip main loop
            # If WG does not start tile, skip to end of persistent loop to check for other SK tile
            alphaLabel = Label(writer.labels.getNameInc("SKAlphaCheck"), "")
            module.add(BranchIfNotZero("Alpha", kernel["ProblemType"]["ComputeDataType"].toEnum(), alphaLabel))
            if isStreamKSpatialCluster(kernel):
                # The post kernel reads every split, including alpha-zero partials.
                # Keep the interval and store zero; calculateLoopNumIterCommon
                # already skips the multiply loop.
                module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=0,
                                      comment="Parallel alpha-zero initializes every split"))
                module.add(SCBranchSCC1(labelName=alphaLabel.getLabelName()))
            # Skip to end if not doing the global write
            module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
            skCloseLoopLabel = Label("PersistentLoopClose", "")
            if isStreamKSpatialCluster(kernel) and kernel["ClusterBarrier"]:
                alphaOwner = Label(writer.labels.getNameInc("SKClusterAlphaOwner"), "")
                module.add(SCBranchSCC1(labelName=alphaOwner.getLabelName()))
                module.add(SBarrier(True, True, True, comment="alpha-zero nonowner consumes cluster arrive"))
                module.add(writer.longBranchScc0(skCloseLoopLabel, posNeg=1))
                module.add(alphaOwner)
            else:
                module.add(writer.longBranchScc0(skCloseLoopLabel, posNeg=1))
            sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
            if writer.isPersistentConstantsToVgprEnabled(kernel):
                module.add(VReadfirstlaneB32(dst=sgpr(sIpt), src=vgpr(writer.states.persistentConstVgprs["ItersPerTile"])))
            module.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr(sIpt), comment="Skip iterations"))
            writer.releasePersistentConstSgpr(sIpt)
            module.add(alphaLabel)

        writer.sgprPool.checkIn(sTmp)

        return module


    def computeLoadSrd(self, writer, kernel, tP, sTmp):
        module = Module("StreamK TwoTileDPFirst computeLoadSrd")
        module.add(self.computeLoadSrdCommon(writer, kernel, tP, sTmp))
        return module

    def computeStoreSrdStart(self, writer, kernel):
        module = Module("StreamK TwoTileDPFirst computeStoreSrdStart")
        module.add(self.computeStoreSrdStartCommon(writer, kernel))
        return module

    def graAddresses(self, writer, kernel, tP, vTmp):
        module = Module("StreamK TwoTileDPFirst graAddresses")
        module.add(self.graAddressesCommon(writer, kernel, tP, vTmp))
        return module

    def declareStaggerParms(self, writer, kernel):
        module = Module("StreamK TwoTileDPFirst declareStaggerParms")
        module.add(self.declareStaggerParmsCommon(writer, kernel))
        return module

    def tailLoopNumIter(self, writer, kernel, loopCounter):
        module = Module("StreamK TwoTileDPFirst tailLoopNumIter")
        module.add(self.tailLoopNumIterCommon(writer, kernel, loopCounter))
        return module

    def calculateLoopNumIter(self, writer, kernel, loopCounterName, loopIdx, tmpSgprInfo):
        module = Module("StreamK TwoTileDPFirst calculateLoopNumIter")
        module.add(self.calculateLoopNumIterCommon(writer, kernel, loopCounterName, loopIdx, tmpSgprInfo))
        return module

    def storeBranches(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        module = Module("StreamK TwoTileDPFirst storeBranches")
        module.add(self.storeBranchesCommon(writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct))
        return module

    def writePartials(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel):
        module = Module("StreamK TwoTileDPFirst writePartials")
        module.add(self.writePartialsCommon(writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel))
        return module

    def initializeSrdAddressFlagsCheck(self, GeneralBatchedGemmSrdInitiation):
        module = Module("StreamK TwoTileDPFirst initializeSrdAddressFlagsCheck")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        module.add(SCBranchSCC0(labelName=GeneralBatchedGemmSrdInitiation.getLabelName(), comment="Parallel Reduction for General Batched GEMM, Srd initialized to workspace"))
        return module        

    def routeToGeneralBatchedOrStridedBatched(self, writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel):
        module = Module("StreamK TwoTileDPFirst routeToGeneralBatchedOrStridedBatched")
        module.add(self.stridedBatchOrGeneralBatch(writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel))
        return module

    def kernelEnd(self, writer, kernel):
        module = Module("StreamK TwoTileDPFirst kernelEnd")
        return module

class StreamKDynamic(StreamK):
    splitTilesSgpr = "skTiles"

    def queuePartition(self):
        return QueuePartition("skGrid", "TotalItems", "AddressFlags", "StreamKTileIdx", "StreamKStickyEmpty")

    kernel = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"}
    requiresWorkspaceReductionStorePath = True
    keepsConstantsInSgpr = True
    supportsSubtileImpl = True


    def activateWorkItem(self, writer, kernel, tPA, tPB, sWorkItemIdx):
        module = Module("StreamK Dynamic graWorkGroup")

        skFullTile = Label("SK_FullTile", "")
        skPartialTile = Label("SK_PartialTile", "")
        skDone = Label("SK_Done", "")

        module.add(self._contiguousQueueItem(writer, kernel, sWorkItemIdx))

        # Check if work item is a full tile. The full-tile work-item count
        # spans all batches (as TotalItems does), so it must use the
        # batch-inclusive total tile count (nWG0 * nWG1 * batchCount).
        sFullTile = writer.sgprPool.checkOut(1, "fullTile")
        module.add(self.computeTotalTiles(writer, kernel, sFullTile))
        module.add(SSubU32(dst=sgpr(sFullTile), src0=sgpr(sFullTile), src1=sgpr("skTiles"), comment="Get number of full-tile work items (across all batches)"))
        module.add(SCmpLtU32(src0=sgpr(sWorkItemIdx), src1=sgpr(sFullTile), comment="Check if work item is a full tile"))
        module.add(SCBranchSCC0(labelName=skPartialTile.getLabelName(), comment="Work item is a partial tile"))

        # Calculate iteration range for full tile
        module.add(skFullTile)
        module.add(SMovB32(dst=sgpr("StreamKTileIdx"), src=sgpr(sWorkItemIdx), comment="StreamKTileIdx = nextWorkItemIdx"))
        module.add(SMovB32(dst=sgpr("StreamKLocalStart"), src=0, comment="StreamKLocalStart = 0"))
        module.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr("ItersPerTile"), comment="StreamKLocalEnd = ItersPerTile"))
        module.add(SBranch(labelName=skDone.getLabelName(), comment="Done"))

        # Calculate iteration range for partial tile
        module.add(skPartialTile)
        # Calculate tile index of partial work item = floor((WorkItem - FullTiles) / skSplit) + FullTiles
        module.add(SSubU32(dst=sgpr("StreamKTileIdx"), src0=sgpr(sWorkItemIdx), src1=sgpr(sFullTile), comment="Tile index of partial work item"))
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        module.add(scalarUInt32DivideAndRemainder(qReg="StreamKTileIdx", dReg="StreamKTileIdx", divReg="SKSplit", rReg="StreamKPartialIdx", tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)
        module.add(SAddU32(dst=sgpr("StreamKTileIdx"), src0=sgpr("StreamKTileIdx"), src1=sgpr(sFullTile), comment="Offset to first partial tile"))
        module.add(self.dynamicPartRange(writer, kernel))

        module.add(skDone)
        writer.sgprPool.checkIn(sFullTile)
        writer.sgprPool.checkIn(sWorkItemIdx)

        # Map StreamK tile index to wg0/1
        module.addComment0("Map StreamK tile index to wg0/1/2")
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        sRemainder = writer.sgprPool.checkOut(1, "StreamKTileIdxRemainder")
        # Per-batch tile count (NOT batch-inclusive): splits the global tile
        # index into batch (WorkGroup2) and the in-batch tile.
        sTilesPerBatch = writer.sgprPool.checkOut(1, "TilesPerBatch")
        module.add(SMulI32(dst=sgpr(sTilesPerBatch), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1"), comment="tiles per batch = nWG0 * nWG1"))
        module.add(scalarUInt32DivideAndRemainder(qReg="WorkGroup2", dReg="StreamKTileIdx", divReg=sTilesPerBatch, rReg=sRemainder, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, comment="TileID // nWG0*nWG1"))
        # Store tileID for use later in general WGM algo
        # if kernel["SpaceFillingAlgo"]:
        #     module.add(SNop(waitState=4, comment=""))
        #     module.add(SMovB32(dst=sgpr("PersistentTileID"), src=sgpr(sTmp+2), comment=""))
        module.add(scalarUInt32DivideAndRemainder(qReg="WorkGroup1", dReg=sRemainder, divReg="NumWorkGroups0", rReg="WorkGroup0", tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, comment="TileID // nWG0"))
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)
        writer.sgprPool.checkIn(sRemainder)
        module.addSpaceLine()

        writer.sgprPool.checkIn(sTilesPerBatch)

        # Map SK index to WG
        # module.add(self.tileIndexToWorkGroup(writer, kernel, sTmp))

        # Short circuit if alpha==0 (skip main loop and reading A/B, only do beta * C)
        # To skip main loop in stream-k, we check if this WG is responsible for writing results (ie: WG starts tile)
        # If WG starts tile then set LocalEnd=ItersPerTile to skip fixup step, and set loopCounter to 0 to skip main loop
        # If WG does not start tile, skip to end of persistent loop to check for other SK tile
        # TODO verify alpha check is correct for dynamic + streamk
        # Use getNameInc (like the other SKAlphaCheck sites) so this label is
        # unique: calculateLoopNumIterCommon also emits an "SKAlphaCheck" label
        # in the same kernel, and a hardcoded name here collides with it
        # ("symbol already defined") on the dynamic StreamK path.
        alphaLabel = Label(writer.labels.getNameInc("SKAlphaCheck"), "")
        module.add(BranchIfNotZero("Alpha", kernel["ProblemType"]["ComputeDataType"].toEnum(), alphaLabel))
        # Skip to end if not doing the global write
        module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
        skCloseLoopLabel = Label("PersistentLoopClose", "")
        module.add(writer.longBranchScc0(skCloseLoopLabel, posNeg=1))
        module.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr("ItersPerTile"), comment="Skip iterations"))
        module.add(alphaLabel)

        # writer.sgprPool.checkIn(sTmp)

        return module


    def _computeNextTileIdentity(self, writer, kernel, sWorkItemIdx, tPA, tPB):
        """Derive tile identity for a *given* (already-popped) work-item index.

        Mirrors the full/partial iteration-range split and the tile-index ->
        WorkGroup0/1/2 mapping performed inside ``graWorkGroup``, but sourced
        from an explicit ``sWorkItemIdx`` and without the validity branch (the
        caller guarantees a valid index) or the alpha/start-tile short-circuit
        (PAP only needs next-tile addresses, not the main-loop skip logic).

        Populates StreamKTileIdx / StreamKPartialIdx / StreamKLocalStart /
        StreamKLocalEnd and WorkGroup0/1/2, matching what the persistent
        back-edge's ``graWorkGroup`` will recompute for the same work item, so
        the PAP-prefetched loads line up with the next iteration's tile.
        """
        module = Module("StreamK Dynamic computeNextTileIdentity")

        skFullTile = Label(writer.labels.getNameInc("SK_PAP_FullTile"), "")
        skPartialTile = Label(writer.labels.getNameInc("SK_PAP_PartialTile"), "")
        skDone = Label(writer.labels.getNameInc("SK_PAP_Done"), "")

        module.add(self._contiguousQueueItem(writer, kernel, sWorkItemIdx))

        # Full-tile work-item count spans all batches (as TotalItems does).
        sFullTile = writer.sgprPool.checkOut(1, "papFullTile")
        module.add(self.computeTotalTiles(writer, kernel, sFullTile))
        module.add(SSubU32(dst=sgpr(sFullTile), src0=sgpr(sFullTile), src1=sgpr("skTiles"), comment="Get number of full-tile work items (across all batches)"))
        module.add(SCmpLtU32(src0=sgpr(sWorkItemIdx), src1=sgpr(sFullTile), comment="Check if work item is a full tile"))
        module.add(SCBranchSCC0(labelName=skPartialTile.getLabelName(), comment="Work item is a partial tile"))

        # Full tile
        module.add(skFullTile)
        module.add(SMovB32(dst=sgpr("StreamKTileIdx"), src=sgpr(sWorkItemIdx), comment="StreamKTileIdx = nextWorkItemIdx"))
        module.add(SMovB32(dst=sgpr("StreamKLocalStart"), src=0, comment="StreamKLocalStart = 0"))
        module.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr("ItersPerTile"), comment="StreamKLocalEnd = ItersPerTile"))
        module.add(SBranch(labelName=skDone.getLabelName(), comment="Done"))

        # Partial tile
        module.add(skPartialTile)
        module.add(SSubU32(dst=sgpr("StreamKTileIdx"), src0=sgpr(sWorkItemIdx), src1=sgpr(sFullTile), comment="Tile index of partial work item"))
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        module.add(scalarUInt32DivideAndRemainder(qReg="StreamKTileIdx", dReg="StreamKTileIdx", divReg="SKSplit", rReg="StreamKPartialIdx", tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True))
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)
        module.add(SAddU32(dst=sgpr("StreamKTileIdx"), src0=sgpr("StreamKTileIdx"), src1=sgpr(sFullTile), comment="Offset to first partial tile"))
        module.add(self.dynamicPartRange(writer, kernel))

        module.add(skDone)
        writer.sgprPool.checkIn(sFullTile)

        # Map StreamK tile index to wg0/1/2
        module.addComment0("PAP: map next StreamK tile index to wg0/1/2")
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        sRemainder = writer.sgprPool.checkOut(1, "StreamKTileIdxRemainder")
        sTilesPerBatch = writer.sgprPool.checkOut(1, "TilesPerBatch")
        module.add(SMulI32(dst=sgpr(sTilesPerBatch), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1"), comment="tiles per batch = nWG0 * nWG1"))
        module.add(scalarUInt32DivideAndRemainder(qReg="WorkGroup2", dReg="StreamKTileIdx", divReg=sTilesPerBatch, rReg=sRemainder, tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, comment="TileID // nWG0*nWG1"))
        module.add(scalarUInt32DivideAndRemainder(qReg="WorkGroup1", dReg=sRemainder, divReg="NumWorkGroups0", rReg="WorkGroup0", tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True, comment="TileID // nWG0"))
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)
        writer.sgprPool.checkIn(sRemainder)
        writer.sgprPool.checkIn(sTilesPerBatch)

        return module


    def prefetchAcrossPersistentSetupNextTile(self, writer, kernel, tPA, tPB, skipLroReset=False):
        """SK4 next-tile setup for PAP.

        The work item was already popped and validated by
        ``papHasNextPersistentIteration`` (stashed in NextWorkItem); here we
        only derive its tile identity + WorkGroup* so the next-tile first-PGR
        loads can be issued. No queue interaction and no LDS broadcast happen
        here. ``skipLroReset`` is accepted for signature parity with the base
        implementation; SK4 tile identity is index-derived and does not touch
        local-read offsets.
        """
        module = Module("StreamK Dynamic prefetchAcrossPersistentSetupNextTile")
        sWorkItemIdx = writer.sgprPool.checkOut(1, "papNextWorkItemIdx")
        module.add(SMovB32(dst=sgpr(sWorkItemIdx), src=sgpr("NextWorkItem"), comment="PAP: next tile work item (already popped)"))
        module.add(self._computeNextTileIdentity(writer, kernel, sWorkItemIdx, tPA, tPB))
        writer.sgprPool.checkIn(sWorkItemIdx)
        return module

    def computeLoadSrd(self, writer, kernel, tc, sTmp):
        module = Module("StreamK Dynamic computeLoadSrd")
        module.add(self.computeLoadSrdCommon(writer, kernel, tc, sTmp))
        return module

    def computeStoreSrdStart(self, writer, kernel):
        module = Module("StreamK Dynamic computeStoreSrdStart")
        module.add(self.computeStoreSrdStartCommon(writer, kernel))
        return module

    def graAddresses(self, writer, kernel, tP, vTmp):
        module = Module("StreamK Dynamic graAddresses")
        module.add(self.graAddressesCommon(writer, kernel, tP, vTmp))
        return module

    def declareStaggerParms(self, writer, kernel):
        module = Module("StreamK Dynamic declareStaggerParms")
        module.add(self.declareStaggerParmsCommon(writer, kernel))
        return module

    def tailLoopNumIter(self, writer, kernel, loopCounter):
        module = Module("StreamK Dynamic tailLoopNumIter")
        module.add(self.tailLoopNumIterCommon(writer, kernel, loopCounter))
        return module

    def calculateLoopNumIter(self, writer, kernel, loopCounterName, loopIdx, tmpSgprInfo):
        module = Module("StreamK Dynamic calculateLoopNumIter")
        module.add(self.calculateLoopNumIterCommon(writer, kernel, loopCounterName, loopIdx, tmpSgprInfo))
        return module

    def calculateFirstPartialIdx(self, writer, kernel, sPartialIdx):
        module = Module("StreamK Dynamic calculateFirstPartialIdx")

        module.add(self.calculatePartialTile(writer, kernel, sPartialIdx))
        module.add(SMulI32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=sgpr("SKSplit"), comment="PartialIdxBase = PartialTile * SKSplit"))

        return module

    def calculatePartialIdx(self, writer, kernel, sPartialIdx):
        module = Module("StreamK Dynamic calculatePartialIdx")

        module.add(self.calculateFirstPartialIdx(writer, kernel, sPartialIdx))
        module.add(SAddU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=sgpr("StreamKPartialIdx"), comment="Offset to correct partials tile"))

        return module

    def storeBranches(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        module = Module("StreamK Dynamic storeBranches")
        memOrder = Component.StreamKMemoryOrdering.find(writer)

        # No branches for atomic mode
        if kernel["StreamKAtomic"]:
            return module

        if self.usesArrivalFixup(writer, kernel):
            module.add(self.arrivalStoreBranches(writer, kernel, skPartialsLabel, vectorWidths,
                                                 elements, tmpVgpr, cvtVgprStruct))
            return module

        skStoreLabel = Label(label=writer.labels.getNameInc("SK_Store"), comment="")
        skFixupLabel = Label(label=writer.labels.getNameInc("SK_Fixup"), comment="")

        # StreamK store branches
        # if we're doing parallel reduction, jump to global write
        # module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        # module.add(SCBranchSCC1(labelName=skStoreLabel.getLabelName(), comment="Branch if using parallel reduction, go to regular store code"))

        # if we did not finish the tile, store partials
        # branch to beta == 0 store path
        module.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr("ItersPerTile"), comment="does wg finish tile?"))
        module.add(writer.longBranchScc0(skPartialsLabel, posNeg=1))

        if kernel["DebugStreamK"] & 1 == 0:
            tmpSgpr = writer.sgprPool.checkOut(4, "globalWriteElements")
            # if we started and finished the tile, regular store code
            # branch to regular store code, skip fixup step
            module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
            module.add(SCBranchSCC1(labelName=skStoreLabel.getLabelName(), comment="Branch if started and finished tile, go to regular store code"))

            # if we finished the tile but did not start it, fix up step
            # run fixup code before regular store code
            sPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
            module.add(self.calculateFirstPartialIdx(writer, kernel, sPartialIdx))

            sFixupEnd = writer.sgprPool.checkOut(1, "FixupEnd")
            module.add(SAddU32(dst=sgpr(sFixupEnd), src0=sgpr(sPartialIdx), src1=sgpr("StreamKPartialIdx"), comment="Final partial tile index"))

            module.add(skFixupLabel)

            # Check flag
            module.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr(sPartialIdx), shiftHex=log2(4), comment="flag offset based on partial index"))
            module.add(SAddU32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=Component.WorkAssignment.find(writer).flagsBaseOffset(writer, kernel), comment="Offset flags to come after the work queues"))
            module.add(memOrder.readFlag(writer, dst=tmpSgpr+2, soffset=sgpr(tmpSgpr)))
            if kernel["DebugStreamK"] & 2 == 0:
                module.add(SCmpEQU32(src0=sgpr(tmpSgpr+2), src1=1, comment="check if ready"))
                module.add(SCBranchSCC0(labelName=skFixupLabel.getLabelName(), comment="if flag not set, wait and check again"))
                module.add(memOrder.acquireFence(writer))

            # TODO Barrier here to sync all threads in workgroup, but maybe better to have separate flag for each wavefront (to be tested)
            module.add(SBarrier(comment="wait for all workgroups before resetting flag"))
            skipFlagReset = Label(label=writer.labels.getNameInc("SK_SkipFlagReset"), comment="")
            module.add(VReadfirstlaneB32(dst=sgpr(tmpSgpr+2), src=vgpr("Serial"), comment="Wave 0 updates flags"))
            module.add(SCmpEQU32(src0=sgpr(tmpSgpr+2), src1=0, comment="Check for wave 0"))
            module.add(SCBranchSCC0(labelName=skipFlagReset.getLabelName(), comment="Skip flag reset"))
            # (tmpSgpr+2) is 0 on wave 0 (Serial==0); use it to reset the flag
            module.add(self.emitFlagStore(writer, src=sgpr(tmpSgpr+2), soffset=sgpr(tmpSgpr), comment="reset flag"))
            module.add(skipFlagReset)
            writer.sgprPool.checkIn(tmpSgpr)

            fixupEdge = [False] # Test no edge variant
            module.add(self.fixupStep(writer, kernel, vectorWidths, elements, fixupEdge, tmpVgpr, cvtVgprStruct, sPartialIdx))

            module.add(SAddU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=1, comment="next partial tile index"))
            module.add(SCmpLtU32(src0=sgpr(sPartialIdx), src1=sgpr(sFixupEnd), comment="done loading partial tiles?"))
            module.add(SCBranchSCC1(labelName=skFixupLabel.getLabelName(), comment="Branch to continue fixup loop"))

            writer.sgprPool.checkIn(sFixupEnd)
            writer.sgprPool.checkIn(sPartialIdx)

        module.add(skStoreLabel)

        return module

    def writePartials(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel):
        # TODO this can be combined with common case, only part that's different is workspace SRD
        module = Module("StreamK Dynamic writePartials")

        # No partials for atomic mode
        if kernel["StreamKAtomic"]:
            return module

        module.add(skPartialsLabel)
        if kernel["DebugStreamK"] & 2 != 0:
            return module

        # fixupEdge = [False] # Temporary hack to test no edge variant
        edges = [False]

        partialsLabels = {}
        for edge in edges:
            partialsLabels[edge] = Label(writer.labels.getNameInc("GW_Partials_E%u" % ( 1 if edge else 0)), comment="")

        if False in edges and True in edges:
            with self.allocTmpSgpr(4, tag="StreamKDynamic_writePartials_tmpSgprInfo") as tmpSgprInfo:
                module.add(writer.checkIsEdge(kernel, tmpSgprInfo, partialsLabels[True], partialsLabels[True]))

        for edge in edges:
            module.add(partialsLabels[edge])
            sPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
            module.add(self.calculatePartialIdx(writer, kernel, sPartialIdx))
            module.add(self.computeWorkspaceSrd(writer, kernel, sgpr(sPartialIdx)))
            writer.sgprPool.checkIn(sPartialIdx)
            module.add(self.partialsWriteProcedureInPlace(writer, kernel, vectorWidths, elements, edge, tmpVgpr, cvtVgprStruct, endLabel))

        return module
        
    def initializeSrdAddressFlagsCheck(self, GeneralBatchedGemmSrdInitiation):
        module = Module("StreamK Dynamic initializeSrdAddressFlagsCheck")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        module.add(SCBranchSCC0(labelName=GeneralBatchedGemmSrdInitiation.getLabelName(), comment="Parallel Reduction for General Batched GEMM, Srd initialized to workspace"))
        return module        

    def routeToGeneralBatchedOrStridedBatched(self, writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel):
        module = Module("StreamK Dynamic routeToGeneralBatchedOrStridedBatched")
        module.add(self.stridedBatchOrGeneralBatch(writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel))
        return module
        
    def kernelEnd(self, writer, kernel):
        module = Module("StreamK Dynamic kernelEnd")

        # Per-queue atomic_inc auto-resets; no kernelEnd reset needed.

        return module


class StreamKHybrid(StreamK):
    splitTilesSgpr = "SKTiles"

    def queuePartition(self):
        return QueuePartition("SKGrid", "TotalItems", "AddressFlags", "StreamKTileIdx", "StreamKStickyEmpty", unique_labels=True)

    """
    Hybrid SK3 + SK4: emits both the static (TwoTileDPFirst) and dynamic
    (Dynamic work-queue) code paths in a single kernel. A runtime mode bit
    packed into bit 30 of the MagicShiftItersPerTile kernel arg selects
    which path executes. The bit is extracted once at preLoop entry into
    the WorkAssignmentMode SGPR; every divergent SK3-vs-SK4 callsite emits
    both fragments back-to-back gated by an s_cmp_eq_u32 + s_cbranch on
    that single SGPR. On the dynamic arm, bit 8 of WorkAssignmentMode also
    flags the parallel reduction (_HYBRID_PARALLEL_REDUCTION_FLAG_BIT).

    Kernel-argument layout (see tensilelite/Components/Signature.py SK5 branch
    and tensilelite/src/ContractionSolution.cpp SK5 branch):

        Slot   SK3 (primary, defineSgpr)   SK4 (RegSet alias)
        ----   --------------------------  ---------------------
        0      ItersPerTile                ItersPerTile (shared)
        1      MagicNumberItersPerTile     TotalItems
        2      MagicShiftItersPerTile      SKTiles
        3      SKItersPerWG                SKSplit
        4      skGrid                      SKItersPerWI
        5      skTiles                     SKGrid

    The host pushes only the 6 args matching the active mode; the inactive
    path's code is dead (never executed at runtime) but still references
    the SK4 names, which are resolved to the SK3 slots via RegSet aliases
    emitted in KernelWriterAssembly.py (SK5 block, line ~1502).
    """
    kernel = {"TileProcessingStrategy": "StreamK", "WorkAssignment": "Hybrid"}
    emitsParallelReductionSgprAliases = True
    borrowsSrdWsInEpilogue = True
    emitsWorkspaceReductionBpe = True
    requiresWorkspaceReductionStorePath = True
    keepsConstantsInSgpr = True
    supportsSubtileImpl = True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # preLoop
    # ------------------------------------------------------------------
    def initializePartition(self, writer, kernel):
        module = Module("StreamK hybrid partition")
        def emitDynamicPreLoop(mod):
            mod.add(self.extractDynamicParallelMode(writer, kernel))
            sk4InitDone = Label(writer.labels.getNameInc("SK_InitDone"), "")
            mod.add(sk4InitDone)

        def emitStaticPreLoop(mod):
            sk3InitDone  = Label(writer.labels.getNameInc("SK_InitDone"), "")
            sk3SplitInit = Label(writer.labels.getNameInc("SK_SplitInit"), "")

            # Choose reduction strategy: parallel (no synchronizer) vs tree (synchronizer)
            mod.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0),
                              comment="Check for synchronizer"))
            mod.add(SCBranchSCC0(labelName=sk3SplitInit.getLabelName(),
                                 comment="Jump to single kernel init"))

            # ---- Parallel reduction init ----
            stmpTileIdx    = writer.sgprPool.checkOut(1, "TileIdx")
            stmpPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
            tmpVgpr        = writer.vgprPool.checkOut(2, "div")
            tmpVgprRes     = ContinuousRegister(idx=tmpVgpr, size=2)
            mod.add(scalarUInt32DivideAndRemainder(
                qReg=stmpTileIdx, dReg="PersistentWorkGroupIndex", divReg="SkSplit",
                rReg=stmpPartialIdx, tmpVgprRes=tmpVgprRes,
                wavewidth=kernel["WavefrontSize"], doRemainder=True,
                comment="TileIdx = SKIdx // WGsPerTile, PartialIdx = SKIdx % WGsPerTile"))
            tmpVgprRes = None
            writer.vgprPool.checkIn(tmpVgpr)

            skHasExtraLabel  = Label(writer.labels.getNameInc("SK_HasExtra"), "")
            skDoneExtraLabel = Label(writer.labels.getNameInc("SK_DoneExtra"), "")

            sSkExtraIters = writer.sgprPool.checkOut(1, "extraIters")
            mod.add(SMulI32(dst=sgpr(sSkExtraIters),
                            src0=sgpr("SkSplit"), src1=sgpr("SKItersPerWG")))
            with skPaddedItersPerTileTmp(writer, kernel, mod, "ItersPerTile") as sIptPad:
                mod.add(SSubU32(dst=sgpr(sSkExtraIters),
                                src0=sgpr(sIptPad), src1=sgpr(sSkExtraIters),
                                comment="extraIters = itersPerTile - SkSplit * skItersPerWG"))

            mod.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr(stmpPartialIdx),
                            src1=sgpr("SKItersPerWG"),
                            comment="StreamK starting iteration (case: after extra iters)"))
            # Mirrors the non-PAP parallel-reduction init above, including the
            # scale-epoch quantum.
            g = skKGranularity(kernel)
            sExtraTmp = writer.sgprPool.checkOut(1, "skExtraEpochs") if g > 1 else None
            sExtraWgs = skExtraWgCount(mod, kernel, sExtraTmp, sSkExtraIters,
                                       "extra epochs = leftover iters / granularity")
            mod.add(SCmpLtU32(src0=sgpr(stmpPartialIdx), src1=sgpr(sExtraWgs),
                              comment="Check if WG gets an extra iteration"))
            mod.add(SCBranchSCC1(labelName=skHasExtraLabel.getLabelName(),
                                 comment="Has extra iter"))
            # No extra
            mod.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"),
                            src1=sgpr(sSkExtraIters),
                            comment="This WG does not have an extra iteration"))
            mod.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"),
                            src1=sgpr("SKItersPerWG"),
                            comment="StreamK ending iteration (case: after extra iters)"))
            mod.add(SBranch(labelName=skDoneExtraLabel.getLabelName(),
                            comment="Done init for parallel reduction"))
            # Has extra
            mod.add(skHasExtraLabel)
            if g > 1:
                mod.add(SLShiftLeftB32(dst=sgpr(sExtraTmp), src=sgpr(stmpPartialIdx),
                                       shiftHex=log2(g),
                                       comment="partialIdx epochs -> iterations"))
            mod.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"),
                            src1=sgpr(sExtraTmp if g > 1 else stmpPartialIdx),
                            comment="This WG has an extra iteration"))
            mod.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIteration"),
                            src1=sgpr("SKItersPerWG"),
                            comment="StreamK ending iteration (case: after extra iters)"))
            mod.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"),
                            src1=g,
                            comment="StreamK ending iteration (case: after extra iters)"))
            mod.add(skDoneExtraLabel)
            if sExtraTmp is not None:
                writer.sgprPool.checkIn(sExtraTmp)

            # Offset to tile (flat space is in padded tiles)
            with skPaddedItersPerTileTmp(writer, kernel, mod, "ItersPerTile") as sIptPad:
                mod.add(SMulI32(dst=sgpr(stmpTileIdx), src0=sgpr(stmpTileIdx),
                                src1=sgpr(sIptPad),
                                comment="Tile offset = tilesIdx * itersPerTile"))
            mod.add(SAddU32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentIteration"),
                            src1=sgpr(stmpTileIdx), comment="Offset to correct tile"))
            mod.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"),
                            src1=sgpr(stmpTileIdx), comment="Offset to correct tile"))
            # Save partial idx for SrdD calculation
            mod.add(SMovB32(dst=sgpr("SkPartialIdx"), src=sgpr(stmpPartialIdx),
                            comment="Save partial idx for SrdD calculation"))
            mod.add(SBranch(labelName=sk3InitDone.getLabelName(),
                            comment="Done init for parallel reduction"))

            mod.add(sk3SplitInit)
            writer.sgprPool.checkIn(sSkExtraIters)
            writer.sgprPool.checkIn(stmpPartialIdx)
            writer.sgprPool.checkIn(stmpTileIdx)

            # ---- Tree reduction init ----
            with skPaddedItersPerTileTmp(writer, kernel, mod, "ItersPerTile") as sIptPad:
                mod.add(SMulI32(dst=sgpr("PersistentIteration"), src0=sgpr("PersistentWorkGroupIndex"),
                                src1=sgpr(sIptPad),
                                comment="DP starting iteration (case: DP work to do)"))
                with writer.allocTmpSgpr(1, tag="TotalIters") as sTmpRes:
                    sTmp = sTmpRes.idx
                    mod.add(self.computeTotalIters(writer, kernel, sTmp))
                    mod.add(SMovB32(dst=sgpr("PersistentIterationEnd"), src=sgpr(sTmp),
                                    comment="DP ending iteration (case: only DP work to do)"))
                    mod.add(SMulI32(dst=sgpr(sTmp), src0=sgpr("skTiles"),
                                    src1=sgpr(sIptPad), comment="Total SK iters"))
                    mod.add(SCmpLtU32(src0=sgpr(sTmp), src1=sgpr("PersistentIterationEnd"),
                                      comment="Check if there are DP tiles to do"))
            mod.add(SCBranchSCC1(labelName=sk3InitDone.getLabelName(),
                                 comment="Done init"))

            # No DP tiles to do, regular SK init (per-tile extras when applicable)
            sSkExtraIters = writer.sgprPool.checkOut(1, "extraIters")
            sIter = writer.sgprPool.checkOut(2, "SKIter")
            mod.add(self.skExtraIters(writer, kernel, sSkExtraIters, sIter))
            self.skAssignIters(writer, kernel, mod, sSkExtraIters, sIter, skConstsInVgprs=False)
            writer.sgprPool.checkIn(sSkExtraIters)
            writer.sgprPool.checkIn(sIter)
            sTmp = writer.sgprPool.checkOut(1, "TotalSKIters")
            with skPaddedItersPerTileTmp(writer, kernel, mod, "ItersPerTile") as sIptPad:
                mod.add(SMulI32(dst=sgpr(sTmp), src0=sgpr("skTiles"),
                                src1=sgpr(sIptPad), comment="Total SK iters"))
            mod.add(SMinU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"),
                            src1=sgpr(sTmp), comment="Cap ending iter at total SK iters"))
            writer.sgprPool.checkIn(sTmp)

            mod.add(sk3InitDone)
            with writer.allocTmpSgpr(1, tag="TotalIters") as sTmpRes:
                sTmp = sTmpRes.idx
                mod.add(self.computeTotalIters(writer, kernel, sTmp))
                mod.add(SCmpLtU32(src0=sgpr("PersistentIteration"), src1=sgpr(sTmp),
                                  comment="Make sure there's work to do"))
            mod.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))

        Component.WorkAssignment.find(writer).dispatch(writer, module, "PreLoop", emitDynamicPreLoop, emitStaticPreLoop)
        return module


    # ------------------------------------------------------------------
    # Dynamic (SK4) work-queue helpers, factored so both graWorkGroup and the
    # PrefetchAcrossPersistent (PAP) next-tile handoff can reuse them.
    # ------------------------------------------------------------------

    def _computeNextTileIdentity(self, writer, kernel, sWorkItemIdx):
        """Derive tile identity for a given (already-popped, valid) work item.

        Mirrors the full/partial iteration-range split and the tile-index ->
        WorkGroup0/1/2 mapping inside ``graWorkGroup``'s dynamic fragment, but
        sourced from an explicit ``sWorkItemIdx``. This helper CHECKS IN
        ``sWorkItemIdx`` (right after the full/partial split, matching the
        historical inline ordering so non-PAP register allocation is
        unchanged); callers must not use or check it in afterwards. Populates
        StreamKTileIdx / StreamKPartialIdx / StreamKLocalStart / StreamKLocalEnd
        and WorkGroup0/1/2. The validity->KernelEnd branch and the alpha
        short-circuit are intentionally excluded (handled by the callers).
        """
        module = Module("StreamK Hybrid computeNextTileIdentity")

        module.add(self._contiguousQueueItem(writer, kernel, sWorkItemIdx))

        skFullTile    = Label(writer.labels.getNameInc("SK_FullTile"), "")
        skPartialTile = Label(writer.labels.getNameInc("SK_PartialTile"), "")
        skDone        = Label(writer.labels.getNameInc("SK_Done"), "")

        # Full tile vs partial tile. The full-tile work-item count spans all
        # batches (as TotalItems does), so it must use the batch-inclusive
        # total tile count (nWG0 * nWG1 * batchCount). SK5: SKTiles is the
        # SK4-dedicated tiles SGPR (uppercase).
        sFullTile = writer.sgprPool.checkOut(1, "fullTile")
        module.add(self.computeTotalTiles(writer, kernel, sFullTile))
        module.add(SSubU32(dst=sgpr(sFullTile), src0=sgpr(sFullTile), src1=sgpr("SKTiles"),
                           comment="Get number of full-tile work items (across all batches)"))
        module.add(SCmpLtU32(src0=sgpr(sWorkItemIdx), src1=sgpr(sFullTile),
                             comment="Check if work item is a full tile"))
        module.add(SCBranchSCC0(labelName=skPartialTile.getLabelName(),
                                comment="Work item is a partial tile"))

        # Full tile
        module.add(skFullTile)
        module.add(SMovB32(dst=sgpr("StreamKTileIdx"), src=sgpr(sWorkItemIdx),
                           comment="StreamKTileIdx = nextWorkItemIdx"))
        module.add(SMovB32(dst=sgpr("StreamKLocalStart"), src=0,
                           comment="StreamKLocalStart = 0"))
        module.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr("ItersPerTile"),
                           comment="StreamKLocalEnd = ItersPerTile"))
        module.add(SBranch(labelName=skDone.getLabelName(), comment="Done"))

        # Partial tile
        module.add(skPartialTile)
        module.add(SSubU32(dst=sgpr("StreamKTileIdx"), src0=sgpr(sWorkItemIdx),
                           src1=sgpr(sFullTile),
                           comment="Tile index of partial work item"))
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        module.add(scalarUInt32DivideAndRemainder(
            qReg="StreamKTileIdx", dReg="StreamKTileIdx", divReg="SKSplit",
            rReg="StreamKPartialIdx", tmpVgprRes=tmpVgprRes,
            wavewidth=kernel["WavefrontSize"], doRemainder=True))
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)
        module.add(SAddU32(dst=sgpr("StreamKTileIdx"), src0=sgpr("StreamKTileIdx"),
                           src1=sgpr(sFullTile), comment="Offset to first partial tile"))
        module.add(self.dynamicPartRange(writer, kernel))

        module.add(skDone)
        writer.sgprPool.checkIn(sFullTile)
        writer.sgprPool.checkIn(sWorkItemIdx)

        # Map StreamK tile index to wg0/1/2
        module.addComment0("Map StreamK tile index to wg0/1/2")
        tmpVgpr = writer.vgprPool.checkOut(2, "div")
        tmpVgprRes = ContinuousRegister(idx=tmpVgpr, size=2)
        sRemainder = writer.sgprPool.checkOut(1, "StreamKTileIdxRemainder")
        # Per-batch tile count (NOT batch-inclusive): splits the global tile
        # index into batch (WorkGroup2) and the in-batch tile.
        sTilesPerBatch = writer.sgprPool.checkOut(1, "TilesPerBatch")
        module.add(SMulI32(dst=sgpr(sTilesPerBatch), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1"), comment="tiles per batch = nWG0 * nWG1"))
        module.add(scalarUInt32DivideAndRemainder(
            qReg="WorkGroup2", dReg="StreamKTileIdx", divReg=sTilesPerBatch,
            rReg=sRemainder, tmpVgprRes=tmpVgprRes,
            wavewidth=kernel["WavefrontSize"], doRemainder=True,
            comment="TileID // nWG0*nWG1"))
        module.add(scalarUInt32DivideAndRemainder(
            qReg="WorkGroup1", dReg=sRemainder, divReg="NumWorkGroups0",
            rReg="WorkGroup0", tmpVgprRes=tmpVgprRes,
            wavewidth=kernel["WavefrontSize"], doRemainder=True,
            comment="TileID // nWG0"))
        tmpVgprRes = None
        writer.vgprPool.checkIn(tmpVgpr)
        writer.sgprPool.checkIn(sRemainder)
        module.addSpaceLine()

        writer.sgprPool.checkIn(sTilesPerBatch)

        return module


    def prefetchAcrossPersistentSetupNextTile(self, writer, kernel, tPA, tPB, skipLroReset=False):
        """SK5 PAP next-tile setup: runtime dispatch on WorkAssignmentMode.

        Static sub-path (mode==0) reuses the base StreamK setup (skTileIndex +
        tileIndexToWorkGroup + WGM remap on PersistentIteration). Dynamic sub-path (mode!=0)
        reuses the SK4 index-derived identity: the work item was already popped
        and validated by ``papHasNextPersistentIteration`` (stashed in
        NextWorkItem), so we only derive its tile identity + WorkGroup* here
        (no second queue interaction, no LDS broadcast).
        """
        from .WorkGroupMappingAlgos import DefaultWGM, SpaceFillingCurveWalk

        module = Module("StreamK Hybrid prefetchAcrossPersistentSetupNextTile")

        def emitDynamic(mod):
            sWorkItemIdx = writer.sgprPool.checkOut(1, "papNextWorkItemIdx")
            mod.add(SMovB32(dst=sgpr(sWorkItemIdx), src=sgpr("NextWorkItem"),
                            comment="PAP: next tile work item (already popped)"))
            mod.add(self._computeNextTileIdentity(writer, kernel, sWorkItemIdx))

        def emitStatic(mod):
            with writer.allocTmpSgpr(4, 2, "SKPrefetchTemp") as sTmpRes:
                sTmp = sTmpRes.idx
                mod.add(self.skTileIndex(writer, kernel, sTmp, tPA, tPB, skipLroReset=skipLroReset))
                mod.add(self.tileIndexToWorkGroup(writer, kernel, sTmp))
            if len(kernel["SpaceFillingAlgo"]):
                writer.states.WGMTransformLevels = len(kernel["SpaceFillingAlgo"])
                mod.add(SpaceFillingCurveWalk(writer, kernel, "WGM"))
            else:
                mod.add(DefaultWGM(writer, kernel, "WGM"))

        Component.WorkAssignment.find(writer).dispatch(writer, module, "PapSetup", emitDynamic, emitStatic)
        return module

    # ------------------------------------------------------------------
    # graWorkGroup
    # ------------------------------------------------------------------
    def activateWorkItem(self, writer, kernel, tPA, tPB, sWorkItemIdx):
        mod = Module("StreamK hybrid partition activation")

        mod.add(self._computeNextTileIdentity(writer, kernel, sWorkItemIdx))
        mod.add(self.selectDynamicParallelSlot(writer, kernel))

        # alpha == 0 short-circuit
        alphaLabelD = Label(writer.labels.getNameInc("SKAlphaCheck"), "")
        mod.add(BranchIfNotZero("Alpha",
                                   kernel["ProblemType"]["ComputeDataType"].toEnum(),
                                   alphaLabelD))
        # Parallel reduction: the PostGSU kernel reads every slot, so with
        # alpha == 0 every part still stores its partial; PostGSU scales the sum
        # by alpha.
        self.emitDynamicParallelBranch(writer, kernel, mod, alphaLabelD,
                                       "parallel: every part stores its slot")
        mod.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0,
                             comment="does wg start tile?"))
        skCloseLoopLabelD = Label("PersistentLoopClose", "")
        mod.add(writer.longBranchScc0(skCloseLoopLabelD, posNeg=1))
        mod.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr("ItersPerTile"),
                           comment="Skip iterations"))
        mod.add(alphaLabelD)
        return mod

    def nextStaticCursor(self, writer, kernel, sTmp):
        mod = Module("StreamK next static partition")
        skUpdateDone  = Label(writer.labels.getNameInc("SK_UpdateDone"), "")
        skSplitUpdate = Label(writer.labels.getNameInc("SK_SplitUpdate"), "")

        mod.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0),
                             comment="Check for synchronizer"))
        mod.add(SCBranchSCC0(labelName=skSplitUpdate.getLabelName(),
                                comment="Jump to single kernel update"))
        # Parallel reduction
        mod.add(SMovB32(dst=sgpr(sTmp+1), src=sgpr("PersistentIterationEnd"),
                           comment="Parallel reduction, work contained to single partial tile"))
        mod.add(SBranch(labelName=skUpdateDone.getLabelName(),
                           comment="Done update for parallel reduction"))
        mod.add(skSplitUpdate)

        mod.add(self.computeTotalTiles(writer, kernel, sTmp+3))
        mod.add(SSubU32(dst=sgpr(sTmp+3), src0=sgpr(sTmp+3), src1=sgpr("skTiles"),
                           comment="dpTiles = totalTiles - skTiles"))

        # Flat-space lengths: padded tiles, as in StreamKStatic.nextStaticCursor.
        with skPaddedItersPerTileTmp(writer, kernel, mod, "ItersPerTile") as sIptPad:
            mod.add(SMulI32(dst=sgpr(sTmp+3), src0=sgpr(sTmp+3), src1=sgpr(sIptPad),
                               comment="dpSectionSize = dpTiles * ItersPerTile"))

            mod.add(SMulI32(dst=sgpr(sTmp+1), src0=sgpr("skGrid"), src1=sgpr(sIptPad),
                               comment="DP iterations shift"))
        mod.add(SAddU32(dst=sgpr(sTmp+1), src0=sgpr(sTmp+1), src1=sgpr("PersistentIteration"),
                           comment="Add DP shift"))
        mod.add(SCmpLtU32(src0=sgpr(sTmp+1), src1=sgpr(sTmp+3),
                             comment="Check if still in DP section"))
        mod.add(SCBranchSCC1(labelName=skUpdateDone.getLabelName(),
                                comment="Done update"))
        mod.add(SMovB32(dst=sgpr(sTmp+1), src=sgpr(sTmp+2),
                           comment="SK iterations shift"))
        mod.add(SCmpLeU32(src0=sgpr(sTmp+3), src1=sgpr("PersistentIteration"),
                             comment="Check if continuing in SK section"))
        mod.add(SCBranchSCC1(labelName=skUpdateDone.getLabelName(),
                                comment="Done update"))

        # Switch from DP to SK (per-tile extras when applicable)
        sSkExtraIters = writer.sgprPool.checkOut(1, "extraIters")
        sIter = writer.sgprPool.checkOut(2, "SKIter")
        mod.add(self.skExtraIters(writer, kernel, sSkExtraIters, sIter))
        self.skAssignIters(writer, kernel, mod, sSkExtraIters, sIter, skConstsInVgprs=False)
        writer.sgprPool.checkIn(sSkExtraIters)
        writer.sgprPool.checkIn(sIter)
        mod.add(SAddU32(dst=sgpr(sTmp+1), src0=sgpr("PersistentIteration"), src1=sgpr(sTmp+3),
                           comment="Offset to start of SK section"))
        mod.add(SAddU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"),
                           src1=sgpr(sTmp+3), comment="Offset to start of SK section"))
        with writer.allocTmpSgpr(1, tag="TotalIters") as tmpTotalIters:
            sTotalIters = tmpTotalIters.idx
            mod.add(self.computeTotalIters(writer, kernel, sTotalIters))
            mod.add(SMinU32(dst=sgpr("PersistentIterationEnd"), src0=sgpr("PersistentIterationEnd"),
                               src1=sgpr(sTotalIters),
                               comment="Cap ending iter at total SK iters"))
            mod.add(SCmpLtU32(src0=sgpr("PersistentIteration"), src1=sgpr(sTotalIters),
                                 comment="Make sure there's work to do"))
        mod.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))

        mod.add(skUpdateDone)
        return mod, sTmp

    def finishStaticTile(self, writer, kernel, tPA, tPB, sTmp):
        mod = Module("StreamK static tile completion")
        # Map SK index to WG
        mod.add(self.tileIndexToWorkGroup(writer, kernel, sTmp))

        # alpha == 0 short-circuit (static path)
        alphaLabelS = Label(writer.labels.getNameInc("SKAlphaCheck"), "")
        mod.add(BranchIfNotZero("Alpha",
                                   kernel["ProblemType"]["ComputeDataType"].toEnum(),
                                   alphaLabelS))
        mod.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0,
                             comment="does wg start tile?"))
        skCloseLoopLabelS = Label("PersistentLoopClose", "")
        mod.add(writer.longBranchScc0(skCloseLoopLabelS, posNeg=1))
        mod.add(SMovB32(dst=sgpr("StreamKLocalEnd"), src=sgpr("ItersPerTile"),
                           comment="Skip iterations"))
        mod.add(alphaLabelS)

        writer.sgprPool.checkIn(sTmp)
        return mod


    # ------------------------------------------------------------------
    # Common delegations
    # ------------------------------------------------------------------
    def computeLoadSrd(self, writer, kernel, tP, sTmp):
        module = Module("StreamK Hybrid computeLoadSrd")
        module.add(self.computeLoadSrdCommon(writer, kernel, tP, sTmp))
        return module

    def computeStoreSrdStart(self, writer, kernel):
        module = Module("StreamK Hybrid computeStoreSrdStart")
        module.add(self.computeStoreSrdStartCommon(writer, kernel))
        return module

    def graAddresses(self, writer, kernel, tP, vTmp):
        module = Module("StreamK Hybrid graAddresses")
        module.add(self.graAddressesCommon(writer, kernel, tP, vTmp))
        return module

    def declareStaggerParms(self, writer, kernel):
        module = Module("StreamK Hybrid declareStaggerParms")
        module.add(self.declareStaggerParmsCommon(writer, kernel))
        return module

    def tailLoopNumIter(self, writer, kernel, loopCounter):
        module = Module("StreamK Hybrid tailLoopNumIter")
        module.add(self.tailLoopNumIterCommon(writer, kernel, loopCounter))
        return module

    def calculateLoopNumIter(self, writer, kernel, loopCounterName, loopIdx, tmpSgprInfo):
        module = Module("StreamK Hybrid calculateLoopNumIter")
        module.add(self.calculateLoopNumIterCommon(writer, kernel, loopCounterName, loopIdx, tmpSgprInfo))
        return module

    # ------------------------------------------------------------------
    # SK4-style partial-index helpers (used by the dynamic side of
    # partialsWriteProcedure and the dynamic SRD setup in writePartials).
    # Note: SK5 uses SKTiles (uppercase) as the SK4-dedicated tile count.
    # ------------------------------------------------------------------
    def calculateFirstPartialIdx(self, writer, kernel, sPartialIdx):
        module = Module("StreamK Hybrid calculateFirstPartialIdx")
        module.add(self.calculatePartialTile(writer, kernel, sPartialIdx))
        module.add(SMulI32(dst=sgpr(sPartialIdx),
                           src0=sgpr(sPartialIdx), src1=sgpr("SKSplit"),
                           comment="PartialIdxBase = PartialTile * SKSplit"))
        return module

    def calculatePartialIdx(self, writer, kernel, sPartialIdx):
        module = Module("StreamK Hybrid calculatePartialIdx")
        module.add(self.calculateFirstPartialIdx(writer, kernel, sPartialIdx))
        module.add(SAddU32(dst=sgpr(sPartialIdx),
                           src0=sgpr(sPartialIdx), src1=sgpr("StreamKPartialIdx"),
                           comment="Offset to correct partials tile"))
        return module

    # ------------------------------------------------------------------
    # Dynamic parallel reduction (PostGSU): every work item is one part of a
    # split tile and stores its unscaled partial to its part's workspace slot
    # through the static parallel reduction's GSU store, then returns to its
    # queue; the PostGSU kernel sums the slots and applies the epilogue.
    # ------------------------------------------------------------------
    def extractDynamicParallelMode(self, writer, kernel):
        """Dynamic preLoop: move _HYBRID_DYNAMIC_PARALLEL_BIT of SKTiles into
        the WorkAssignmentMode flag _HYBRID_PARALLEL_REDUCTION_FLAG_BIT and
        clear it. Must run before anything reads the tile count."""
        mod = Module("Hybrid dynamic parallel mode")
        if not self.usesDynamicParallel(writer, kernel):
            return mod
        mod.add(SBitcmp1B32(src0=sgpr("SKTiles"), src1=_HYBRID_DYNAMIC_PARALLEL_BIT,
                            comment="parallel reduction bit"))
        with writer.allocTmpSgpr(1, tag="dynParallelFlag") as tmpRes:
            mod.add(SCSelectB32(dst=sgpr(tmpRes.idx), src0=hex(1 << _HYBRID_PARALLEL_REDUCTION_FLAG_BIT),
                                src1=0, comment="parallel reduction flag"))
            mod.add(SOrB32(dst=sgpr("WorkAssignmentMode"), src0=sgpr("WorkAssignmentMode"),
                           src1=sgpr(tmpRes.idx), comment="set the parallel reduction flag"))
        mod.add(SAndB32(dst=sgpr("SKTiles"), src0=sgpr("SKTiles"),
                        src1=hex(~(1 << _HYBRID_DYNAMIC_PARALLEL_BIT) & 0xFFFFFFFF),
                        comment="clear the parallel reduction bit from SKTiles"))
        return mod

    def selectDynamicParallelSlot(self, writer, kernel):
        """Per work item: the parallel store indexes the workspace slot by
        SkPartialIdx, as the static parallel path does. SkPartialIdx aliases
        Beta, which no parallel store reads (the PostGSU kernel applies it).
        With the flag set this overwrites Beta for the rest of the kernel, which
        is safe only because every tile is split, so no work item stores a whole
        tile with Beta; the host asserts SKTiles == tiles before it sets the
        mode bit."""
        mod = Module("Hybrid dynamic parallel slot")
        if not self.usesDynamicParallel(writer, kernel):
            return mod
        mod.add(SBitcmp1B32(src0=sgpr("WorkAssignmentMode"), src1=_HYBRID_PARALLEL_REDUCTION_FLAG_BIT,
                            comment="dynamic with parallel reduction?"))
        mod.add(SCSelectB32(dst=sgpr("SkPartialIdx"), src0=sgpr("StreamKPartialIdx"),
                            src1=sgpr("SkPartialIdx"), comment="parallel: output slot = part"))
        return mod

    def usesDynamicParallel(self, writer, kernel):
        uses = usesStreamKDynamicParallel(kernel["DebugStreamK"], kernel["StreamKAtomic"],
                                          writer.isPrefetchAcrossPersistentEnabled(kernel))
        # Must match the SupportStreamKDynamicParallel the host sets the bit on.
        _assertAdvertised(kernel, "SupportStreamKDynamicParallel", uses)
        return uses

    # ------------------------------------------------------------------
    # storeBranches: runtime dispatch between SK4 inlined body and SK3
    # storeBranchesCommon. Both paths terminate with their own internal
    # SK_Store label and fall through to the actual store sequence, so we
    # need an explicit SBranch over the static body after the dynamic
    # body completes.
    # ------------------------------------------------------------------
    def storeBranches(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct):
        module = Module("StreamK Hybrid storeBranches")
        memOrder = Component.StreamKMemoryOrdering.find(writer)

        if kernel["StreamKAtomic"]:
            return module

        def emitDynamicStore(mod):
            if self.usesArrivalFixup(writer, kernel):
                mod.add(self.arrivalStoreBranches(writer, kernel, skPartialsLabel, vectorWidths,
                                                  elements, tmpVgpr, cvtVgprStruct))
                return
            skStoreLabel = Label(writer.labels.getNameInc("SK_Store"), "")
            skFixupLabel = Label(writer.labels.getNameInc("SK_Fixup"), "")

            tmpSgpr = writer.sgprPool.checkOut(4, "globalWriteElements")
            mod.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr("ItersPerTile"),
                              comment="does wg finish tile?"))
            mod.add(writer.longBranchScc0(skPartialsLabel, posNeg=1))

            if kernel["DebugStreamK"] & 1 == 0:
                mod.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0,
                                  comment="does wg start tile?"))
                mod.add(SCBranchSCC1(labelName=skStoreLabel.getLabelName(),
                                     comment="Branch if started and finished tile, go to regular store code"))

                sPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
                mod.add(self.calculateFirstPartialIdx(writer, kernel, sPartialIdx))

                sFixupEnd = writer.sgprPool.checkOut(1, "FixupEnd")
                mod.add(SAddU32(dst=sgpr(sFixupEnd), src0=sgpr(sPartialIdx),
                                src1=sgpr("StreamKPartialIdx"),
                                comment="Final partial tile index"))

                mod.add(skFixupLabel)

                mod.add(SLShiftLeftB32(dst=sgpr(tmpSgpr), src=sgpr(sPartialIdx),
                                       shiftHex=log2(4),
                                       comment="flag offset based on partial index"))
                mod.add(SAddU32(dst=sgpr(tmpSgpr), src0=sgpr(tmpSgpr), src1=Component.WorkAssignment.find(writer).flagsBaseOffset(writer, kernel),
                                comment="Offset flags to come after the work queues"))
                mod.add(memOrder.readFlag(writer, dst=tmpSgpr+2, soffset=sgpr(tmpSgpr)))
                if kernel["DebugStreamK"] & 2 == 0:
                    mod.add(SCmpEQU32(src0=sgpr(tmpSgpr+2), src1=1, comment="check if ready"))
                    mod.add(SCBranchSCC0(labelName=skFixupLabel.getLabelName(),
                                         comment="if flag not set, wait and check again"))
                    mod.add(memOrder.acquireFence(writer))

                mod.add(SBarrier(comment="wait for all workgroups before resetting flag"))
                skipFlagReset = Label(writer.labels.getNameInc("SK_SkipFlagReset"), "")
                mod.add(VReadfirstlaneB32(dst=sgpr(tmpSgpr+2), src=vgpr("Serial"),
                                          comment="Wave 0 updates flags"))
                mod.add(SCmpEQU32(src0=sgpr(tmpSgpr+2), src1=0, comment="Check for wave 0"))
                mod.add(SCBranchSCC0(labelName=skipFlagReset.getLabelName(),
                                    comment="Skip flag reset"))
                # (tmpSgpr+2) is 0 on wave 0 (Serial==0); use it to reset the flag
                mod.add(self.emitFlagStore(writer, src=sgpr(tmpSgpr+2), soffset=sgpr(tmpSgpr),
                                           comment="reset flag"))
                mod.add(skipFlagReset)
                writer.sgprPool.checkIn(tmpSgpr)

                fixupEdge = [False]
                mod.add(self.fixupStep(writer, kernel, vectorWidths, elements,
                                       fixupEdge, tmpVgpr, cvtVgprStruct, sPartialIdx))

                mod.add(SAddU32(dst=sgpr(sPartialIdx), src0=sgpr(sPartialIdx), src1=1,
                                comment="next partial tile index"))
                mod.add(SCmpLtU32(src0=sgpr(sPartialIdx), src1=sgpr(sFixupEnd),
                                  comment="done loading partial tiles?"))
                mod.add(SCBranchSCC1(labelName=skFixupLabel.getLabelName(),
                                     comment="Branch to continue fixup loop"))

                writer.sgprPool.checkIn(sFixupEnd)
                writer.sgprPool.checkIn(sPartialIdx)
            else:
                writer.sgprPool.checkIn(tmpSgpr)

            mod.add(skStoreLabel)

        def emitStaticStore(mod):
            mod.add(self.storeBranchesCommon(writer, kernel, skPartialsLabel,
                                             vectorWidths, elements, tmpVgpr, cvtVgprStruct))

        Component.WorkAssignment.find(writer).dispatch(writer, module, "Store", emitDynamicStore, emitStaticStore)
        return module

    # ------------------------------------------------------------------
    # writePartials: runtime dispatch only for the workspace SRD setup;
    # partialsWriteProcedure itself handles the SK5 flag-offset branch
    # internally (modified above), so we call it once per edge.
    # ------------------------------------------------------------------
    def writePartials(self, writer, kernel, skPartialsLabel, vectorWidths, elements, tmpVgpr, cvtVgprStruct, endLabel):
        module = Module("StreamK Hybrid writePartials")

        if kernel["StreamKAtomic"]:
            return module

        module.add(skPartialsLabel)
        if kernel["DebugStreamK"] & 2 != 0:
            return module

        edges = [False]
        partialsLabels = {}
        for edge in edges:
            partialsLabels[edge] = Label(writer.labels.getNameInc("GW_Partials_E%u" % (1 if edge else 0)), comment="")

        for edge in edges:
            module.add(partialsLabels[edge])

            def emitDynamicSrd(mod):
                sPartialIdx = writer.sgprPool.checkOut(1, "PartialIdx")
                mod.add(self.calculatePartialIdx(writer, kernel, sPartialIdx))
                mod.add(self.computeWorkspaceSrd(writer, kernel, sgpr(sPartialIdx)))
                writer.sgprPool.checkIn(sPartialIdx)

            def emitStaticSrd(mod):
                mod.add(self.computeWorkspaceSrd(writer, kernel, sgpr("PersistentWorkGroupIndex")))

            Component.WorkAssignment.find(writer).dispatch(writer, module, "PartialsSrd", emitDynamicSrd, emitStaticSrd)

            module.add(self.partialsWriteProcedureInPlace(writer, kernel, vectorWidths, elements, edge, tmpVgpr,
                                                          cvtVgprStruct, endLabel))

        return module

    def initializeSrdAddressFlagsCheck(self, GeneralBatchedGemmSrdInitiation):
        module = Module("StreamK Hybrid initializeSrdAddressFlagsCheck")
        module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="Check for synchronizer"))
        module.add(SCBranchSCC0(labelName=GeneralBatchedGemmSrdInitiation.getLabelName(), comment="Parallel Reduction for General Batched GEMM, Srd initialized to workspace"))
        return module

    def routeToGeneralBatchedOrStridedBatched(self, writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel):
        module = Module("StreamK Hybrid routeToGeneralBatchedOrStridedBatched")
        module.add(self.stridedBatchOrGeneralBatch(writer, stridedBatchedGemmLoad, generalBatchedGemmLoad, kernel))
        return module

    def kernelEnd(self, writer, kernel):
        module = Module("StreamK Hybrid kernelEnd")

        # Per-queue atomic_inc auto-resets; no kernelEnd reset needed.

        return module


class StreamKKernelState:
  def isPersistentConstantsToVgprEnabled(self, kernel, name=None):
    # With `name`, additionally asks whether that particular constant is parked.
    # The parked set is not all-or-nothing: see persistentConstVgprNames.
    if name is not None:
      return name in self.persistentConstVgprNames(kernel)
    # Variants that mark keepsConstantsInSgpr=True (the dynamic
    # per-XCD path references SK kernarg constants directly) cannot
    # cache them in VGPRs on gfx1250.
    if isPersistentDataParallel(kernel) or self.states.tileProcessing.keepsConstantsInSgpr:
      return False
    if kernel["ISA"] == IsaVersion(12,5,0):
      return True
    # gfx950 + PostLoopStoreInNll: the fused epilogue store (subtile) needs
    # transient SGPRs while the main-loop + StreamK SGPRs are still live, and the
    # base kernel already sits near the SGPR cap (~100/102). Caching the persistent
    # constant kernargs in statically-allocated VGPRs -- values preserved across the
    # persistent tile loop, read back via v_readfirstlane at use sites -- frees
    # those SGPRs for the fused store. Scoped to PLSIN so non-fused gfx950 StreamK
    # kernels are unaffected.
    if kernel["ISA"] == IsaVersion(9,5,0) and kernel.get("PostLoopStoreInNll"):
      return True
    return False

  def persistentConstVgprNames(self, kernel):
    """Persistent constants parked in VGPRs, in VGPR-slot order.

    gfx1250 parks the whole set -- that is what the mechanism was built for.

    gfx950 + PostLoopStoreInNll parks the same set. Its store epilogue peaks at
    104 against a MaxSgpr of 102 on the large tiles, so only 2 registers are
    missing, and what matters is that the freed slots form a CONTIGUOUS run: the
    allocations that set the peak (SrdA/B/MXSA/MXSB, then the store batch temp)
    need 4- and 2-aligned blocks, so scattered single-register holes let nothing
    compact. Parking the whole kernarg run is what keeps it contiguous.
    """
    if not self.isPersistentConstantsToVgprEnabled(kernel):
      return []
    names = ["ItersPerTile", "MagicNumberItersPerTile", "MagicShiftItersPerTile", "SKItersPerWG"]
    if hasStaticAssignment(kernel):
      names += ["skGrid", "skTiles"]
    # PersistentWorkGroupIndex is a var rather than a kernel arg; it gets a slot
    # but no save, so it trails the kernarg run.
    names.append("PersistentWorkGroupIndex")
    return names

  def readbackPersistentConst(self, kernel, dst, name):
    """Read a parked persistent constant back into `dst`, or nothing if it is not
    parked -- in which case `dst` is already the constant's own SGPR name, as
    returned by acquirePersistentConstSgpr."""
    module = Module("readback %s" % name)
    if self.isPersistentConstantsToVgprEnabled(kernel, name):
      module.add(VReadfirstlaneB32(dst=sgpr(dst), src=vgpr(self.states.persistentConstVgprs[name])))
    return module

  def acquirePersistentConstSgpr(self, kernel, name):
    if self.isPersistentConstantsToVgprEnabled(kernel, name):
      idx = self.sgprPool.checkOut(1, name, preventOverflow=False)
      if idx + 1 > self.states.regCaps["MaxSgpr"]:
        self.setOverflowedResources(kernel, 2)
      return idx
    return name

  def releasePersistentConstSgpr(self, nameOrIdx):
    if isinstance(nameOrIdx, int):
      self.sgprPool.checkIn(nameOrIdx)

  def movePersistentConstantsToVgpr(self, kernel):
    """Move StreamK constant SGPRs (kernel args) to VGPRs to reduce SGPR pressure.

    Uses statically allocated VGPRs (startVgprPersistentConsts) that don't overlap with
    MXS/ValuAB/ValuC regions. At usage sites, v_readfirstlane_b32 brings values
    back to temp SGPRs as needed.
    """
    module = Module("Move StreamK constants to VGPRs")
    self.states.persistentConstVgprs = {}

    consts = [n for n in self.persistentConstVgprNames(kernel)
              if n != "PersistentWorkGroupIndex"]

    baseVgpr = self.states.startVgprPersistentConsts
    for i, name in enumerate(consts):
      v = baseVgpr + i
      self.states.persistentConstVgprs[name] = v
      module.add(VMovB32(dst=vgpr(v), src=sgpr(name), comment="Save %s to VGPR v%u" % (name, v)))

    # Fully free the SGPR slots so defineVariableSgprs can reuse them.
    # undefineSgpr checks them back into sgprPool (Available) AND emits
    # .set UNDEF so the assembler catches any stale references.
    # addSgprVarToPool would only put them in freeSgprVarPool which
    # defineSgpr intentionally blocks from reuse (see defineSgpr lines 514-518).
    for name in consts:
      module.add(self.undefineSgpr(name))

    # PersistentWorkGroupIndex is a var (not kernel arg) — value set later in preLoop
    v = baseVgpr + len(consts)
    self.states.persistentConstVgprs["PersistentWorkGroupIndex"] = v

    return module
