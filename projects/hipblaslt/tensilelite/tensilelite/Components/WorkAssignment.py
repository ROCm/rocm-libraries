# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Work assignment, reservation, worker mapping, and synchronization."""

from contextlib import nullcontext
from dataclasses import dataclass
from rocisa.code import Module, Label
from rocisa.register import RegisterPool
from rocisa.container import sgpr, vgpr, SMEMModifiers, GLOBALModifiers, EXEC, ContinuousRegister, DSModifiers, MemTokenData
from rocisa.instruction import SMovB32, VMovB32, VReadfirstlaneB32, SCmpEQU32, SCBranchSCC1, SBranch, SAddCU32, SAddU32, SAndB32, SBitcmp1B32, SBarrier, SCBranchSCC0, SCMovB32, SCSelectB32, SCmpGeU32, SCmpLtU32, SCmpGtU32, SCmpGeI32, SCmpGtI32, SCmpLtI32, SAbsI32, SMinU32, SLShiftLeftB32, SLShiftRightB32, VLShiftLeftB32, SMovB64, SMulI32, SNop, SOrB32, SSubU32, SXorB32, SWaitAlu, SWaitCnt, SWaitXCnt, VSubU32, VCmpXEqU32, GlobalAtomicIncU32Saddr, SLongBranchNegative, SAtomicInc, DSLoadB32, DSStoreB32
import abc
import re
from ..AsmMemoryHelpers import isTensorLoadNoopAtomic, ldsMemTokens, ldsNoopAtomic, stinkyTofuSchedules, \
    tensorLoadNoopAtomic
from ..Component import Component
from ..Common import log2, clusterEnabled, persistentSpatialCluster
from ..Common.DebugInstrMask import keepInstrComment
from rocisa.enum import CacheScope
from rocisa.functions import scalarUInt32DivideAndRemainder, scalarStaticDivideAndRemainder
from ..ExecutionPolicy import hasDynamicAssignment, hasDynamicPath, hasHybridAssignment, isStreamKSpatialCluster

@dataclass(frozen=True)
class QueuePartition:
    """Live ABI names supplied by the K-partition interpretation."""
    grid: str
    total_items: str
    address: str
    raw_rank: str
    sticky_empty: str
    launch_rank: str = "PersistentWorkGroupIndex"
    unique_labels: bool = False

@dataclass(frozen=True)
class StaticPartition:
    """Registers describing the remaining work for one static workgroup.

    The cursor identifies its next assignment; bound is the exclusive end.
    DataParallel uses output tile IDs (tile_units=True), while StreamK uses
    K-iteration positions so assignments may begin or end inside an output tile.
    """
    cursor: str
    bound: str
    grid: str
    initial_rank: str
    tile_units: bool = False

RESERVED_MASK = 0x80000000

def _mailboxLds0Token(writer):
    return MemTokenData([writer.states.memTokenLdsBuffer0])

def _mailboxNoopAtomicOn(kernel):
    """Whether the work-item mailbox runs the LDS no-op atomic: in a TDMStoreInst kernel with tensor loads the mailbox
    lies in TDM buffer 0, which the tile's first tensor loads write, and only DynamicWorkQueue and Hybrid kernels publish
    work items through it."""
    return isTensorLoadNoopAtomic(kernel) and kernel["WorkAssignment"] in ("DynamicWorkQueue", "Hybrid")


def _emitMailboxAddressAndWave0Skip(writer, module, vLocalAddress, skipLabel,
                                    preventOverflow=True, scratchSgprs=None):
    # Per-wave mailbox slot in LDS[0..124]: (Serial<<2) - (tid0<<2).
    # tid0 is firstlane(Serial). Serial is written at kernel start.
    # scratchSgprs: optional two dead sgprs to use instead of checking out.
    if scratchSgprs is None:
        sTid0 = writer.sgprPool.checkOut(1, "MailboxFirstTid", preventOverflow=preventOverflow)
        sBase = writer.sgprPool.checkOut(1, "MailboxWaveBase", preventOverflow=preventOverflow)
    else:
        sTid0, sBase = scratchSgprs
    module.add(VReadfirstlaneB32(dst=sgpr(sTid0), src=vgpr("Serial"),
                                 comment="wave first thread id from Serial"))
    module.add(VLShiftLeftB32(dst=vgpr(vLocalAddress), src=vgpr("Serial"), shiftHex=log2(4),
                              comment="Serial * 4"))
    # firstlane dest is an SGPR; wait before the wave-base SALU.
    module.add(SNop(waitState=2, comment="wait after readfirstlane before SALU"))
    module.add(SWaitAlu(va_sdst=0, comment="va_sdst: firstlane(Serial) ready for wave-base SALU"))
    module.add(SLShiftLeftB32(dst=sgpr(sBase), src=sgpr(sTid0), shiftHex=log2(4),
                              comment="wave base in bytes"))
    module.add(VSubU32(dst=vgpr(vLocalAddress), src0=vgpr(vLocalAddress), src1=sgpr(sBase)))
    if scratchSgprs is None:
        writer.sgprPool.checkIn(sBase)
    module.add(SCmpEQU32(src0=sgpr(sTid0), src1=0, comment="Check for wave 0"))
    if scratchSgprs is None:
        writer.sgprPool.checkIn(sTid0)
    module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="Skip work item"))


def _emitWorkItemMailbox(writer, module, vLocalAddress, vWaveWorkItemIdx, skipLabel,
                         sWorkItemIdx=None, noopAtomicKernel=None):
    # Mailbox DS ops occupy LDS[0..124] (TDM buffer 0). Token them as LDS0
    # so the scheduler places a publish fence between store and load, and a
    # release before the next LDS0 write. WG barriers stay untokened.
    mailboxToken = _mailboxLds0Token(writer)
    storeInst = DSStoreB32(dstAddr=vgpr(vLocalAddress), src=vgpr(vWaveWorkItemIdx),
                           ds=DSModifiers(offset=0),
                           comment=keepInstrComment(writer))
    storeInst.setMemToken(mailboxToken)
    module.add(storeInst)
    if noopAtomicKernel is None:
        module.add(SWaitCnt(dscnt=0))
    module.add(skipLabel)
    if noopAtomicKernel is not None:
        # The tile's first tensor loads write these bytes, and s_wait_dscnt 0 alone does not order the store of wave 0
        # with them, so each wave runs the LDS no-op atomic before the publish barrier; one dscnt wait after the OR
        # completes the store and the OR. The index registers are free until the read below refills them.
        assert sWorkItemIdx is not None and noopAtomicKernel["WavefrontSize"] == 32, \
            "the no-op atomic of the mailbox saves exec_lo in the one work item SGPR"
        module.add(ldsNoopAtomic(vWaveWorkItemIdx, vWaveWorkItemIdx, sWorkItemIdx, noopAtomicKernel["WavefrontSize"], 0,
                                 ldsMemTokens(writer.states) | {writer.states.memTokenLdsBuffer0},
                                 "before the tile's tensor loads", stinkyTofuSchedules(noopAtomicKernel)))
        module.add(SWaitCnt(dscnt=0, comment="mailbox store and the no-op atomic done"))
    module.add(SBarrier(comment="mailbox publish: wave 0 store visible"))
    loadInst = DSLoadB32(dst=vgpr(vWaveWorkItemIdx), src=vgpr(vLocalAddress),
                         ds=DSModifiers(offset=0),
                         comment=keepInstrComment(writer))
    loadInst.setMemToken(_mailboxLds0Token(writer))
    module.add(loadInst)
    module.add(SWaitCnt(dscnt=0))
    if sWorkItemIdx is not None:
        module.add(VReadfirstlaneB32(dst=sgpr(sWorkItemIdx), src=vgpr(vWaveWorkItemIdx),
                                     comment="Read work item index from vgpr"))
        module.add(SBarrier(comment="mailbox index visible to all waves"))


def _extract_hybrid_mode():
    """Extract SK5 mode bit 30 into WorkAssignmentMode; clear it in MagicShiftItersPerTile."""
    module = Module("SK5 mode extraction")
    module.add(SLShiftRightB32(dst=sgpr("WorkAssignmentMode"),
                               src=sgpr("MagicShiftItersPerTile"),
                               shiftHex=hex(30),
                               comment="SK5: shift mode bit (bit 30) down"))
    module.add(SAndB32(dst=sgpr("WorkAssignmentMode"),
                       src0=sgpr("WorkAssignmentMode"),
                       src1=hex(0x1),
                       comment="SK5: isolate mode bit -> WorkAssignmentMode"))
    # Clear MagicShift bit 30 by XOR with (HybridMode << 30). HybridMode
    # is the extracted mode, so the clear is RAW on extract. Restore
    # HybridMode to 0/1 afterward.
    module.add(SLShiftLeftB32(dst=sgpr("WorkAssignmentMode"),
                              src=sgpr("WorkAssignmentMode"),
                              shiftHex=hex(30),
                              comment="SK5: mode bit back to bit 30 for XOR-clear"))
    module.add(SXorB32(dst=sgpr("MagicShiftItersPerTile"),
                       src0=sgpr("MagicShiftItersPerTile"),
                       src1=sgpr("WorkAssignmentMode"),
                       comment="SK5: clear bit 30 via XOR of extracted mode"))
    module.add(SLShiftRightB32(dst=sgpr("WorkAssignmentMode"),
                               src=sgpr("WorkAssignmentMode"),
                               shiftHex=hex(30),
                               comment="SK5: restore HybridMode to 0/1"))
    return module


class WorkAssignment(Component):
    def _clusterElectArriveSignal(self, writer, module, *, labelBase, electTag, wait=False):
        skipSignal = Label(label=writer.labels.getNameInc(labelBase), comment='')
        elect = writer.sgprPool.checkOut(1, electTag)
        module.add(VReadfirstlaneB32(dst=sgpr(elect), src=vgpr('Serial'), comment='wave 0 signals the cluster'))
        module.add(SCmpEQU32(src0=sgpr(elect), src1=0, comment='Check for wave 0'))
        module.add(SCBranchSCC0(labelName=skipSignal.getLabelName(), comment='only wave 0 signals the cluster'))
        module.add(SBarrier(True, False, True, comment='cluster_barrier signal (arrive)'))
        module.add(skipSignal)
        if wait:
            module.add(SBarrier(True, True, True, comment='cluster_barrier wait'))
        writer.sgprPool.checkIn(elect)
        return module

    def persistentMulticastPrologueSignal(self, writer, kernel):
        module = Module('Persistent multicast prologue signal')
        if not (persistentSpatialCluster(kernel) and kernel.get("ClusterBarrier", True)):
            return module
        assert writer.states.asmCaps.get('HasClusterBarrier', False), 'cluster B-multicast requires the HasClusterBarrier asm capability'
        module.addComment0('cluster B-multicast: elect wave 0 to signal the cluster barrier (pairs first-load wait)')
        self._clusterElectArriveSignal(writer, module, labelBase='PersistentMC_SkipSignal', electTag='PersistentMulticastElect')
        return module

    def persistentClusterPrefetchHandoff(self, writer, kernel):
        """Release PAP's destination bank across all multicast peers.

        A local barrier cannot keep a peer's multicast load out of this
        workgroup's LDS, so every wave drains its reads and the cluster
        completes one arrive/wait phase before the first prefetch is issued.
        """
        module = Module('Persistent cluster PAP handoff')
        module.add(self.persistentClusterPrefetchRelease(writer, kernel))
        module.add(self.persistentClusterPrefetchAcquire(writer, kernel))
        return module

    def persistentClusterPrefetchRelease(self, writer, kernel):
        """First half of the PAP handoff: this workgroup releases the destination bank.

        Every path that emits it must reach persistentClusterPrefetchAcquire
        before it writes that bank.
        """
        assert writer.states.asmCaps.get('HasClusterBarrier', False), 'cluster B-multicast requires the HasClusterBarrier asm capability'
        module = Module('Persistent cluster PAP release')
        module.add(SWaitCnt(dscnt=0, comment='PAP: finish reads of the next-tile LDS bank'))
        module.add(SBarrier(comment='PAP: all waves release the multicast destination bank'))
        self._clusterElectArriveSignal(writer, module, labelBase='PersistentMC_SkipPapSignal',
                                       electTag='PersistentMulticastPapElect')
        return module

    def persistentClusterPrefetchAcquire(self, writer, kernel):
        """Second half of the PAP handoff: every peer has released the bank."""
        module = Module('Persistent cluster PAP acquire')
        module.add(SBarrier(True, True, True, comment='cluster_barrier wait'))
        return module

    def persistentTileHandoff(self, writer, kernel):
        """Emit both phases when the caller unconditionally re-enters."""
        always, beforeReentry = self.splitPersistentTileHandoff(writer, kernel)
        module = Module("Persistent tile handoff")
        module.add(always)
        module.add(beforeReentry)
        return module

    def splitPersistentTileHandoff(self, writer, kernel):
        """Return (always, beforeReentry) synchronization for this tile.

        Emit always before checking for exit, then beforeReentry only when
        re-entering the persistent loop. Keep compute, epilogue, queue and cluster
        requirements together, outside the main-loop barrier planner.
        """
        always = Module("Persistent tile completion")
        beforeReentry = Module("Persistent tile handoff")
        debug = kernel.get("DebugPersistentKernelLoopForever", False)
        # The next tile's prologue writes LDS (local writes, DirectToLds or TDM
        # loads) that slower waves may still read in this tile's epilogue, e.g.
        # bias or scaleAlphaVec staging, so every multi-wave kernel needs the fence.
        multiWave = kernel["NumThreads"] > kernel["WavefrontSize"]
        tdm = multiWave and (kernel.get("enableTDMA", False) or kernel.get("enableTDMB", False))
        epilogue = (kernel.get("_PersistentVectorEpilogueLds", False)
                    and not kernel["PrefetchAcrossPersistent"])
        cluster = persistentSpatialCluster(kernel) and kernel.get("ClusterBarrier", True)
        # Hybrid calls the concrete assignment's closeLoop. Debug bypasses the queue.
        queue = self.kernel["WorkAssignment"] == "DynamicWorkQueue" and not debug
        # The next tile's tensor loads can follow DS stores of this tile on every path into the handoff, a tile that
        # ends without a TDM store included, so each wave runs the no-op atomic ahead of the barrier where there is one.
        noopAtomic = isTensorLoadNoopAtomic(kernel)
        if not (multiWave or epilogue or cluster or queue):
            if noopAtomic:
                beforeReentry.add(tensorLoadNoopAtomic(writer, kernel, "before the next tile's tensor loads"))
            return always, beforeReentry
        if cluster and self.earlyTileCloseArrive(writer, kernel):
            # Nothing after the early site touches LDS or tensor memory, so there is no TDM store (which
            # isTensorLoadNoopAtomic needs) and no LDS-staged epilogue: neither fence below is skipped.
            assert not noopAtomic and not epilogue, "early tile-close arrive in a kernel whose store touches LDS"
            return always, beforeReentry

        # Preserve the epilogue's exit fence; it also covers re-entry.
        fence = always if epilogue else beforeReentry
        dsWait = multiWave or epilogue or cluster
        if noopAtomic:
            fence.add(tensorLoadNoopAtomic(writer, kernel, "before the next tile's tensor loads", wait=not dsWait))
        if dsWait:
            # DS-only: disjoint PAP tensor loads need not complete at this boundary.
            fence.add(SWaitCnt(dscnt=0, comment="finish LDS reads before next persistent tile"))
        barrier = SBarrier(comment="hand epilogue LDS back to persistent compute" if epilogue
                           else "hand compute LDS back to persistent TDM prefetch" if tdm
                           else "Sync before persistent re-entry")
        if epilogue:
            barrier.setMemToken(MemTokenData([writer.states.memTokenEpilogue]))
        fence.add(barrier)

        if cluster:
            assert writer.states.asmCaps.get('HasClusterBarrier', False), 'persistent cluster handoff requires HasClusterBarrier'
            if debug:
                # Debug forces re-entry even after exhaustion. Keep its local
                # fence above, but do not signal a nonexistent next cluster tile.
                partition = Component.TileProcessingStrategy.find(writer).staticPartition()
                skipArrive = Label(writer.labels.getNameInc('PersistentMC_SkipNextTileArrive'), '')
                beforeReentry.add(SCmpGeU32(src0=sgpr(partition.cursor), src1=sgpr(partition.bound), comment='no next tile: nothing to arrive for'))
                beforeReentry.add(SCBranchSCC1(labelName=skipArrive.getLabelName()))
            # Normal StaticGrid re-entry is already guarded by its exit check.
            self._clusterElectArriveSignal(writer, beforeReentry, labelBase='PersistentMC_SkipTileSignal', electTag='PersistentMulticastTileElect')
            if debug:
                beforeReentry.add(skipArrive)
        return always, beforeReentry

    def earlyTileCloseArrive(self, writer, kernel):
        """Move the tile handoff (LDS drain, local barrier, elected cluster arrive) to
        right after endSummation, or return False to keep it at the tile close.

        The arrive tells the peers this workgroup no longer reads the LDS their
        multicast loads for the next tile write, and the local barrier hands this
        workgroup's own banks to its next-tile loads. Every compute LDS read of a
        tile is done by endSummation, so the handoff can go there unless the store
        path still touches LDS (StreamK arrival mailbox, LocalSplitU reduction,
        epilogue vectors, StoreRemap, TDM store), or a path reaches the close
        without passing here: then it stays at the close. The arrive keeps the
        close's guard, so each tile still arrives once, only when a next tile will
        wait for it; the local fence runs on every tile, which also serves the debug
        loop's re-entry after the last tile.

        The decision reads the emitted body, so closeLoop must run after the store
        is in it. A path bypasses the site when an instruction before it names the
        close or any label after it, whatever the branch form.

        The elect SGPR is checked out here but written at the site, so it must be
        free at both: one the store frees (its kernarg SGPRs) is live at the site.
        If none is, the handoff stays at the close.
        """
        site = writer.states.tileCloseArriveSite
        if site is None:
            return False
        body, early, freeAtSite = site
        if early.items():
            return True
        items = body.items()
        at = next(i for i, item in enumerate(items) if item is early)
        insts = lambda part: [inst for item in part
                              for inst in (item.flatitems() if isinstance(item, Module) else [item])]
        after = insts(items[at + 1:])
        code = lambda inst: str(inst).split("//", 1)[0].strip()
        assert any(code(inst).startswith(("buffer_store", "global_store", "tensor_store")) for inst in after), \
            "earlyTileCloseArrive runs before the store is in the kernel body"
        if any(code(inst).startswith(("ds_", "tensor_")) for inst in after):
            return False
        # Every path into the close must pass here (StreamK cluster alpha-zero
        # non-owners branch to it from the tile start), and so must every path into
        # the code after the site.
        before = insts(items[:at])
        if any("PersistentLoopClose" in str(inst) for inst in before):
            return False
        labelsAfter = {inst.getLabelName() for inst in after if isinstance(inst, Label)}
        if labelsAfter:
            named = re.compile(r"\b(%s)\b" % "|".join(map(re.escape, sorted(labelsAfter))))
            if any(named.search(code(inst)) for inst in before if not isinstance(inst, Label)):
                return False
        pool = writer.sgprPool
        available = [(i, reg.tag) for i, reg in enumerate(pool.getPool())
                     if reg.status == RegisterPool.Status.Available]
        busyAtSite = [(i, tag) for i, tag in available if i not in freeAtSite]
        if len(busyAtSite) == len(available):
            return False
        partition = Component.TileProcessingStrategy.find(writer).staticPartition()
        skip = Label(writer.labels.getNameInc('PersistentMC_SkipEarlyTileArrive'), '')
        early.add(SWaitCnt(dscnt=0, comment="finish the tile's LDS reads"))
        early.add(SBarrier(comment="hand compute LDS back to persistent TDM prefetch"))
        early.add(SCmpGeU32(src0=sgpr(partition.cursor), src1=sgpr(partition.bound), comment='no next tile: nothing to arrive for'))
        early.add(SCBranchSCC1(labelName=skip.getLabelName()))
        # Hide the SGPRs busy at the site while the elect is checked out.
        for i, _ in busyAtSite:
            pool.remove(i, 1)
        try:
            self._clusterElectArriveSignal(writer, early, labelBase='PersistentMC_SkipTileSignal', electTag='PersistentMulticastTileElect')
        finally:
            for i, tag in busyAtSite:
                pool.add(i, 1, tag)
        early.add(skip)
        return True

    def persistentPrimedEntryClusterWait(self, writer, kernel):
        """Pair the tile-close arrive on a primed tile, whose first-load wait is skipped."""
        module = Module('Persistent primed entry cluster wait')
        if not (persistentSpatialCluster(kernel) and kernel.get("ClusterBarrier", True)):
            return module
        assert writer.states.asmCaps.get('HasClusterBarrier', False), 'cluster B-multicast requires the HasClusterBarrier asm capability'
        module.add(SBarrier(True, True, True, comment='cluster_barrier wait: peers finished the previous tile (pairs tile-close arrive)'))
        return module

    def persistentMulticastZeroIterClusterWait(self, writer, kernel):
        module = Module('Persistent multicast zero-iteration cluster wait')
        if not (persistentSpatialCluster(kernel) and kernel.get("ClusterBarrier", True)):
            return module
        assert writer.states.asmCaps.get('HasClusterBarrier', False), 'cluster B-multicast requires the HasClusterBarrier asm capability'
        module.addComment0('cluster B-multicast: zero-iteration skip path consumes the prologue cluster arrive (pairs prologue arrive)')
        skipWait = Label(label=writer.labels.getNameInc('PersistentMC_SkipZeroIterClusterWait'), comment='')
        module.add(SCBranchSCC0(labelName=skipWait.getLabelName(), comment='>=1 full iteration: the first-load cluster wait pairs the arrive'))
        module.add(SBarrier(True, True, True, comment='cluster_barrier wait'))
        module.add(skipWait)
        return module

    @abc.abstractmethod
    def __call__(self):
        raise NotImplementedError

    def registerRequirements(self, writer, kernel, unaligned, aligned):
        processing = Component.TileProcessingStrategy.find(writer)
        if kernel["WorkAssignment"] == "StaticGrid":
            partition = processing.staticPartition()
            if not writer.isPersistentConstantsToVgprEnabled(kernel) and partition.initial_rank != partition.cursor:
                unaligned.append(partition.initial_rank)
            unaligned.extend([partition.cursor, partition.bound])
            unaligned.extend(processing.persistentTileRegisters(kernel))
            if kernel["SpaceFillingAlgo"]:
                unaligned.append("PersistentTileID")
            if writer.isPrefetchAcrossPersistentEnabled(kernel):
                unaligned.append("PersistentPrefetchState")
                unaligned.extend(record for record, _ in writer.papRecordNames(kernel))
            from .WorkGroupMappingAlgos import persistentClusterAIDRemap
            if persistentClusterAIDRemap(kernel):
                unaligned.append("ClusterAIDStart")
            if kernel["ReuseAcrossPersistent"]:
                unaligned.append("RAPResidentBatch")
                unaligned.append(writer.rapResidentTileSgpr(kernel))
                unaligned.extend(["RAPPhasePlan", "RAPPhaseStart"])
        else:
            partition = processing.queuePartition()
            unaligned.append(partition.launch_rank)
            unaligned.extend(processing.persistentTileRegisters(kernel))
            hybrid = kernel["WorkAssignment"] == "Hybrid"
            if hybrid:
                unaligned.append("WorkAssignmentMode")
                if kernel["WorkQueueStealing"]:
                    unaligned.append(partition.sticky_empty)
                if kernel["SpaceFillingAlgo"]:
                    unaligned.append("PersistentTileID")
            if writer.isPrefetchAcrossPersistentEnabled(kernel):
                unaligned.extend(["PersistentPrefetchState", "NextWorkItem"])
                writer.states.numSgprPersistent += 2
            if not hybrid and kernel["WorkQueueStealing"]:
                unaligned.append(partition.sticky_empty)
        aligned.extend(processing.persistentWorkspaceRegisters(kernel))

    def gridRegister(self, writer, kernel):
        processing = Component.TileProcessingStrategy.find(writer)
        return processing.staticPartition().grid if kernel["WorkAssignment"] == "StaticGrid" else processing.queuePartition().grid

    def activateStaticRange(self, writer, kernel, processing, tPA, tPB):
        module = Module("StreamK TwoTileDPFirst graWorkGroup")

        # StreamK workgroup mapping. This is short-lived scratch, so grow the pool
        # rather than reject the solution when no 4-register hole is free: MX TDM
        # kernels can be left without one while still far below MaxSgpr. Growth only
        # happens where the pinned checkout would have failed, so kernels that fit a
        # hole keep the same register assignment, and checkResources still rejects
        # anything that ends up over MaxSgpr.
        sTmp = writer.sgprPool.checkOutAligned(4, 2, "SKMappingTemp", preventOverflow=False)

        # A primed tile takes its identity from the PAP record and rebuilds only
        # the tile bounds nextStaticCursor reads; finishStaticTile then skips its
        # coordinate decode on the same bit.
        module.add(processing.resetLocalReadOffsets(writer, kernel, tPA, tPB))
        module.add(writer.papPrimedOrDecode(kernel,
            processing.skTileIndex(writer, kernel, sTmp, tPA, tPB, skipLroReset=True),
            primedExtra=processing.primedTileBounds(writer, kernel, sTmp), tag="StreamKTile"))

        transition, sTmp = processing.nextStaticCursor(writer, kernel, sTmp)
        module.add(transition)
        module.add(SMovB32(dst=sgpr("PersistentIteration"), src=sgpr(sTmp+1), comment="Store current iteration"))

        module.add(processing.finishStaticTile(writer, kernel, tPA, tPB, sTmp))
        return module

    def activateHybridStaticRange(self, writer, kernel, processing, tPA, tPB):
        mod = Module("StreamK hybrid partition activation")

        sTmp = writer.sgprPool.checkOutAligned(4, 2, "SKMappingTemp")

        mod.add(processing.skTileIndex(writer, kernel, sTmp, tPA, tPB))

        transition, sTmp = processing.nextStaticCursor(writer, kernel, sTmp)
        mod.add(transition)
        mod.add(SMovB32(dst=sgpr("PersistentIteration"), src=sgpr(sTmp+1),
                           comment="Store current iteration"))

        mod.add(processing.finishStaticTile(writer, kernel, tPA, tPB, sTmp))
        return mod

    def fetchNextWorkItem(self, writer, kernel, sWorkItemIdx, sAddress) -> Module:
        """Atomic fetch-and-increment for the dynamic work-queue counter.

        Targets with scalar memory atomics use ``s_atomic_inc`` directly; targets
        without them (e.g. gfx12/gfx1250, where ``HasSAtomic`` is false) issue a
        returning vector atomic from lane 0 instead.
        """
        module = Module("fetchNextWorkItem")

        if writer.states.asmCaps["HasSAtomic"]:
            module.add(SAtomicInc(dst=sgpr(sWorkItemIdx), base=sgpr(sAddress, 2), soffset=0,
                                  smem=SMEMModifiers(glc=True), comment="Fetch next work item index"))
            module.add(SWaitCnt(kmcnt=0, comment="Wait for scalar memory op"))
            return module

        # No scalar memory atomic: issue the wrapping fetch-and-increment as a returning
        # vector atomic from lane 0 only. Use ``global_atomic_inc_u32`` in SADDR form
        # (scalar 64-bit base + per-lane 32-bit offset).
        vZeroOffset = writer.vgprPool.checkOut(1, "AtomicZeroOffset")
        vWrapValue  = writer.vgprPool.checkOut(1, "AtomicWrapValue")
        vFetchedIdx = writer.vgprPool.checkOut(1, "AtomicFetchedIdx")
        sSavedExec  = writer.sgprPool.checkOutAligned(writer.states.laneSGPRCount,
                                                      writer.states.laneSGPRCount,
                                                      "SavedExec")
        execMovInst = SMovB32 if kernel["WavefrontSize"] == 32 else SMovB64

        module.add(VMovB32(dst=vgpr(vZeroOffset), src=0,
                           comment="Zero per-lane offset; queue base stays in saddr"))
        module.add(self.preVolatileVmem(writer, comment="drain xnacks before dynamic queue atomic"))
        module.add(execMovInst(dst=sgpr(sSavedExec, writer.states.laneSGPRCount),
                               src=EXEC(), comment="save exec mask"))
        module.add(VCmpXEqU32(dst=EXEC(), src0=vgpr("Serial"), src1=0,
                              comment="lane 0 fetches next work item"))
        # Wrap VGPR is the atomic data operand; emit it immediately before
        # the increment so va_vdst covers VALU to atomic.
        module.add(VMovB32(dst=vgpr(vWrapValue), src=sgpr(sWorkItemIdx),
                           comment="Queue wrap threshold (atomic_inc src)"))
        module.add(GlobalAtomicIncU32Saddr(dst=vgpr(vFetchedIdx),
                                      vaddr=vgpr(vZeroOffset),
                                      data=vgpr(vWrapValue),
                                      saddr=sgpr(sAddress, 2),
                                      modifier=GLOBALModifiers(scope=CacheScope.SCOPE_DEV),
                                      comment="Fetch next work item index"))
        module.add(SWaitCnt(vlcnt=0, comment="Wait for VMEM atomic return (loadcnt; global needs no dscnt)"))
        module.add(VReadfirstlaneB32(dst=sgpr(sWorkItemIdx), src=vgpr(vFetchedIdx),
                                     comment="Read fetched work item index"))
        module.add(execMovInst(dst=EXEC(),
                               src=sgpr(sSavedExec, writer.states.laneSGPRCount),
                               comment="restore exec mask"))
        writer.sgprPool.checkIn(sSavedExec)
        writer.vgprPool.checkIn(vFetchedIdx)
        writer.vgprPool.checkIn(vWrapValue)
        writer.vgprPool.checkIn(vZeroOffset)
        return module


    def queueConstants(self, writer, kernel):
        """Return (numQueues, mask, log2Queues, cacheLineLog2) for this arch.

        ``numQueues`` = archCaps["NumXCD"] and the counter stride =
        archCaps["CacheLineBytes"]; both must be powers of two for the shift/AND
        queue masking and queue-address shift to be valid (asserted below).
        """
        numQueues = writer.states.archCaps["NumXCD"]
        assert numQueues > 0 and (numQueues & (numQueues - 1)) == 0, (
            "StreamK dynamic-queue fast masking requires a power-of-two queue count "
            "(got %d for ISA %s)" % (numQueues, tuple(kernel["ISA"][:2])))
        strideBytes = writer.states.archCaps["CacheLineBytes"]
        assert strideBytes > 0 and (strideBytes & (strideBytes - 1)) == 0, (
            "StreamK per-queue counter stride must be a power-of-two cache-line "
            "size (got %d for ISA %s)" % (strideBytes, tuple(kernel["ISA"][:2])))
        return numQueues, numQueues - 1, log2(numQueues), log2(strideBytes)


    def flagsBaseOffset(self, writer, kernel):
        """Byte offset where the partials/fixup ready flags begin.

        The flags region starts right after the per-queue counters, i.e. after
        ``numQueues * strideBytes`` bytes (8 * 128 = 1024 on gfx942/gfx950).
        """
        numQueues, _, _, cacheLineLog2 = self.queueConstants(writer, kernel)
        return numQueues << cacheLineLog2


    @staticmethod
    def usesRawQueueRank(writer, kernel):
        """True when the per-XCD queue index is taken from the raw pre-remap
        launch rank (see ``emitRawRankRestore``).

        The auto-reset wrap bound (tiles_q + W_q [+ W_p]) assumes each queue's
        home-workgroup count equals ``distribute(skGrid, q)`` -- i.e. that the
        set of workgroup ids mapped to queue q is ``{i in [0,skGrid) : i %%
        numQueues == q}``.  That holds only if the value feeding ``% numQueues``
        densely covers ``[0, skGrid)``.  ``PersistentWorkGroupIndex`` is the *remapped* id
        (wgmXCC CU-count remap and/or the PersistentXCCMapping chiplet remap), and
        neither remap is a ``% numQueues``-count-preserving permutation when the
        grid does not block evenly, so ``PersistentWorkGroupIndex %% numQueues`` skews the
        per-queue count away from W_q and the counter no longer wraps back to 0
        each launch.  Using the raw launch rank (a dense bijection onto
        ``[0, skGrid)`` == physical XCD rank) restores the invariant.

        Two disjoint remap regimes need the raw rank:
          * WorkGroupMappingXCC == -1 (dynamic auto-WGM) -- host picks
            WGMXCC = NUM_XCD > 1 and the wgmXCC remap skews the count.
          * PersistentXCCMapping != 0 with WorkGroupMappingXCC > 1 (SKXCC) -- the
            SKXCC chiplet remap (plus fixed WGMXCC > 1) skews the count.  SKXCC
            with WGMXCC == 1 is already count-preserving and stays on the cheap
            ``PersistentWorkGroupIndex %% numQueues`` else-branch; WGMXCC == -1 is mutually
            exclusive with SKXCC so the disjuncts never overlap.

        Fixed non-SKXCC WGMXCC == 1 needs no fix (PersistentWorkGroupIndex is already the raw
        rank). Single-queue arches (including current gfx12 targets) always
        select queue 0 regardless of rank. The writer prologue uses this same
        predicate."""
        return (hasDynamicPath(kernel)
                and writer.states.archCaps["NumXCD"] > 1
                and not writer.states.archCaps["WorkGroupIdFromTTM"]
                and (kernel["WorkGroupMappingXCC"] == -1
                     or (kernel["PersistentXCCMapping"] != 0
                         and kernel["WorkGroupMappingXCC"] > 1)))


    def emitQueueIndex(self, writer, kernel, sQueueIdx, wsLog2Queues) -> Module:
        """Compute the per-XCD work-queue index into ``sQueueIdx``.

        Zero-overhead accounting fix: the queue must come from the raw
        round-robin launch rank so its ``% numQueues`` count equals the
        ``distribute(skGrid, q)`` the auto-reset bound assumes (see
        ``usesRawQueueRank``).  On gfx9 that raw rank is snapshotted once, before
        wgmXCC / the SKXCC XCCMapping remap rewrites WorkGroup0, into the reused,
        in-window-dead persistent ``StreamKTileIdx`` carrier (KernelWriterAssembly
        prologue -- zero extra SGPR), then moved into ``PersistentWorkGroupIndex``
        by ``emitRawRankRestore``; here it is reduced ``% numQueues``.
        Otherwise, use ``PersistentWorkGroupIndex %% numQueues``; single-queue
        targets select queue 0 regardless of whether the rank was remapped.
        """
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        module = Module("StreamK queue index")
        if self.usesRawQueueRank(writer, kernel):
            # The queue index is the RAW pre-wgmXCC launch WG rank modulo
            # numQueues. This raw rank densely covers [0, skGrid), so the number
            # of home workgroups mapped to queue q equals distribute(skGrid, q) =
            # W_q -- exactly the count the auto-reset wrap bound (tiles_q + W_q)
            # assumes -- and the atomic counter self-resets to 0 every launch.
            # PersistentWorkGroupIndex holds that rank (emitRawRankRestore).
            _, numQueuesMask, _, _ = self.queueConstants(writer, kernel)
            module.add(SAndB32(dst=sgpr(sQueueIdx), src0=sgpr(partition.launch_rank), src1=hex(numQueuesMask),
                               comment="queue = rawWG %% numQueues (dense round-robin => home-WG count == distribute(skGrid,q))"))
        else:
            module.add(SLShiftRightB32(dst=sgpr(sQueueIdx), src=sgpr(partition.launch_rank), shiftHex=wsLog2Queues))
            module.add(SLShiftLeftB32(dst=sgpr(sQueueIdx), src=sgpr(sQueueIdx), shiftHex=wsLog2Queues))
            module.add(SSubU32(dst=sgpr(sQueueIdx), src0=sgpr(partition.launch_rank), src1=sgpr(sQueueIdx),
                               comment="Default queue index"))
        return module


    def emitRawRankRestore(self, writer, kernel, hybrid):
        """Move the raw launch rank into ``PersistentWorkGroupIndex``.

        The prologue snapshots the pre-remap WorkGroup0 into ``StreamKTileIdx``,
        which the first work item overwrites with its tile index. The queue
        index is read on every pop, so the rank moves, once per workgroup, to
        ``PersistentWorkGroupIndex``, which the dynamic path uses for nothing
        else. Hybrid selects on WorkAssignmentMode (so after extractMode): its
        static sub-mode keeps the remapped CTA index there. Emits nothing unless
        ``usesRawQueueRank``.
        """
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        module = Module("StreamK raw rank restore")
        if not self.usesRawQueueRank(writer, kernel):
            return module
        if hybrid:
            module.add(SCmpEQU32(src0=sgpr("WorkAssignmentMode"), src1=0,
                                 comment="Hybrid static sub-mode keeps the remapped CTA index"))
            module.add(SCSelectB32(dst=sgpr(partition.launch_rank), src0=sgpr(partition.launch_rank),
                                   src1=sgpr(partition.raw_rank),
                                   comment="Hybrid dynamic: launch rank = raw pre-remap WG id (queue selection)"))
        else:
            module.add(SMovB32(dst=sgpr(partition.launch_rank), src=sgpr(partition.raw_rank),
                               comment="launch rank = raw pre-remap WG id (queue selection)"))
        return module


    def emitStructuralCount(self, mod, mask, log2Queues, sDst, sTotal, sQueue, sTmp, comment):
        """Emit sDst = (sTotal >> log2Queues) + [sQueue < (sTotal & mask)].

        Reuses the shift/and(mask)/cmp/cselect idiom already used for
        tilesInQueue / workgroupsInQueue in graWorkGroup so the per-queue
        structural share (tiles or workgroups) can be recomputed for an
        arbitrary queue index. ``sTmp`` is a caller-owned scratch SGPR.
        """
        mod.add(SLShiftRightB32(dst=sgpr(sDst), src=sgpr(sTotal), shiftHex=log2Queues, comment=comment))
        mod.add(SAndB32(dst=sgpr(sTmp), src0=sgpr(sTotal), src1=mask, comment="Remainder"))
        mod.add(SCmpLtU32(src0=sgpr(sQueue), src1=sgpr(sTmp), comment="Queue gets a structural extra?"))
        mod.add(SCSelectB32(dst=sgpr(sTmp), src0=1, src1=0))
        mod.add(SAddU32(dst=sgpr(sDst), src0=sgpr(sDst), src1=sgpr(sTmp)))


    def foldHomeBound(self, writer, mod, kernel, sBound, sQueueIdx, sGrid):
        """Fold the predecessor's workgroup count into the home auto-reset bound.

        Adds the predecessor term W_p to the ``tiles_q + W_q - 1`` already in
        ``sBound``, giving the stealing bound ``tiles_q + W_q + W_p - 1`` (queue q
        also absorbs W_p increments from its one predecessor p = (q-1) & mask).
        Caller gates on kernel["WorkQueueStealing"] and passes the grid SGPR
        name ("skGrid" for SK4, "SKGrid" for SK5-dynamic); ``sQueueIdx`` is
        preserved. Exact only when W_q >= 1 whenever tiles_q >= 1 (skGrid >=
        numQueues); the Solution layer rejects debug overrides that break this.
        """
        _, mask, log2Queues, _ = self.queueConstants(writer, kernel)
        sPred = writer.sgprPool.checkOut(1, "wsPredQueue")
        sWp = writer.sgprPool.checkOut(1, "wsPredWorkgroups")
        sTmp = writer.sgprPool.checkOut(1, "wsPredTmp")
        # p = (q - 1) & mask  (wraps 0 -> numQueues-1 for unsigned subtract)
        mod.add(SSubU32(dst=sgpr(sPred), src0=sgpr(sQueueIdx), src1=1, comment="Predecessor queue (q-1)"))
        mod.add(SAndB32(dst=sgpr(sPred), src0=sgpr(sPred), src1=mask, comment="Wrap predecessor index"))
        # W_p = (skGrid >> log2) + [p < (skGrid & mask)]
        self.emitStructuralCount(mod, mask, log2Queues, sWp, sGrid, sPred, sTmp,
                                comment="Predecessor workgroups W_(q-1)")
        mod.add(SAddU32(dst=sgpr(sBound), src0=sgpr(sBound), src1=sgpr(sWp),
                        comment="Home auto-reset bound += predecessor workgroups (next-neighbor steal)"))
        writer.sgprPool.checkIn(sTmp)
        writer.sgprPool.checkIn(sWp)
        writer.sgprPool.checkIn(sPred)


    def stealFromNeighbor(self, writer, mod, kernel, sQueueIdx, sWorkItemIdx, sGrid, mkLabel):
        """Single-hop next-neighbor steal on the per-XCD queue topology.

        On entry sQueueIdx holds home queue q and sWorkItemIdx holds the home
        fetch result (both live). If the home fetch was valid (index <
        TotalItems) this is a no-op; otherwise one s_atomic_inc steals from the
        next neighbor s = (q+1) & mask and the global tile index is recomputed
        from s. A lost race leaves sWorkItemIdx >= TotalItems, so the downstream
        valid-index check turns this WG into a no-op. sQueueIdx is clobbered
        (advanced to s). Caller gates on kernel["WorkQueueStealing"] and passes
        the grid SGPR name ("skGrid" for SK4, "SKGrid" for SK5-dynamic). The
        steal atomic uses the stolen queue's bound ``tiles_s + W_s + W_q - 1``.
        """
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        _, mask, log2Queues, cacheLineLog2 = self.queueConstants(writer, kernel)
        skFetchDone = mkLabel("SK_FetchDone")
        mod.add(SCmpLtU32(src0=sgpr(sWorkItemIdx), src1=sgpr(partition.total_items), comment="Home fetch valid?"))
        mod.add(SCBranchSCC1(labelName=skFetchDone.getLabelName(), comment="Valid work fetched; no steal"))

        # Build the steal auto-reset bound tiles_s + W_s + W_q - 1 into
        # sWorkItemIdx (dead here). W_q is the stealer's own workgroup count and
        # must be computed while sQueueIdx still holds q, before advancing to s.
        sTmp = writer.sgprPool.checkOut(1, "wsStealTmp")
        sWq = writer.sgprPool.checkOut(1, "wsStealerWorkgroups")
        self.emitStructuralCount(mod, mask, log2Queues, sWq, sGrid, sQueueIdx, sTmp,
                                comment="Stealer workgroups W_q")

        # Walk to the immediate next queue (wrap within the per-XCD queues, single-hop next-neighbor).
        mod.add(SAddU32(dst=sgpr(sQueueIdx), src0=sgpr(sQueueIdx), src1=1, comment="Next queue"))
        mod.add(SAndB32(dst=sgpr(sQueueIdx), src0=sgpr(sQueueIdx), src1=mask, comment="Wrap queue index"))

        # tiles_s into sWorkItemIdx, then += W_s and += W_q, then -1.
        self.emitStructuralCount(mod, mask, log2Queues, sWorkItemIdx, partition.total_items, sQueueIdx, sTmp,
                                comment="Stolen-queue tiles tiles_s")
        sWs = writer.sgprPool.checkOut(1, "wsStolenWorkgroups")
        self.emitStructuralCount(mod, mask, log2Queues, sWs, sGrid, sQueueIdx, sTmp,
                                comment="Stolen-queue workgroups W_s")
        mod.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sWs), comment="tiles_s + W_s"))
        writer.sgprPool.checkIn(sWs)
        mod.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sWq), comment="+ W_q (stealer)"))
        mod.add(SSubU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=1, comment="Steal auto-reset bound"))
        writer.sgprPool.checkIn(sWq)
        writer.sgprPool.checkIn(sTmp)

        # One atomic on the neighbor's counter with the static self-reset bound.
        sAddress = writer.sgprPool.checkOutAligned(2, 2, "wsStealAddress")
        mod.add(SLShiftLeftB32(dst=sgpr(sAddress), src=sgpr(sQueueIdx), shiftHex=cacheLineLog2, comment="Stride queues to cache lines (stolen queue)"))
        mod.add(SAddU32(dst=sgpr(sAddress+0), src0=sgpr(sAddress+0), src1=sgpr(partition.address + "+0")))
        mod.add(SAddCU32(dst=sgpr(sAddress+1), src0=0, src1=sgpr(partition.address + "+1")))
        mod.add(SAtomicInc(dst=sgpr(sWorkItemIdx), base=sgpr(sAddress, 2), soffset=0, smem=SMEMModifiers(glc=True), comment="Fetch stolen work item index"))
        mod.add(SWaitCnt(kmcnt=0, comment="Wait for scalar memory op"))
        writer.sgprPool.checkIn(sAddress)
        # Recompute global tile index from the neighbor's queue.
        mod.add(SLShiftLeftB32(dst=sgpr(sWorkItemIdx), src=sgpr(sWorkItemIdx), shiftHex=log2Queues))
        mod.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sQueueIdx)))
        mod.add(skFetchDone)


    def preVolatileVmem(self, writer, comment="") -> Module:
        """Drain in-flight VMEM (XNACK-replay) before a volatile/atomic VMEM op.

        Required on arches with `RequiresXCntForVolatileVMEM` or
        `EnableXnackReplay`. No-op elsewhere.
        """
        module = Module("Work queue pre-volatile VMEM drain")
        if writer.states.archCaps["RequiresXCntForVolatileVMEM"] or \
                writer.states.archCaps["EnableXnackReplay"]:
            module.add(SWaitXCnt(xcnt=0, comment=comment))
        return module


    def fetchAndBroadcast(self, writer, kernel, preventOverflow=True, uniqueLabels=False):
        """Pop the next work item from this WG's per-XCD queue and broadcast it.

        Wave 0 performs the stateful atomic-increment pop from the dynamic
        work-queue and shares the resulting *global* work-item index with all
        waves via LDS. Returns ``(module, sWorkItemIdx)``; the caller owns
        ``sWorkItemIdx`` and must check it back in.

        This is the exact fetch sequence that used to live inline at the top of
        ``graWorkGroup``; it is factored out unchanged so PAP can reuse it (pop
        once per tile) while keeping non-PAP SK4 codegen byte-identical.

        ``preventOverflow`` is forwarded to the scratch SGPR check-outs. The
        default (True) matches the historical graWorkGroup behavior, where the
        pool has free headroom so allocation never overflows (byte-identical).
        When PAP calls this inside the OptNLL window the pool is near its
        high-water mark, so callers pass preventOverflow=False to let the pool
        grow gracefully (and signal occupancy pressure) instead of hitting the
        preventOverflow guard. The flag does not change the register indices of
        allocations that already fit, so non-PAP output is unaffected.
        """
        module = Module("DynamicWorkQueue fetchAndBroadcast")
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()

        # Local address for sharing work id
        vLocalAddress = writer.vgprPool.checkOut(1, "LocalAddress")
        # Only first wave reads next work item index. When PAP hoists this pop
        # into the NLL window the same helper is also emitted in graWorkGroup, so
        # PAP callers request a unique label to avoid a duplicate-symbol clash;
        # the graWorkGroup (non-PAP) path keeps the historical name.
        skSkipWorkItem = Label(writer.labels.getNameInc("SK_SkipWorkItem") if partition.unique_labels else writer.labels.getNameInc("SK_PAP_SkipWorkItem") if uniqueLabels else "SK_SkipWorkItem", "")
        _emitMailboxAddressAndWave0Skip(writer, module, vLocalAddress, skSkipWorkItem,
                                        preventOverflow=preventOverflow)

        # Per-arch dynamic-queue fast-mask constants: log2(numQueues) for the
        # PersistentWorkGroupIndex/queue divisions, log2(cache-line size) for the counter stride.
        _, _, wsLog2Queues, wsCacheLineLog2 = self.queueConstants(writer, kernel)

        # Default queue index
        sQueueIdx = writer.sgprPool.checkOut(1, "QueueIdx", preventOverflow=preventOverflow)
        module.add(self.emitQueueIndex(writer, kernel, sQueueIdx, wsLog2Queues))

        # Queue address
        sAddress = writer.sgprPool.checkOutAligned(2, 2, "Address", preventOverflow=preventOverflow)
        module.add(SLShiftLeftB32(dst=sgpr(sAddress), src=sgpr(sQueueIdx), shiftHex=wsCacheLineLog2, comment="Stride queues to different cache lines"))
        module.add(SAddU32(dst=sgpr(sAddress+0), src0=sgpr(sAddress+0), src1=sgpr(partition.address + "+0")))
        module.add(SAddCU32(dst=sgpr(sAddress+1), src0=0, src1=sgpr(partition.address + "+1")))

        # Tiles in queue
        sTilesInQueue = writer.sgprPool.checkOut(1, "tilesInQueue", preventOverflow=preventOverflow)
        module.add(SLShiftRightB32(dst=sgpr(sTilesInQueue), src=sgpr(partition.total_items), shiftHex=wsLog2Queues))
        sRemainder = writer.sgprPool.checkOut(1, "remainder tiles", preventOverflow=preventOverflow)
        module.add(SLShiftLeftB32(dst=sgpr(sRemainder), src=sgpr(sTilesInQueue), shiftHex=wsLog2Queues))
        module.add(SSubU32(dst=sgpr(sRemainder), src0=sgpr(partition.total_items), src1=sgpr(sRemainder), comment="Remainder tiles"))
        module.add(SCmpLtU32(src0=sgpr(sQueueIdx), src1=sgpr(sRemainder), comment="Check if queue gets an extra tile"))
        module.add(SCSelectB32(dst=sgpr(sRemainder), src0=1, src1=0))
        module.add(SAddU32(dst=sgpr(sTilesInQueue), src0=sgpr(sTilesInQueue), src1=sgpr(sRemainder)))
        writer.sgprPool.checkIn(sRemainder)

        # Workgroups in queue
        sWorkgroupsInQueue = writer.sgprPool.checkOut(1, "workgroupsInQueue", preventOverflow=preventOverflow)
        module.add(SLShiftRightB32(dst=sgpr(sWorkgroupsInQueue), src=sgpr(partition.grid), shiftHex=wsLog2Queues))
        sRemainder = writer.sgprPool.checkOut(1, "remainder workgroups", preventOverflow=preventOverflow)
        module.add(SLShiftLeftB32(dst=sgpr(sRemainder), src=sgpr(sWorkgroupsInQueue), shiftHex=wsLog2Queues))
        module.add(SSubU32(dst=sgpr(sRemainder), src0=sgpr(partition.grid), src1=sgpr(sRemainder), comment="Remainder workgroups"))
        module.add(SCmpLtU32(src0=sgpr(sQueueIdx), src1=sgpr(sRemainder), comment="Check if queue gets an extra tile"))
        module.add(SCSelectB32(dst=sgpr(sRemainder), src0=1, src1=0))
        module.add(SAddU32(dst=sgpr(sWorkgroupsInQueue), src0=sgpr(sWorkgroupsInQueue), src1=sgpr(sRemainder)))
        writer.sgprPool.checkIn(sRemainder)

        # Fetch next work item index
        sWorkItemIdx = writer.sgprPool.checkOut(1, "nextWorkItemIdx", preventOverflow=preventOverflow)
        module.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sTilesInQueue), src1=sgpr(sWorkgroupsInQueue), comment="Queue reset"))
        module.add(SSubU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=1))
        writer.sgprPool.checkIn(sTilesInQueue)
        writer.sgprPool.checkIn(sWorkgroupsInQueue)

        # Work stealing: fold the predecessor's workgroup count into the home
        # auto-reset bound so the counter still self-resets under next-neighbor stealing.
        if kernel["WorkQueueStealing"]:
            self.foldHomeBound(writer, module, kernel, sWorkItemIdx, sQueueIdx, partition.grid)

        # Work stealing: once this WG has seen its home queue empty (sticky), it
        # never touches the home counter again -- skip the home fetch and force
        # the steal path with an invalid sentinel index (>= TotalItems).
        if kernel["WorkQueueStealing"]:
            skStealOnly = Label(writer.labels.getNameInc("SK_StealOnly"), "")
            skHomeFetched = Label(writer.labels.getNameInc("SK_HomeFetched"), "")
            module.add(SCmpEQU32(src0=sgpr(partition.sticky_empty), src1=0, comment="Home not yet empty?"))
            module.add(SCBranchSCC0(labelName=skStealOnly.getLabelName(), comment="Sticky: skip home fetch, steal only"))

        # Fetch next work item
        module.add(self.fetchNextWorkItem(writer, kernel, sWorkItemIdx, sAddress))
        writer.sgprPool.checkIn(sAddress)

        # Convert to global work item index
        module.add(SLShiftLeftB32(dst=sgpr(sWorkItemIdx), src=sgpr(sWorkItemIdx), shiftHex=wsLog2Queues))
        module.add(SAddU32(dst=sgpr(sWorkItemIdx), src0=sgpr(sWorkItemIdx), src1=sgpr(sQueueIdx)))

        # Work stealing: latch the sticky-empty flag on the first empty home
        # fetch, then fall through to the steal (or, when already sticky, jump
        # straight to the steal with the sentinel index).
        if kernel["WorkQueueStealing"]:
            module.add(SCmpGeU32(src0=sgpr(sWorkItemIdx), src1=sgpr(partition.total_items), comment="Home fetch empty?"))
            module.add(SCSelectB32(dst=sgpr(partition.sticky_empty), src0=1, src1=0, comment="Latch sticky-empty on empty home"))
            module.add(SBranch(labelName=skHomeFetched.getLabelName(), comment="Home fetched; try one steal"))
            module.add(skStealOnly)
            module.add(SMovB32(dst=sgpr(sWorkItemIdx), src=sgpr(partition.total_items), comment="Sentinel index (>= TotalItems) forces steal"))
            module.add(skHomeFetched)
            self.stealFromNeighbor(writer, module, kernel, sQueueIdx, sWorkItemIdx, partition.grid, lambda base: Label(writer.labels.getNameInc(base), ""))
        writer.sgprPool.checkIn(sQueueIdx)

        # Share work item index with all waves
        vWaveWorkItemIdx = writer.vgprPool.checkOut(1, "WaveWorkItemIdx")
        module.add(VMovB32(dst=vgpr(vWaveWorkItemIdx), src=sgpr(sWorkItemIdx), comment="Move work item index to vgpr"))
        _emitWorkItemMailbox(writer, module, vLocalAddress, vWaveWorkItemIdx, skSkipWorkItem,
                             sWorkItemIdx=sWorkItemIdx,
                             noopAtomicKernel=kernel if _mailboxNoopAtomicOn(kernel) else None)

        writer.vgprPool.checkIn(vLocalAddress)
        writer.vgprPool.checkIn(vWaveWorkItemIdx)

        return module, sWorkItemIdx


    def acquireQueueItem(self, writer, kernel):
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        module = Module("DynamicWorkQueue activateReservedOrAcquire")
        # PrefetchAcrossPersistent (PAP): the dynamic work-queue pop is stateful
        # (an atomic increment that consumes a queue slot / termination token),
        # so it must happen exactly once per tile. When PAP is enabled, the
        # prior persistent iteration's NLL already popped this iteration's work
        # item (PersistentPrefetchState != 0) and stashed it in NextWorkItem; reuse
        # it here instead of popping again (which would double-consume). On the
        # first iteration (and whenever not primed) we pop normally.
        papEnabled = writer.isPrefetchAcrossPersistentEnabled(kernel)
        if papEnabled:
            skPapFetchDone = Label(writer.labels.getNameInc("SK_PAP_FetchDone"), "")
            skPapUsePrimed = Label(writer.labels.getNameInc("SK_PAP_UsePrimedWorkItem"), "")
            module.add(SCmpEQU32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="PAP: was next work item already popped?"))
            module.add(SCBranchSCC0(labelName=skPapUsePrimed.getLabelName(), comment="primed: reuse stashed work item"))
            moduleFetch, sWorkItemIdx = self.fetchAndBroadcast(writer, kernel)
            module.add(moduleFetch)
            module.add(SBranch(labelName=skPapFetchDone.getLabelName(), comment="popped this iteration's work item"))
            module.add(skPapUsePrimed)
            module.add(SMovB32(dst=sgpr(sWorkItemIdx), src=sgpr("NextWorkItem"), comment="PAP: reuse work item popped by prior NLL"))
            module.add(skPapFetchDone)
        else:
            moduleFetch, sWorkItemIdx = self.fetchAndBroadcast(writer, kernel)
            module.add(moduleFetch)

        # Check if work item index is valid
        module.add(SCmpLtU32(src0=sgpr(sWorkItemIdx), src1=sgpr(partition.total_items), comment="Check if work item index is valid"))
        # If work item index is not valid, skip to end of kernel
        module.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))

        return module, sWorkItemIdx


class StaticGrid(WorkAssignment):
    kernel = {"WorkAssignment": "StaticGrid"}
    def initialize(self, writer, kernel, processing):
        module = Module("StaticGrid initialize")
        skConstsInVgprs = writer.isPersistentConstantsToVgprEnabled(kernel)
        partition = processing.staticPartition()

        xccMapping = Component.XCCMapping.find(writer)
        module.add(xccMapping(writer, kernel))

        # No USO prologue: bit 29 is tested in place at each divergence site.

        # Cluster multicast: the host launches (Cs * clusters, Ck, 1), so after the
        # cluster remap WorkGroup0 = cluster*Cs + peerX and WorkGroup1 = peerY. Fold
        # them into the cluster-block rank the DataParallel decode expects:
        #   rank = cluster*(Cs*Ck) + peerY*Cs + peerX
        if isStreamKSpatialCluster(kernel):
            cs = kernel["ClusterDim"][0]
            with writer.allocTmpSgpr(1, tag="ClusterPeer") as tmp:
                module.add(SAndB32(dst=sgpr("StreamKClusterPeer"), src0=sgpr("WorkGroup0"), src1=cs - 1,
                                   comment="cluster peerX"))
                module.add(SLShiftLeftB32(dst=sgpr(tmp.idx), src=sgpr("WorkGroup1"), shiftHex=log2(cs),
                                          comment="cluster peerY * Cs"))
                module.add(SAddU32(dst=sgpr("StreamKClusterPeer"), src0=sgpr("StreamKClusterPeer"), src1=sgpr(tmp.idx),
                                   comment="physical peer = peerY * Cs + peerX"))
                module.add(SLShiftRightB32(dst=sgpr("WorkGroup0"), src=sgpr("WorkGroup0"), shiftHex=log2(cs),
                                           comment="logical StreamK worker = hardware cluster"))
        elif persistentSpatialCluster(kernel):
            cs, ck = kernel["ClusterDim"]
            with writer.allocTmpSgpr(1, tag="ClusterDPFold") as tRes:
                t0 = tRes.idx
                module.add(SAndB32(dst=sgpr(t0), src0=sgpr("WorkGroup0"), src1=hex(cs - 1),
                                   comment="DP fold: peerX"))
                module.add(SLShiftRightB32(dst=sgpr("WorkGroup0"), shiftHex=hex(log2(cs)), src=sgpr("WorkGroup0"),
                                           comment="DP fold: cluster"))
                from .WorkGroupMappingAlgos import loadClusterAIDStart
                module.add(loadClusterAIDStart(writer, kernel, "WorkGroup0"))
                module.add(SLShiftLeftB32(dst=sgpr("WorkGroup0"), shiftHex=hex(log2(cs * ck)), src=sgpr("WorkGroup0"),
                                          comment="DP fold: cluster * Cs*Ck"))
                module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(t0),
                                   comment="DP fold: + peerX"))
                module.add(SLShiftLeftB32(dst=sgpr(t0), shiftHex=hex(log2(cs)), src=sgpr("WorkGroup1"),
                                          comment="DP fold: peerY * Cs"))
                module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(t0),
                                   comment="DP fold: rank = cluster*Cs*Ck + peerY*Cs + peerX"))

        if skConstsInVgprs:
            module.add(VMovB32(dst=vgpr(writer.states.persistentConstVgprs["PersistentWorkGroupIndex"]), src=sgpr("WorkGroup0"),
                               comment="Save mapped persistent rank to VGPR"))
        else:
            module.add(SMovB32(dst=sgpr(partition.initial_rank), src=sgpr("WorkGroup0"),
                               comment="Save mapped persistent rank"))

        # Cluster multicast: arrive once per workgroup at the cluster split barrier
        # here in the prologue, before the first tensor_load_to_lds, so it pairs
        # the cluster-barrier pass's first-load wait. Every later tile's wait pairs
        # the arrive at the persistent loop close. ABI2 validates the logical
        # worker's range first, so an idle cluster never signals a barrier.
        if persistentSpatialCluster(kernel) and not isStreamKSpatialCluster(kernel):
            module.add(self.persistentMulticastPrologueSignal(writer, kernel))

        if partition.tile_units:
            module.add(processing.computeTotalTiles(writer, kernel, partition.bound))
            module.add(SCmpLtU32(src0=sgpr(partition.cursor), src1=sgpr(partition.bound), comment="Initial tile is in range"))
            module.add(writer.longBranchScc0(Label("KernelEnd", ""), posNeg=1))
            if kernel["ReuseAcrossPersistent"]:
                module.add(self.rapPhaseWalkInit(writer, kernel, partition))
        else:
            module.add(processing.initializePartition(writer, kernel))
        if isStreamKSpatialCluster(kernel):
            module.add(self.persistentMulticastPrologueSignal(writer, kernel))
        return module

    def rapPhaseWalkInit(self, writer, kernel, partition):
        """Order each workgroup's tiles so that its resident A turns over rarely.

        A workgroup owns tiles rank + k*grid. The M-tile a tile reads -- after
        DefaultWGM -- repeats along the cursor with period P: NumWorkGroups0, or
        WGM*NumWorkGroups0 with the remap blocking N-tiles, or NumWorkGroups0
        times the block height with it blocking M-tiles. Stepping by grid moves
        through that period, so the M-tile changes at almost every tile once grid
        is not a multiple of P. Stepping by stride = L*grid, L = P / gcd(grid, P),
        keeps the position in the period, so the workgroup splits its tiles into L
        phases -- one per starting tile rank + c*grid -- that each read one M-tile,
        and visits the phases in order of that position, which for WGM > 1 is the
        order of the M-tile: step = c'*grid takes the next phase, c' the inverse of
        grid/gcd modulo L.

        Each workgroup keeps the same tiles and the same count, and at every step
        the workgroups still process grid consecutive tiles, so occupancy and what
        WGM does for L2 are unchanged. The plain stride (L = 1) is kept where no
        such period is derived (one M-tile, a negative WGM whose blocks do not
        divide NumWorkGroups0, a period past 2^24, L past 2^16) and where phases
        would be too sparse to pay: L past twice the tiles per workgroup; with a
        negative WGM, whose phases are not in M-tile order, fewer than two tiles
        per phase; and with batches, fewer than two tiles per phase in each batch,
        since every phase walks every batch and pays a refill in each.

        A resident B uses the same walk with the N-tile's period. Inside each block
        a WGM > 1 remap makes, the N-tile is the tile index mod the block width
        W = min(WGM, NumWorkGroups1), so the period is W and every phase keeps one
        N-tile per block, visiting blocks in order. Without the remap the N-tile
        is constant over runs of NumWorkGroups0 tiles, which the plain stride
        already walks in order, and a negative WGM or a short last block gives no
        period, so those keep the plain stride. B needs no sparse rule: the plain
        stride changes its N-tile at every tile once grid is not a multiple of W.

        The walk holds two sgprs for the whole kernel: RAPPhasePlan, L above c' in
        16 bits each, and RAPPhaseStart, the first tile of the current phase. This
        plan is derived at kernel start, with every persistent register and the
        kernel arguments live, so beyond four temporaries it works in registers
        that hold nothing yet: its own two, and the resident A identity, which the
        loop head writes before anything reads it.
        """
        from .WorkGroupMappingAlgos import decodeWGM
        module = Module("StaticGrid RAP phase walk")
        holdsA = "A" in writer.rapResidentTcs(kernel)
        grid, bound = partition.grid, partition.bound
        nwg0, nwg1 = "NumWorkGroups0", "NumWorkGroups1"
        plain = Label(writer.labels.getNameInc("RAPPhasePlain"), "")
        ready = Label(writer.labels.getNameInc("RAPPhaseReady"), "")
        periodKnown = Label(writer.labels.getNameInc("RAPPhasePeriod"), "")
        gcdLoop = Label(writer.labels.getNameInc("RAPPhaseGcd"), "")
        gcdDone = Label(writer.labels.getNameInc("RAPPhaseGcdDone"), "")
        with writer.allocTmpSgpr(4, tag="RAPPhaseWalk") as tmp:
            wgm, gcd, q, rem = tmp.idx, tmp.idx + 1, tmp.idx + 2, tmp.idx + 3
            negative = wgm
            period, coeff = "RAPPhaseStart", "RAPPhasePlan"
            r, s = writer.rapResidentTileSgpr(kernel), "RAPResidentBatch"
            vtmp = writer.vgprPool.checkOut(2, "RAPPhaseDivide")
            tmpVgprRes = ContinuousRegister(idx=vtmp, size=2)

            def divide(qReg, dReg, divReg, rReg, doRemainder, comment):
                module.add(scalarUInt32DivideAndRemainder(qReg=qReg, dReg=dReg, divReg=divReg, rReg=rReg,
                    tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=doRemainder, comment=comment))

            if not holdsA:
                # B's N-tile only repeats inside the blocks a WGM > 1 remap makes:
                # there it is the tile index mod the block width W, in N-tile
                # order, so the period is W and a phase keeps one N-tile per
                # block. Without the remap the N-tile is constant over runs of
                # NumWorkGroups0 tiles, which the plain stride already walks in
                # order; a negative WGM has no such period. A short last block
                # repeats with a different period, so it keeps the plain stride.
                module.add(decodeWGM(kernel, wgm, "WGM"))
                module.add(SCmpGtI32(src0=sgpr(wgm), src1=1, comment="WGM > 1: blocks of N-tiles"))
                module.add(SCBranchSCC0(labelName=plain.getLabelName(), comment="no N-tile period without them"))
                module.add(SMinU32(dst=sgpr(wgm), src0=sgpr(wgm), src1=sgpr(nwg1), comment="a block wider than N is one block of N"))
                divide(q, nwg1, wgm, rem, True, "NumWorkGroups1 % block width")
                module.add(SCmpEQU32(src0=sgpr(rem), src1=0, comment="a short last block of N-tiles: no period derived"))
                module.add(SCBranchSCC0(labelName=plain.getLabelName()))
                module.add(SMovB32(dst=sgpr(period), src=sgpr(wgm), comment="RAP: N-tile period = block width"))
            else:
                module.add(SCmpEQU32(src0=sgpr(nwg0), src1=1, comment="one M-tile: every tile reads the same A"))
                module.add(SCBranchSCC1(labelName=plain.getLabelName()))
                module.add(SMovB32(dst=sgpr(period), src=sgpr(nwg0), comment="RAP: M-tile period without a remap"))
                positive = Label(writer.labels.getNameInc("RAPPhaseWGMPositive"), "")
                noRemap = Label(writer.labels.getNameInc("RAPPhaseNoRemap"), "")
                module.add(decodeWGM(kernel, wgm, "WGM"))
                module.add(SCmpGtI32(src0=sgpr(wgm), src1=1, comment="WGM > 1: blocks of N-tiles"))
                module.add(SCBranchSCC1(labelName=positive.getLabelName()))
                module.add(SCmpGeI32(src0=sgpr(wgm), src1=-1, comment="WGM in [-1, 1]: no remap"))
                module.add(SCBranchSCC1(labelName=noRemap.getLabelName()))
                module.add(SAbsI32(dst=sgpr(wgm), src=sgpr(wgm), comment="WGM < -1: blocks of |WGM| M-tiles"))
                module.add(SMinU32(dst=sgpr(wgm), src0=sgpr(wgm), src1=sgpr(nwg0), comment="a block taller than M is one block of M"))
                divide(q, nwg0, wgm, rem, True, "NumWorkGroups0 % block height")
                module.add(SCmpEQU32(src0=sgpr(rem), src1=0, comment="a short last block of M-tiles: no period derived"))
                module.add(SCBranchSCC0(labelName=plain.getLabelName()))
                module.add(SMulI32(dst=sgpr(period), src0=sgpr(period), src1=sgpr(wgm), comment="period = NumWorkGroups0 * block height"))
                module.add(SMovB32(dst=sgpr(negative), src=1, comment="phases not in M-tile order"))
                module.add(SBranch(labelName=periodKnown.getLabelName()))
                module.add(positive)
                module.add(SMinU32(dst=sgpr(wgm), src0=sgpr(wgm), src1=sgpr(nwg1), comment="a block wider than N is one block of N"))
                module.add(SMulI32(dst=sgpr(period), src0=sgpr(period), src1=sgpr(wgm), comment="period = NumWorkGroups0 * block width"))
                module.add(noRemap)
                module.add(SMovB32(dst=sgpr(negative), src=0))
                module.add(periodKnown)
                module.add(SCmpGtU32(src0=sgpr(period), src1=hex(0xFFFFFF), comment="past the 24-bit divides"))
                module.add(SCBranchSCC1(labelName=plain.getLabelName()))

            # Extended Euclid on (grid, period): gcd, and coeff with coeff*grid == gcd (mod period).
            module.add(SMovB32(dst=sgpr(gcd), src=sgpr(grid)))
            module.add(SMovB32(dst=sgpr(r), src=sgpr(period)))
            module.add(SMovB32(dst=sgpr(coeff), src=1))
            module.add(SMovB32(dst=sgpr(s), src=0))
            module.add(gcdLoop)
            module.add(SCmpEQU32(src0=sgpr(r), src1=0))
            module.add(SCBranchSCC1(labelName=gcdDone.getLabelName()))
            divide(q, gcd, r, rem, True, "gcd step")
            module.add(SMovB32(dst=sgpr(gcd), src=sgpr(r)))
            module.add(SMovB32(dst=sgpr(r), src=sgpr(rem)))
            module.add(SMulI32(dst=sgpr(q), src0=sgpr(q), src1=sgpr(s)))
            module.add(SSubU32(dst=sgpr(q), src0=sgpr(coeff), src1=sgpr(q), comment="the next s"))
            module.add(SMovB32(dst=sgpr(coeff), src=sgpr(s)))
            module.add(SMovB32(dst=sgpr(s), src=sgpr(q)))
            module.add(SBranch(labelName=gcdLoop.getLabelName()))
            module.add(gcdDone)
            module.add(SCmpEQU32(src0=sgpr(gcd), src1=sgpr(period), comment="grid a multiple of the period: the plain stride keeps the %s-tile" % ("M" if holdsA else "N")))
            module.add(SCBranchSCC1(labelName=plain.getLabelName()))

            phases = r
            divide(phases, period, gcd, rem, False, "phases = period / gcd")
            module.add(SCmpGtU32(src0=sgpr(phases), src1=hex(0xFFFF), comment="the plan keeps phases in 16 bits"))
            module.add(SCBranchSCC1(labelName=plain.getLabelName()))
            # B needs no sparse rule: with the plain stride its N-tile changes at
            # every tile once grid is not a multiple of W, and a scan of
            # NumWorkGroups0/1, batches, grids and WGMs found the phased walk
            # never refilling more often.
            if holdsA:
                # Sparse phases: with batches, count tiles per workgroup in one batch.
                module.add(SMulI32(dst=sgpr(s), src0=sgpr(nwg0), src1=sgpr(nwg1), comment="tiles per batch"))
                module.add(SCmpGtU32(src0=sgpr(bound), src1=sgpr(s), comment="more than one batch?"))
                module.add(SCSelectB32(dst=sgpr(negative), src0=1, src1=sgpr(negative), comment="batches or a negative WGM: two tiles per phase"))
                module.add(SCSelectB32(dst=sgpr(gcd), src0=sgpr(s), src1=sgpr(bound)))
                module.add(SAddU32(dst=sgpr(gcd), src0=sgpr(gcd), src1=sgpr(grid)))
                module.add(SSubU32(dst=sgpr(gcd), src0=sgpr(gcd), src1=1))
                divide(q, gcd, grid, rem, False, "tiles per workgroup, rounded up")
                module.add(SAddU32(dst=sgpr(s), src0=sgpr(phases), src1=sgpr(phases)))
                module.add(SAddU32(dst=sgpr(gcd), src0=sgpr(q), src1=sgpr(q)))
                module.add(SCmpEQU32(src0=sgpr(negative), src1=0))
                module.add(SCSelectB32(dst=sgpr(s), src0=sgpr(phases), src1=sgpr(s)))
                module.add(SCSelectB32(dst=sgpr(gcd), src0=sgpr(gcd), src1=sgpr(q)))
                module.add(SCmpGtU32(src0=sgpr(s), src1=sgpr(gcd), comment="phases too sparse to pay"))
                module.add(SCBranchSCC1(labelName=plain.getLabelName()))
            # |coeff| <= phases / 2, so one add brings it into [0, phases).
            module.add(SAddU32(dst=sgpr(gcd), src0=sgpr(coeff), src1=sgpr(phases)))
            module.add(SCmpLtI32(src0=sgpr(coeff), src1=0))
            module.add(SCSelectB32(dst=sgpr(coeff), src0=sgpr(gcd), src1=sgpr(coeff), comment="phase step, in phases"))
            module.add(SLShiftLeftB32(dst=sgpr(gcd), shiftHex=16, src=sgpr(phases)))
            module.add(SOrB32(dst=sgpr("RAPPhasePlan"), src0=sgpr(coeff), src1=sgpr(gcd), comment="RAP: phases above the phase step"))
            module.add(SBranch(labelName=ready.getLabelName()))
            writer.vgprPool.checkIn(vtmp)
        module.add(plain)
        module.add(SMovB32(dst=sgpr("RAPPhasePlan"), src=hex(1 << 16), comment="RAP: one phase, the plain grid stride"))
        module.add(ready)
        module.add(SMovB32(dst=sgpr("RAPPhaseStart"), src=sgpr(partition.cursor), comment="RAP: the first tile starts the first phase"))
        return module

    def rapPhaseWalkAdvance(self, writer, kernel, partition):
        """Move the cursor to the workgroup's next tile under rapPhaseWalkInit's order.

        Within a phase the cursor steps by the stride; past the bound it moves to
        the first tile of the next phase, skipping phases that start past the
        bound. The first tile of the first phase is the workgroup's rank, the only
        phase start below grid, so a start back below grid means every phase is
        done, and the cursor is left at the bound, which is what reserveNext and
        closeLoop test.
        """
        module = Module("StaticGrid RAP phase walk advance")
        cursor, bound, grid = partition.cursor, partition.bound, partition.grid
        start = "RAPPhaseStart"
        stay = Label(writer.labels.getNameInc("RAPPhaseStay"), "")
        nextPhase = Label(writer.labels.getNameInc("RAPPhaseNext"), "")
        emptyPhase = Label(writer.labels.getNameInc("RAPPhaseEmpty"), "")
        exhausted = Label(writer.labels.getNameInc("RAPPhaseDone"), "")
        with writer.allocTmpSgpr(3, tag="RAPPhaseAdvance") as tmp:
            stride, step, wrapped = tmp.idx, tmp.idx + 1, tmp.idx + 2
            module.add(SLShiftRightB32(dst=sgpr(stride), shiftHex=16, src=sgpr("RAPPhasePlan"), comment="RAP: phases"))
            module.add(SMulI32(dst=sgpr(stride), src0=sgpr(stride), src1=sgpr(grid), comment="RAP: stride within a phase"))
            module.add(SAddU32(dst=sgpr(cursor), src0=sgpr(cursor), src1=sgpr(stride), comment="RAP: next tile of this phase"))
            module.add(SCBranchSCC1(labelName=nextPhase.getLabelName(), comment="RAP: a wrapped cursor ends the phase"))
            module.add(SCmpLtU32(src0=sgpr(cursor), src1=sgpr(bound)))
            module.add(SCBranchSCC1(labelName=stay.getLabelName(), comment="RAP: still in this phase"))
            module.add(nextPhase)
            module.add(SAndB32(dst=sgpr(step), src0=sgpr("RAPPhasePlan"), src1=hex(0xFFFF), comment="RAP: phase step, in phases"))
            module.add(SCBranchSCC0(labelName=exhausted.getLabelName(), comment="RAP: a single phase, all done"))
            module.add(SMulI32(dst=sgpr(step), src0=sgpr(step), src1=sgpr(grid)))
            module.add(emptyPhase)
            module.add(SAddU32(dst=sgpr(start), src0=sgpr(start), src1=sgpr(step), comment="RAP: next phase"))
            module.add(SSubU32(dst=sgpr(wrapped), src0=sgpr(start), src1=sgpr(stride)))
            module.add(SCmpGeU32(src0=sgpr(start), src1=sgpr(stride)))
            module.add(SCSelectB32(dst=sgpr(start), src0=sgpr(wrapped), src1=sgpr(start), comment="start mod stride"))
            module.add(SCmpLtU32(src0=sgpr(start), src1=sgpr(grid), comment="RAP: back at the first phase, all done"))
            module.add(SCBranchSCC1(labelName=exhausted.getLabelName()))
            module.add(SCmpGeU32(src0=sgpr(start), src1=sgpr(bound), comment="RAP: an empty phase"))
            module.add(SCBranchSCC1(labelName=emptyPhase.getLabelName()))
            module.add(SMovB32(dst=sgpr(cursor), src=sgpr(start), comment="RAP: first tile of the next phase"))
            module.add(SBranch(labelName=stay.getLabelName()))
        module.add(exhausted)
        module.add(SMovB32(dst=sgpr(cursor), src=sgpr(bound), comment="RAP: exhausted"))
        module.add(stay)
        return module

    def activateReservedOrAcquire(self, writer, kernel, processing, tPA, tPB):
        writer.states.currentTileWork = processing.tileWork(kernel)
        partition = processing.staticPartition()
        if not partition.tile_units:
            return self.activateStaticRange(writer, kernel, processing, tPA, tPB)
        module = Module("StaticGrid activate tile")
        module.add(processing.materializeTile(writer, kernel, partition.cursor, tPA, tPB, head=True))
        if kernel["ReuseAcrossPersistent"]:
            module.add(self.rapPhaseWalkAdvance(writer, kernel, partition))
            return module
        module.add(SAddU32(dst=sgpr(partition.cursor), src0=sgpr(partition.cursor), src1=sgpr(partition.grid), comment="Advance by the persistent grid in tile units"))
        module.add(SCSelectB32(dst=sgpr(partition.cursor), src0=sgpr(partition.bound), src1=sgpr(partition.cursor), comment="A wrapped cursor is exhausted"))
        return module

    def __call__(self):
        raise NotImplementedError

    def reserveNext(self, writer, kernel, skipLabel):
        module = Module("StaticGrid reserveNext")
        partition = Component.TileProcessingStrategy.find(writer).staticPartition()
        module.add(SCmpEQU32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="Reserve next static assignment once"))
        module.add(SCMovB32(dst=sgpr("PersistentPrefetchState"), src=hex(RESERVED_MASK), comment="Reserved; no data issued yet"))
        module.add(SCmpGeU32(src0=sgpr(partition.cursor), src1=sgpr(partition.bound), comment="No next persistent iteration"))
        module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment=""))
        return module

    def peekTileBatch(self, writer, kernel, dstSgpr, dstMTileSgpr=None, dstNTileSgpr=None):
        """Return the batch of the tile about to be activated, without advancing it.

        Call at persistent-loop entry, before activateReservedOrAcquire/graWorkGroup.
        The cursor still identifies this iteration's tile here; activation advances
        it to the following tile, so peeking afterward can return a different batch.

        With ``dstMTileSgpr`` the tile's M-tile comes out as well. Batch and M-tile
        together name the A a tile reads -- A does not depend on N -- which is what
        ReuseAcrossPersistent's entry guard compares. A's address is built from
        WorkGroup0 after DefaultWGM, which folds the N-tile into it, so the M-tile
        goes through the same remap here. ``dstNTileSgpr`` is the same for B: the
        N-tile after the remap, WorkGroup1's value. One or the other, not both.
        """
        from .WorkGroupMappingAlgos import DefaultWGM
        partition = Component.TileProcessingStrategy.find(writer).staticPartition()
        assert partition.tile_units, "RAP needs whole-tile assignment"
        assert dstMTileSgpr is None or dstNTileSgpr is None, "peek one tile coordinate"
        module = Module("StaticGrid peekTileBatch")
        withTile = dstMTileSgpr is not None or dstNTileSgpr is not None
        # The other coordinate outlives the divide scratch, which is released before
        # the remap: this runs at the loop head's SGPR peak.
        with (writer.allocTmpSgpr(1, tag="PersistentBatchPeekTile") if withTile else nullcontext()) as other:
            # The coordinate not asked for lands in `other`: DefaultWGM needs both.
            mTile = dstMTileSgpr if dstMTileSgpr is not None else (other.idx if withTile else None)
            nTile = dstNTileSgpr if dstNTileSgpr is not None else (other.idx if withTile else None)
            with writer.allocTmpSgpr(2, 2, "PersistentBatchPeek") as tmp:
                module.add(SMulI32(dst=sgpr(tmp.idx), src0=sgpr("NumWorkGroups0"), src1=sgpr("NumWorkGroups1"), comment="Tiles per batch"))
                vtmp = writer.vgprPool.checkOut(2, "PersistentBatchDivide")
                tmpVgprRes = ContinuousRegister(idx=vtmp, size=2)
                module.add(scalarUInt32DivideAndRemainder(qReg=dstSgpr, dReg=partition.cursor, divReg=tmp.idx, rReg=tmp.idx + 1,
                    tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=withTile,
                    comment="Batch of the tile about to be activated"))
                if withTile:
                    # M varies fastest, so the M-tile is the remainder; the quotient is
                    # the N-tile.
                    module.add(scalarUInt32DivideAndRemainder(qReg=nTile, dReg=tmp.idx + 1, divReg="NumWorkGroups0", rReg=mTile,
                        tmpVgprRes=tmpVgprRes, wavewidth=kernel["WavefrontSize"], doRemainder=True,
                        comment="%s-tile of the tile about to be activated" % ("M" if dstMTileSgpr is not None else "N")))
                writer.vgprPool.checkIn(vtmp)
            if withTile:
                module.add(DefaultWGM(writer, kernel, "WGM", wg0=mTile, wg1=nTile))
        return module

    def closeLoop(self, writer, kernel):
        module = Module("StaticGrid closeLoop")
        always, beforeReentry = self.splitPersistentTileHandoff(writer, kernel)
        module.add(always)
        partition = Component.TileProcessingStrategy.find(writer).staticPartition()
        done = Label(writer.labels.getNameInc("StaticGrid_CloseDone"), "")
        module.add(SCmpGeU32(src0=sgpr(partition.cursor), src1=sgpr(partition.bound), comment="Check whether assigned work is exhausted"))
        module.add(SCBranchSCC1(labelName=done.getLabelName()))
        module.add(beforeReentry)
        with writer.allocTmpSgpr(3, tag="StaticGrid_closeLoop") as tmp:
            module.add(SLongBranchNegative(Label(writer.rapPersistentLoopEntryLabel(kernel), ""), tmp))
        module.add(done)
        return module


class DynamicWorkQueue(WorkAssignment):
    kernel = {"WorkAssignment": "DynamicWorkQueue"}
    def initialize(self, writer, kernel, processing):
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        module = Module("StreamK Dynamic openLoop")

        xccMapping = Component.XCCMapping.find(writer)
        module.add(xccMapping(writer, kernel))

        # Skip the gfx12 ttmp reread under clustering: defineAndResources already left
        # the cluster-decoded rank in WorkGroup0/1/2, and rereading ttmp9 (cluster_x here)
        # would collide PersistentWorkGroupIndex across the cluster.
        if writer.states.archCaps["WorkGroupIdFromTTM"] and not clusterEnabled(kernel["ClusterDim"]):
            module.add(SMovB32(dst=sgpr("WorkGroup0"), src="ttmp9", comment="workaround"))
            module.add(SAndB32(dst=sgpr("WorkGroup1"), src0=hex(0xFFFF), src1="ttmp7", comment="workaround"))
            module.add(SLShiftRightB32(dst=sgpr("WorkGroup2"), shiftHex=hex(0x10), src="ttmp7", comment="workaround"))

        # Under usesRawQueueRank the restore sets it instead.
        if not self.usesRawQueueRank(writer, kernel):
            module.add(SMovB32(dst=sgpr(partition.launch_rank), src=sgpr("WorkGroup0"), comment="Save original StreamK index"))
        module.add(self.emitRawRankRestore(writer, kernel, hybrid=False))
        # Work stealing: this WG has not yet seen its home queue empty.
        if kernel["WorkQueueStealing"]:
            module.add(SMovB32(dst=sgpr(partition.sticky_empty), src=0, comment="WS: home not yet empty"))
        # Two-tile SK (DP first)
        # Do DP tiles before SK
        skInitDone = Label("SK_InitDone", "")
        module.add(skInitDone)

        return module

    def activateReservedOrAcquire(self, writer, kernel, processing, tPA, tPB):
        module, item = self.acquireQueueItem(writer, kernel)
        writer.states.currentTileWork = processing.tileWork(kernel)
        module.add(processing.activateWorkItem(writer, kernel, tPA, tPB, item))
        return module

    def __call__(self):
        raise NotImplementedError

    def reserveNext(self, writer, kernel, skipLabel):
        """SK4 PAP back-edge predicate: pop the next work item once, up front.

        Unlike static StreamK (which can predict the next iteration from
        PersistentIteration/PersistentIterationEnd), SK4's next tile comes from a stateful
        work-queue pop and cannot be predicted without consuming a slot. We
        therefore pop it here (inside the NLL PAP window), stash it in
        NextWorkItem for the persistent back-edge's graWorkGroup to reuse,
        and mark PersistentPrefetchState so that back-edge never pops again (even on
        the draining iteration -- avoiding a double-consume of a termination
        token). When the pop drains the queue (index >= TotalItems) we skip the
        rest of PAP; the back-edge graWorkGroup then exits via KernelEnd.
        """
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        module = Module("StreamK Dynamic papHasNextPersistentIteration")
        reserved = Label(writer.labels.getNameInc("PAP_AlreadyReserved"), "")
        module.add(SCmpEQU32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="Has this next assignment already been reserved?"))
        module.add(SCBranchSCC0(labelName=reserved.getLabelName(), comment="Reuse work or exhaustion reservation without another pop"))
        # The OptNLL PAP window runs near the SGPR high-water mark, so let the
        # pop's scratch check-outs grow the pool (preventOverflow=False) instead
        # of tripping the preventOverflow guard.
        moduleFetch, sWorkItemIdx = self.fetchAndBroadcast(writer, kernel, preventOverflow=False, uniqueLabels=True)
        module.add(moduleFetch)
        module.add(SMovB32(dst=sgpr("NextWorkItem"), src=sgpr(sWorkItemIdx), comment="PAP: stash popped work item for persistent back-edge"))
        # Mark primed BEFORE the drain check so the back-edge reuses the stashed
        # work item (never re-pops) even when this pop drained the queue.
        module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=hex(RESERVED_MASK), comment="PAP: next work item reserved; no data issued"))
        writer.sgprPool.checkIn(sWorkItemIdx)
        module.add(reserved)
        module.add(SCmpGeU32(src0=sgpr("NextWorkItem"), src1=sgpr(partition.total_items), comment="PAP: queue drained (no next tile)?"))
        module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment="drained: skip next-tile prefetch"))
        return module

    def closeLoop(self, writer, kernel):
        module = Module("DynamicWorkQueue closeLoop")
        module.add(self.persistentTileHandoff(writer, kernel))
        with writer.allocTmpSgpr(3, tag="DynamicWorkQueue_closeLoop") as tmp:
            module.add(SLongBranchNegative(Label("PersistentLoopStart", ""), tmp))
        return module


class Hybrid(WorkAssignment):
    kernel = {"WorkAssignment": "Hybrid"}
    def initialize(self, writer, kernel, processing):
        partition = Component.TileProcessingStrategy.find(writer).queuePartition()
        module = Module("StreamK Hybrid openLoop")

        # Mapping reads the packed mode bit, so it must precede extraction.
        xccMapping = Component.XCCMapping.find(writer)
        module.add(xccMapping(writer, kernel))

        # Hybrid always has isPersistentConstantsToVgprEnabled(kernel) == False,
        # so save directly to the PersistentWorkGroupIndex SGPR (no VGPR-cache path).
        module.add(SMovB32(dst=sgpr(partition.launch_rank), src=sgpr("WorkGroup0"),
                           comment="Hybrid: save mapped persistent rank"))
        # Work stealing: this WG has not yet seen its home queue empty.
        if kernel["WorkQueueStealing"]:
            module.add(SMovB32(dst=sgpr(partition.sticky_empty), src=0,
                               comment="WS: home not yet empty"))

        module.add(Component.WorkAssignment.find(writer).extractMode(writer, kernel))
        module.add(self.emitRawRankRestore(writer, kernel, hybrid=True))

        # No USO prologue. Bit 30 must still be extracted and cleared above:
        # WorkAssignmentMode's dispatch is a plain SCmpEQU32==0 and the SKTiles
        # alias needs a clean tile count. Bit 29 is not USO here (see
        # _HYBRID_DYNAMIC_PARALLEL_BIT in StreamK.py).

        module.add(processing.initializePartition(writer, kernel))
        return module

    def activateReservedOrAcquire(self, writer, kernel, processing, tPA, tPB):
        module = Module("Hybrid activateReservedOrAcquire")
        writer.states.currentTileWork = processing.tileWork(kernel)
        def dynamic(mod):
            acquired, item = self.acquireQueueItem(writer, kernel)
            mod.add(acquired)
            mod.add(processing.activateWorkItem(writer, kernel, tPA, tPB, item))
        self.dispatch(writer, module, "GRA", dynamic,
                      lambda mod: mod.add(self.activateHybridStaticRange(writer, kernel, processing, tPA, tPB)))
        return module

    def __call__(self):
        raise NotImplementedError

    def extractMode(self, writer, kernel):
        return _extract_hybrid_mode()

    def dispatch(self, writer, module, tag, emitDynamic, emitStatic):
        """Emit mode-gated dual path: dynamic (SK4) first, static (SK3) second."""
        sk5Static = Label(writer.labels.getNameInc(f"SK5_Static{tag}"), "")
        sk5Done   = Label(writer.labels.getNameInc(f"SK5_{tag}Done"), "")

        module.add(SCmpEQU32(src0=sgpr("WorkAssignmentMode"), src1=0,
                             comment=f"SK5: mode bit == 0 -> SK3 (static) {tag}"))
        module.add(SCBranchSCC1(labelName=sk5Static.getLabelName(),
                                comment=f"SK5: branch to static {tag}"))

        module.addComment2(f"SK5 dynamic (SK4) {tag}")
        emitDynamic(module)

        module.add(SBranch(labelName=sk5Done.getLabelName(),
                           comment=f"SK5: skip static {tag}"))

        module.add(sk5Static)
        module.addComment2(f"SK5 static (SK3) {tag}")
        emitStatic(module)

        module.add(sk5Done)

    def reserveNext(self, writer, kernel, skipLabel):
        module = Module("Hybrid reserveNext")
        self.dispatch(writer, module, "PapHasNext",
                      lambda mod: mod.add(DynamicWorkQueue.reserveNext(self, writer, kernel, skipLabel)),
                      lambda mod: mod.add(StaticGrid().reserveNext(writer, kernel, skipLabel)))
        return module

    def closeLoop(self, writer, kernel):
        module = Module("Hybrid closeLoop")
        dynamic = Label("Hybrid_DynamicClose", "")
        done = Label("Hybrid_CloseDone", "")
        module.add(SCmpEQU32(src0=sgpr("WorkAssignmentMode"), src1=0, comment="Hybrid: static assignment selected"))
        module.add(SCBranchSCC0(labelName=dynamic.getLabelName()))
        module.add(StaticGrid().closeLoop(writer, kernel))
        module.add(SBranch(labelName=done.getLabelName()))
        module.add(dynamic)
        module.add(DynamicWorkQueue().closeLoop(writer, kernel))
        module.add(done)
        return module

class XCCMapping(Component):
    """
    XCC mapping code.
    """

class XCCMappingOff(XCCMapping):
    kernel = {"PersistentXCCMapping": 0}

    def __call__(self, writer, kernel):
        module = Module("XCCMapping Off")
        return module

class XCCMappingOn(XCCMapping):

    @classmethod
    def matches(cls, writer, debug=False):
        return writer.states.kernel["PersistentXCCMapping"] > 0

    def __call__(self, writer, kernel):
        module = Module("XCCMapping On")

        with writer.allocTmpSgpr(4, tag="PersistentXCCMappingOn_tmpSgprRes") as tmpSgprRes:
            sXCC   = tmpSgprRes.idx
            sGridC = tmpSgprRes.idx + 1
            sGridF = tmpSgprRes.idx + 2
            sGridM = tmpSgprRes.idx + 3
            sTmp = None
            sTmpRes = None
            sqTmp = writer.sgprPool.checkOut(1, "sqTmp")
            divisor = kernel["PersistentXCCMapping"]
            if ((divisor & (divisor - 1)) != 0): # Need temp registers if not power of 2
                sTmp = writer.sgprPool.checkOutAligned(2, 2, "sTmp", preventOverflow=not kernel.get("UseSubtileImpl", False))
                sTmpRes  = ContinuousRegister(idx=sTmp, size=2)

            # sGridC = ceil(grid / xccm)
            if hasHybridAssignment(kernel):
                # Mapping precedes mode extraction. The static grid is in slot 4,
                # while the dynamic grid is in slot 5 (SKGrid aliases skTiles).
                # Borrow sXCC until the grid divisions finish, without changing
                # the packed mode word or allocating another register.
                processing = Component.TileProcessingStrategy.find(writer)
                sGrid = sXCC
                module.add(SBitcmp1B32(src0=sgpr("MagicShiftItersPerTile"), src1=30))
                module.add(SCSelectB32(dst=sgpr(sGrid),
                                      src0=sgpr(processing.queuePartition().grid),
                                      src1=sgpr(processing.staticPartition().grid),
                                      comment="Hybrid launch grid for the active mode"))
            else:
                grid = Component.WorkAssignment.find(writer).gridRegister(writer, kernel)
                sGrid = writer.acquirePersistentConstSgpr(kernel, grid)
                if writer.isPersistentConstantsToVgprEnabled(kernel):
                    module.add(VReadfirstlaneB32(dst=sgpr(sGrid), src=vgpr(writer.states.persistentConstVgprs[grid])))
            module.add(SAddU32(dst=sgpr(sGridC), src0=sgpr(sGrid), src1=hex(kernel["PersistentXCCMapping"] - 1), comment="ceil(grid/xccm)"))
            module.add(scalarStaticDivideAndRemainder(qReg=sGridC, rReg=-1, dReg=sGridC, divisor=kernel["PersistentXCCMapping"], tmpSgprRes=sTmpRes, doRemainder=0))
            # sGridF = floor(grid / xccm)
            # sGridM = grid % xccm
            module.add(scalarStaticDivideAndRemainder(qReg=sGridF, rReg=sGridM, dReg=sGrid, divisor=kernel["PersistentXCCMapping"], tmpSgprRes=sTmpRes))
            if not hasHybridAssignment(kernel):
                writer.releasePersistentConstSgpr(sGrid)
            # sXCC = wg0 % xccm
            # sqtmp is temp register for quotient for non-power-of-2 case
            # sqtmp overlaps temp registers, works in this case and output is discarded
            module.add(scalarStaticDivideAndRemainder(qReg=sqTmp, rReg=sXCC, dReg="WorkGroup0", divisor=kernel["PersistentXCCMapping"], tmpSgprRes=sTmpRes, doRemainder=2))
            # Check if current XCC requires a remainder WG or not
            module.add(SCmpLtU32(src0=sgpr(sXCC), src1=sgpr(sGridM), comment="XCCM < Remainder"))
            module.add(SCSelectB32(dst=sgpr(sGridC), src0=sgpr(sGridC), src1=sgpr(sGridF), comment="Select multiplier"))
            module.add(SCSelectB32(dst=sgpr(sGridM), src0=0, src1=sgpr(sGridM), comment="Select remainder"))
            # WG = floor(wg0 / xccm) * xccm + XCCoffset + optional remainder
            module.add(scalarStaticDivideAndRemainder(qReg="WorkGroup0", rReg=-1, dReg="WorkGroup0", divisor=kernel["PersistentXCCMapping"], tmpSgprRes=sTmpRes, doRemainder=0))
            module.add(SMulI32(dst=sgpr(sXCC), src0=sgpr(sXCC), src1=sgpr(sGridC), comment="XCC group id"))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sXCC), comment="Add XCC group offset"))
            module.add(SAddU32(dst=sgpr("WorkGroup0"), src0=sgpr("WorkGroup0"), src1=sgpr(sGridM), comment="Add remainder offset"))

            writer.sgprPool.checkIn(sqTmp)
            if sTmp is not None:
                writer.sgprPool.checkIn(sTmp)

        return module
