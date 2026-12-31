# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Persistent lifecycle, prefetch/reuse orchestration, and emitter state."""

from contextlib import contextmanager
from copy import deepcopy
from rocisa.code import Module, Label
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SAndB32, SOrB32, SXorB32, SMovB32, VMovB32, VReadfirstlaneB32, SCmpEQU32, SCmpLeU32, SCBranchSCC0, SCBranchSCC1, SBranch, SWaitCnt, SBitcmp1B32, SBarrier, SLShiftRightB32, SLongBranchNegative, \
  SAddU32, SAddCU32, SSubU32, SSubBU32, SAddI32
from ..ExecutionPolicy import isPersistent
from ..Components.LoopModel.Program import loop_end_label
from math import ceil, log2
from ..Component import Component
from ..Common import persistentSpatialCluster
from ..ExecutionPolicy import isStreamK, isStreamKSpatialCluster
from . import TileDecode
from ..ir import sched_rocisa_view
from rocisa.register import RegisterPool
import abc

# PersistentPrefetchState: bit 0 first PGR group issued, bit 1 its LDS bank,
# bit 2 the record holds the next tile (set by the NGLL decode leaf), bit 31 reserved.
PAP_RECORD_READY_BIT = 2
PAP_RECORD_READY = 1 << PAP_RECORD_READY_BIT
# Bit 30: the PAP group held back to issue after the NLL's barrier
# (KernelWriter._papIssueAfterNllSyncTokens) is for a StreamK range with no full
# DepthU iteration and must not issue. Latched by setupPrefetchAcrossPersistentLoads
# and cleared at the deferred issue, so nothing else ever sees it.
PAP_ZERO_ITER_SKIP_BIT = 30
PAP_ZERO_ITER_SKIP_MASK = 1 << PAP_ZERO_ITER_SKIP_BIT


class PersistentKernelState:
    """Emitter state and borrowed registers for the persistent loop lifecycle."""

    def papTileIdentityNames(self, kernel):
        return self.states.currentTileWork.borrowedIdentity(kernel)

    @contextmanager
    def allocPapTileIdentity(self, kernel, subtile=False):
        names = self.papTileIdentityNames(kernel)
        if subtile:
            base = self.vgprPool.checkOutAligned(len(names), 1, "Subtile PAP tile identity")
            try:
                yield {name: base + i for i, name in enumerate(names)}
            finally:
                self.vgprPool.checkIn(base)
        elif self.papRecordNames(kernel):
            # The record holds the current identity while the next tile is mapped
            # in place; the restore then swaps the two (papRestoreCurrentTileIdentity).
            yield {name: record for record, name in self.papRecordNames(kernel)}
        else:
            with self.allocTmpSgpr(len(names), alignment=1, tag="PAP tile identity") as tmp:
                yield {name: tmp.idx + i for i, name in enumerate(names)}

    def papCheckpointCurrentTileIdentity(self, kernel, prevTile, subtile=False):
        module = Module("papCheckpointCurrentTileIdentity")
        move, register = (VMovB32, vgpr) if subtile else (SMovB32, sgpr)
        for name in self.papTileIdentityNames(kernel):
            module.add(move(dst=register(prevTile[name]), src=sgpr(name), comment="checkpoint %s for PAP restore" % name))
        return module

    def papRestoreCurrentTileIdentity(self, kernel, prevTile, subtile=False):
        module = Module("papRestoreCurrentTileIdentity")
        if not subtile and self.papRecordNames(kernel):
            for record, name in self.papRecordNames(kernel):
                assert prevTile[name] == record
                module.add(SXorB32(dst=sgpr(name), src0=sgpr(name), src1=sgpr(record), comment="swap: next ^ current"))
                module.add(SXorB32(dst=sgpr(record), src0=sgpr(name), src1=sgpr(record), comment="PAP record: next %s" % name))
                module.add(SXorB32(dst=sgpr(name), src0=sgpr(name), src1=sgpr(record), comment="restore current %s after PAP" % name))
            return module
        move, register = (VReadfirstlaneB32, vgpr) if subtile else (SMovB32, sgpr)
        for name in self.papTileIdentityNames(kernel):
            module.add(move(dst=sgpr(name), src=register(prevTile[name]), comment="restore current %s after PAP" % name))
        return module

    def tileReg(self, name):
        """The register holding tile-identity field name: itself, or the PAP record
        while the issue block programs the next tile from it (papTileRegisters)."""
        return self.states.tileRegOverride.get(name, name)

    @contextmanager
    def papTileRegisters(self, kernel):
        """Read the tile identity from the PAP record for the duration."""
        assert not self.states.tileRegOverride, "nested tile override"
        self.states.tileRegOverride = {name: record for record, name in self.papRecordNames(kernel)}
        try:
            yield
        finally:
            self.states.tileRegOverride = {}

    def papRecordNames(self, kernel):
        """[(record, identity)] SGPR names of the next-tile record, or [] without one.

        PAP decodes the next tile to issue its first loads. The record keeps that
        decode (the identity the borrow path already lists) until the next tile's
        head, which copies it instead of decoding again. PersistentPrefetchState
        bit 0 implies the record holds the tile that group belongs to.
        Only StaticGrid has one: a queue's next item has its own reservation
        path, and its PAP mapping does not apply the runtime WGM the head does.
        Only TDM A+B PAP (gfx1250) has one: buffer-load and subtile PAP on other
        targets keep the decode at the head. A kernel the record pushes past
        MaxSgpr is generated again without it (papRecordDisabled).
        """
        if not self.papRecordPossible(kernel) or self.papRecordDisabled:
            return []
        processing = Component.TileProcessingStrategy.find(self)
        return [("PapNext" + name, name) for name in processing.tileWork(kernel).borrowedIdentity(kernel)]

    def papRecordPossible(self, kernel):
        """Whether the kernel takes a next-tile record unless it runs out of SGPRs."""
        return bool(self.isPrefetchAcrossPersistentEnabled(kernel) and kernel["WorkAssignment"] == "StaticGrid"
                    and kernel["enableTDMA"] and kernel["enableTDMB"])

    def papNgllDecodeUnsupportedReason(self, kernel):
        """Why the next tile cannot be decoded ahead of the PAP issue, or None.

        Each reason keeps the borrowing issue: PAP maps the next tile in place over
        the current identity and, with a record, swaps it into the record as it
        restores the current tile (still one decode), not papDecodeSerial. None
        selects the decode leaf and the record-driven issue. The leaf heads the
        first NGLL sub-iteration, or with HalfPLR, which has no NGLL, the unrolled
        loop's first trip (halfPlrPapDecodeLeaf).
        """
        if not self.papRecordNames(kernel):
            return "no next-tile record (PAP off, a queue assignment, buffer-load PAP or no SGPRs)"
        # HalfPLR and ReuseAcrossPersistent force SuppressNoLoadLoop. A RAP HalfPLR main
        # loop has no PAP block, so no loop entry for the leaf. (A record implies gfx1250
        # TDM, where subtile PAP and custom main-loop schedules are rejected with PAP.)
        if kernel["_HalfPLR"]:
            hasLeafSite = not kernel["ReuseAcrossPersistent"]
        else:
            hasLeafSite = kernel["PrefetchGlobalRead"] == 2 and not kernel["SuppressNoLoadLoop"]
        if not hasLeafSite:
            return "no no-global-load loop or HalfPLR loop entry to hide the decode in"
        if isStreamKSpatialCluster(kernel):
            return "the StreamK cluster tile mapping is not branch-free"
        if kernel["SpaceFillingAlgo"]:
            return "the space-filling walk has data-dependent control flow"
        from .WorkGroupMappingAlgos import persistentClusterAIDRemap
        if persistentClusterAIDRemap(kernel):
            return "the cluster AID remap has data-dependent control flow"
        return None

    def _papRecordDst(self, kernel):
        rec = {name: record for record, name in self.papRecordNames(kernel)}
        names = ["WorkGroup0", "WorkGroup1", "WorkGroup2", "StreamKLocalStart", "StreamKLocalEnd",
                 "PersistentPhantomTile"]
        return [rec[n] for n in names if n in rec]

    def papDecodeLeaf(self, kernel):
        """Decode the next tile into the record, built to hide in the NGLL's WMMA stream.

        Pure: no EXEC write, branch, memory access or counter wait. The tile chain
        (cursor -> wg0/wg1/batch[/K range]) and the tile-invariant WGM setup are
        independent and join in the branch-free remap. It runs speculatively, also
        when there is no next tile (the issue then skips and bit 0 stays clear), and
        ends by setting PersistentPrefetchState bit 2: the record is ready.
        """
        processing = Component.TileProcessingStrategy.find(self)
        dst = self._papRecordDst(kernel)
        module = Module("PAP decode next tile in the NGLL")
        if persistentSpatialCluster(kernel):
            # The cluster decode divides by block counts with EXEC-free divides, and a
            # persistent cluster kernel has no runtime WGM (ClusterAIDRemap is off).
            with self.allocTmpSgpr(1, tag="PAP decode tile") as t:
                module.add(processing.decodeTileInto(self, kernel, t.idx, dst))
            module.add(SOrB32(dst=sgpr("PersistentPrefetchState"), src0=sgpr("PersistentPrefetchState"),
                              src1=PAP_RECORD_READY, comment="PAP record holds the next tile"))
            return module
        # Fifteen SGPRs and four VGPRs. The reciprocals of every divisor are
        # tile-invariant, so the tile chain and the remap are SALU only:
        # (a, nFirst, nFull, last, za, zl) live to the join, (z1, z2) through the
        # tile chain, three more serve the reciprocals and the WGM setup, and four
        # the tile chain and then the join.
        vTmp = self.vgprPool.checkOut(4, "PAP decode reciprocals")
        with self.allocTmpSgpr(6, alignment=1, tag="PAP decode WGM") as w, \
             self.allocTmpSgpr(5, alignment=1, tag="PAP decode reciprocals") as r, \
             self.allocTmpSgpr(4, alignment=1, tag="PAP decode tile") as t:
            setup = tuple(range(w.idx, w.idx + 6))
            z1, z2 = r.idx, r.idx + 1
            # Program order sets the order of SCC writes, so work whose SCC writes wait
            # on a VALU reciprocal goes after work that can run meanwhile: the WGM
            # decode, the tile reciprocals, the band (on 1/|WGM|), the tile chain (on
            # the tile reciprocals), then the short band's reciprocal, which waits
            # for the band.
            decode, band, lastReciprocal = TileDecode.wgmSetupParts(kernel, "WGM", (*setup, r.idx + 4), vTmp + 2)
            module.add(decode)
            module.add(TileDecode.tileReciprocals(z1, z2, r.idx + 2, vTmp, r.idx + 3))
            module.add(band)
            module.add(processing.decodeTileInto(self, kernel, t.idx, dst, rcp=(z1, z2)))
            module.add(lastReciprocal)
            module.add(TileDecode.wgmRemap(kernel, "WGM", dst[0], dst[1], setup,
                                           (t.idx, t.idx + 1, t.idx + 2, z1, t.idx + 3)))
        self.vgprPool.checkIn(vTmp)
        module.add(SOrB32(dst=sgpr("PersistentPrefetchState"), src0=sgpr("PersistentPrefetchState"),
                          src1=PAP_RECORD_READY, comment="PAP record holds the next tile"))
        return module

    def papDecodeLeafIfItFits(self, kernel):
        """papDecodeLeaf, or None when the NGLL cannot spare its registers.

        The leaf is tried with the register pools saved; a leaf that would push the
        kernel past MaxSgpr, or its VGPR pool past MaxVgpr, is dropped and the issue
        decodes serially instead, as it does when the NGLL is bypassed. The trial
        catches its register overflows (scratch, and StreamK constants read back from
        VGPRs) before they are reported, so it never sets overflowedResources and has
        none to undo; AssertOnSgprOverflow does not raise inside it. A VGPR pool that
        was already past MaxVgpr (a proposal register allocation settles) only fails
        the trial if the leaf grows it.
        """
        saved = (deepcopy(self.sgprPool), deepcopy(self.vgprPool))
        vgprLimit = max(self.states.regCaps["MaxVgpr"], self.vgprPool.size())
        overflow = []
        reject = self.setOverflowedResources

        def registerOverflow(kernel, code):
            if code not in (1, 2):
                reject(kernel, code)
            overflow.append(code)

        assertOnSgprOverflow = self.db["AssertOnSgprOverflow"]
        self.db["AssertOnSgprOverflow"] = False
        self._reportTmpSgprOverflow = lambda num, tag: overflow.append(tag)
        self.setOverflowedResources = registerOverflow
        try:
            leaf = self.papDecodeLeaf(kernel)
        finally:
            del self._reportTmpSgprOverflow
            del self.setOverflowedResources
            self.db["AssertOnSgprOverflow"] = assertOnSgprOverflow
        if (overflow or self.sgprPool.size() > self.states.regCaps["MaxSgpr"]
                or self.vgprPool.size() > vgprLimit):
            self.sgprPool, self.vgprPool = saved
            return None
        return leaf

    def papDecodeSerial(self, kernel):
        """The issue block's decode when the NGLL did not run: the same tile, into the record.

        The remap is DefaultWGM. A space-filling walk remaps WorkGroup0/1 in place, so
        papNgllDecodeUnsupportedReason keeps such a kernel on the borrowing issue, which
        never reaches here."""
        from .WorkGroupMappingAlgos import DefaultWGM
        assert not kernel["SpaceFillingAlgo"], "the serial PAP decode applies DefaultWGM, not a space-filling walk"
        processing = Component.TileProcessingStrategy.find(self)
        dst = self._papRecordDst(kernel)
        module = Module("PAP decode next tile (serial)")
        # StreamK's skTileIndex reads the magic shift back into sTmp+3: with three temps
        # the pool hands that register out again for the magic number.
        with self.allocTmpSgpr(4 if isStreamK(kernel) else 3, alignment=1, tag="PAP decode tile") as t:
            module.add(processing.decodeTileInto(self, kernel, t.idx, dst))
        module.add(DefaultWGM(self, kernel, "WGM", wg0=dst[0], wg1=dst[1]))
        return module

    def papReadRecord(self, kernel):
        """Primed head: take the tile identity PAP decoded."""
        module = Module("papReadRecord")
        for record, name in self.papRecordNames(kernel):
            module.add(SMovB32(dst=sgpr(name), src=sgpr(record), comment="primed: %s from the PAP record" % name))
        return module

    def papBranchIfPrimed(self, kernel, label, comment="primed: decoded from the PAP record"):
        module = Module("papBranchIfPrimed")
        module.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="primed by PAP?"))
        module.add(SCBranchSCC1(labelName=label.getLabelName(), comment=comment))
        return module

    def papPrimedOrDecode(self, kernel, decode, primedExtra=None, tag="Tile"):
        """Head: copy the record when PAP primed this tile, else run decode.

        Without a record this is decode alone.
        """
        module = Module("papPrimedOrDecode")
        if not self.papRecordNames(kernel):
            module.add(decode)
            return module
        cold = Label(self.labels.getNameInc("PapCold%s" % tag), "")
        decoded = Label(self.labels.getNameInc("PapDecoded%s" % tag), "")
        module.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="primed by PAP?"))
        module.add(SCBranchSCC0(labelName=cold.getLabelName(), comment="cold tile: decode it"))
        module.add(self.papReadRecord(kernel))
        if primedExtra is not None:
            module.add(primedExtra)
        module.add(SBranch(labelName=decoded.getLabelName(), comment="primed tile is decoded"))
        module.add(cold)
        module.add(decode)
        module.add(decoded)
        self.papLendRecord(kernel)
        return module

    def papLendRecord(self, kernel):
        """Lend the record's SGPRs to the rest of the tile setup, the head having read it.

        The record is live from the next tile's decode (NGLL leaf or PAP issue) to the
        head that reads it. The setup after the head is the kernel's SGPR peak and
        reads no record, so its temporaries may use those registers. setupNewTile
        takes them back (papReclaimRecord) before the code that writes the record.
        """
        for record, _ in self.papRecordNames(kernel):
            self.addSgprVarToPool(record)

    def papReclaimRecord(self, kernel):
        """End of the tile setup: the record's SGPRs hold the record again.

        If the setup still holds one, the record has no SGPRs across the tile: like
        an SGPR overflow, the kernel is generated again without it (_getKernelSource).
        """
        lent = [record for record, _ in self.papRecordNames(kernel)
                if record in self.states.freeSgprVarPool]
        pool = self.sgprPool.getPool()
        held = sorted({pool[self.sgprs[record]].tag for record in lent
                       if pool[self.sgprs[record]].status != RegisterPool.Status.Available})
        if held:
            self.states.overflowedResources = 2
            raise RuntimeError("PAP record SGPRs lent to the tile setup are still held by %s" % held)
        for record in lent:
            self.removeSgprVarFromPool(record)

    def halfPlrPrefetchAcrossPersistentLabel(self):
      if not hasattr(self.states, "halfPlrPapLabel"):
        self.states.halfPlrPapLabel = Label(
            self.labels.getNameInc("HalfPlrPrefetchAcrossPersistent"), "")
      return self.states.halfPlrPapLabel

    def halfPlrPrefetchAcrossPersistentReturnLabel(self, loopCopy):
      if not hasattr(self.states, "halfPlrPapReturnLabels"):
        self.states.halfPlrPapReturnLabels = {}
      if loopCopy not in self.states.halfPlrPapReturnLabels:
        self.states.halfPlrPapReturnLabels[loopCopy] = Label(
            self.labels.getNameInc("ReturnFromHalfPlrPAP_%u" % loopCopy), "")
      return self.states.halfPlrPapReturnLabels[loopCopy]

    def halfPlrPrefetchAcrossPersistentEntryLabel(self, loopCopy):
      if not hasattr(self.states, "halfPlrPapEntryLabels"):
        self.states.halfPlrPapEntryLabels = {}
      if loopCopy not in self.states.halfPlrPapEntryLabels:
        self.states.halfPlrPapEntryLabels[loopCopy] = Label(
            self.labels.getNameInc("HalfPlrPAPEntry_%u" % loopCopy), "")
      return self.states.halfPlrPapEntryLabels[loopCopy]

    def callHalfPlrPrefetchAcrossPersistent(self, kernel, loopCopy):
      """Jump to the shared PAP block before the final HalfPLR loop trip."""
      module = Module("callHalfPlrPrefetchAcrossPersistent")
      if not (kernel["_HalfPLR"] and kernel["PrefetchAcrossPersistent"]):
        return module

      module.add(SCmpEQU32(
          src0=self.loopCounter(kernel, self.states.unrollIdx),
          src1=1,
          comment="HalfPLR PAP before final unrolled-loop trip"))
      module.add(SCBranchSCC1(
          labelName=self.halfPlrPrefetchAcrossPersistentEntryLabel(loopCopy).getLabelName(),
          comment="short branch to out-of-line PAP entry when LoopCounter == 1"))
      module.add(self.halfPlrPrefetchAcrossPersistentReturnLabel(loopCopy))
      return module

    def halfPlrPapFoldsLoopExit(self, kernel, loopIdx, loopCopy, endCounter):
      """Whether a copy boundary shares one test between the loop exit and PAP."""
      if not (kernel["_HalfPLR"] and kernel["PrefetchAcrossPersistent"]):
        return False
      return loopIdx == self.states.unrollIdx and loopCopy >= 0 and endCounter == 0

    def halfPlrPapMasksLastTripOutOfLine(self, kernel):
      """Whether the shared PAP block applies HalfPLR's last-trip increment mask.

      Every last unrolled trip is entered through that block at LoopCounter one
      (the one-trip entry and every copy boundary test the counter there), so
      the mask, conditional on PAP not having primed, runs once per tile instead
      of on every trip.
      """
      if not (kernel["_HalfPLR"] and kernel["PrefetchAcrossPersistent"]):
        return False
      # Single-wave TDM masks each increment in a temporary (tdmIncrementAB).
      if self.hplrMasksLoopIncrement(kernel, 0):
        return False
      # These main loops have no HalfPLR PAP block (subtile, custom schedule, RAP).
      return not (kernel.get("UseSubtileImpl") or kernel["UseCustomMainLoopSchedule"]
                  or kernel["ReuseAcrossPersistent"])

    def halfPlrPapIssuesInLastTrip(self, kernel):
      """Whether the HalfPLR PAP block leaves its first-PGR loads to the last trip.

      The last trip issues silenced loads; when the block issued its own loads
      before them, the last trip's tensor wait (s_wait_tensorcnt 0) also waited
      for the next tile's group. The block instead refreshes the descriptors and
      undoes the last trip's swap and increment ahead of time, and the last trip
      keeps them enabled once PAP primed: its loads are the next tile's first
      group. Needs PGR2, whose trips swap and increment before they load (a PGR1
      trip loads first, so the undo would move its loads a step back into the
      bank being read), the plain last-trip increment (no StaggerU wrap), no
      stashed TDM members, and no zero-iteration skip of a K range
      (papZeroIterGuard: that test would have nothing to gate in the last trip,
      e.g. an empty tail-folded StreamK unit). Tail folding's K dim step is
      undone with the increment (papUndoLastTripAdvance).

      Only DataParallel spatial-cluster kernels qualify: their block takes the
      split cluster handoff (papSplitsClusterHandoff), and StreamK spatial
      clusters refuse PAP. Every other TDM PAP kernel also carries StaggerU code
      (KernelWriter drops it for workgroup clusters).
      """
      from .TDMFuse import tdmStashedMembers
      if not self.halfPlrPapMasksLastTripOutOfLine(kernel):
        return False
      if not persistentSpatialCluster(kernel) or isStreamKSpatialCluster(kernel):
        return False
      if not (kernel["enableTDMA"] and kernel["enableTDMB"] and kernel["SuppressNoLoadLoop"]):
        return False
      if kernel["PrefetchGlobalRead"] != 2:
        return False
      if self.states.staggerUCode or tdmStashedMembers(kernel):
        return False
      return not self.papZeroIterGuard(kernel)

    # The last trip's advance: an add/sub on a descriptor field (address, tail folding's
    # K dim) by an operand built from loop-invariant registers, or the extract / reduce /
    # clamp at zero / insert of a dim1 K dim (tailFoldScaleKDim). Inverting each add/sub
    # and replaying the rest is exact: the integer fields are modular, and the clamp sees
    # the refreshed K dim (>= 0) plus the step, so max(K + step - step, 0) == K.
    _PAP_UNDO_INVERSE = {"SAddU32": SSubU32, "SAddCU32": SSubBU32, "SSubU32": SAddU32,
                         "SSubBU32": SAddCU32, "SSubI32": SAddI32}
    _PAP_UNDO_REPLAY = {"TextBlock", "SLShiftLeftB32", "SLShiftRightB32", "SLShiftLeftB64", "SLShiftRightB64",
                        "SMovB32", "SMaxI32", "SAndB32", "SOrB64", "SCSelectB32", "SCmpEQU32", "SCmpLgU32",
                        "SCmpLtU32", "SCmpGeU32", "SBitcmp1B32", "VReadfirstlaneB32"}

    def papUndoLastTripAdvance(self, kernel, tPA, tPB):
      """Undo the last trip's descriptor swap and increment (and tail folding's K dim step),
      which run before its loads."""
      module = Module("PAP: undo the last trip's descriptor advance")
      pairs = list(self.papTdmRefreshPairs(kernel, tPA, tPB))
      if kernel["ProblemType"]["MXBlockA"] and kernel["ProblemType"]["MXBlockB"]:
        pairs += self.papTdmRefreshPairs(kernel, tPA["MX"], tPB["MX"])
      for pairA, pairB in pairs:
        for tP in (pairA, pairB):
          # Two buffers: the swap is its own inverse.
          module.add(self.tdmSwapLdsOffset(kernel, tP))
        for item in self.tdmIncrementABWaveSperated(kernel, pairA, pairB).flatitems():
          view = sched_rocisa_view(item)
          name = type(view).__name__
          if name in self._PAP_UNDO_INVERSE:
            # Only descriptor fields (and the dim1 K dim's extracted copy, SSubI32) accumulate.
            assert name == "SSubI32" or ("tdm" in str(view.dst) and "Group" in str(view.dst)), \
              "PAP: %s on %s is not a descriptor step" % (name, view.dst)
            # The inverse keeps the operand order, so it undoes only dst = dst +/- step.
            assert str(view.srcs[0]) == str(view.dst), \
              "PAP: %s on %s is not in place" % (name, view.dst)
            item = self._PAP_UNDO_INVERSE[name](
              dst=view.dst, src0=view.srcs[0], src1=view.srcs[1], comment="PAP: undo the last trip's increment")
          elif name == "TextBlock":
            continue
          else:
            assert name in self._PAP_UNDO_REPLAY, "PAP: cannot undo %s in the last trip's advance" % name
          module.add(item)
      return module

    def callHalfPlrPrefetchAcrossPersistentOrExit(self, kernel, loopCopy, exitLabel):
      """One hoistable test per trip: LoopCounter <= 1 leaves the loop body for an
      out-of-line stub that exits at zero, else runs PAP and returns."""
      module = Module("callHalfPlrPrefetchAcrossPersistentOrExit")
      if not hasattr(self.states, "halfPlrPapExitLabels"):
        self.states.halfPlrPapExitLabels = {}
      self.states.halfPlrPapExitLabels[loopCopy] = exitLabel.getLabelName()
      module.add(SCmpLeU32(
          src0=self.loopCounter(kernel, self.states.unrollIdx), src1=1,
          comment="last trips leave the loop body: exit at zero, else HalfPLR PAP"))
      module.add(SCBranchSCC1(
          labelName=self.halfPlrPrefetchAcrossPersistentEntryLabel(loopCopy).getLabelName(),
          comment="out-of-line loop exit or HalfPLR PAP entry"))
      module.add(self.halfPlrPrefetchAcrossPersistentReturnLabel(loopCopy))
      return module

    def halfPlrPapDecodeLeaf(self, kernel):
      """The decode leaf at the HalfPLR unrolled-loop entry, once per tile.

      The PAP block before the last trip then reads the record instead of decoding
      between two trips. A one-trip tile enters that block ahead of the leaf and
      decodes there, serially; the leaf then decodes the same tile into the record
      again and sets the ready bit, which the next head clears with the primed
      state. The second decode is redundant, not wrong. The leaf stays after the
      return label: moving it ahead of the branch would change every HalfPLR PAP
      kernel to save one decode on one-trip tiles only.
      (The backend keeps the leaf out of the first trip's WMMAs: the InitCIterWmma
      peel starts its own block.)
      """
      module = Module("halfPlrPapDecodeLeaf")
      if not kernel["_HalfPLR"] or self.papNgllDecodeUnsupportedReason(kernel) is not None:
        return module
      leaf = self.papDecodeLeafIfItFits(kernel)
      if leaf is not None:
        self.states.papDecodeLeafEmitted = True
        module.add(leaf)
      return module

    def emitHalfPlrPrefetchAcrossPersistentBlock(
        self, kernel, tensorParametersA, tensorParametersB):
      """Emit one PAP body shared by all three rotating HalfPLR loop copies."""
      module = Module("halfPlrPrefetchAcrossPersistentBlock")
      if not (kernel["_HalfPLR"] and kernel["PrefetchAcrossPersistent"]):
        return module

      afterLabel = Label(self.labels.getNameInc("AfterHalfPlrPAPBlock"), "")
      module.add(SBranch(
          labelName=afterLabel.getLabelName(),
          comment="normal loop-exit path skips out-of-line HalfPLR PAP block"))
      entryLabels = getattr(self.states, "halfPlrPapEntryLabels", {})
      returnLabels = getattr(self.states, "halfPlrPapReturnLabels", {})
      assert entryLabels, "no HalfPLR loop copy registered a PAP entry"
      assert set(entryLabels) == set(returnLabels), \
          "every HalfPLR PAP entry needs its own return label"
      if self.halfPlrPapMasksLastTripOutOfLine(kernel):
        # The last-trip increment mask runs only here, so every trip that can be
        # the last one must enter this block: the one-trip entry (0) and the
        # boundary in front of each loop copy (1..unrollLoopCopies). A loop shape
        # with a copy boundary but no PAP test would run that trip unmasked, e.g.
        # UnrollLoopSwapGlobalReadOrder's two-body loop (unreachable today: the
        # TDM loads HalfPLR requires leave one G2L VGPR per tensor, which it rejects).
        assert set(entryLabels) == set(range(self.states.unrollLoopCopies + 1)), \
            "HalfPLR PAP masks the last trip out of line, but only entries %s of %s exist" \
            % (sorted(entryLabels), list(range(self.states.unrollLoopCopies + 1)))
      # The selector is live from an entry trampoline, through the shared body, to the
      # return dispatch, so hold it across all of them; nested PAP code then cannot
      # reuse it.
      with self.allocTmpSgpr(1, tag="HalfPlrPAPReturnSelector") as selector:
        returnSelector = selector.idx
        exitLabels = getattr(self.states, "halfPlrPapExitLabels", {})
        for loopCopy in sorted(entryLabels):
          module.add(entryLabels[loopCopy])
          if loopCopy in exitLabels:
            module.add(SCmpEQU32(
                src0=self.loopCounter(kernel, self.states.unrollIdx), src1=0,
                comment="folded loop-exit test of HalfPLR loop copy %u" % loopCopy))
            module.add(SCBranchSCC1(labelName=exitLabels[loopCopy], comment="exit unrolled loop"))
          module.add(SMovB32(
              dst=sgpr(returnSelector),
              src=loopCopy,
              comment="select branch-back label for HalfPLR loop copy %u" % loopCopy))
          module.add(SBranch(
              labelName=self.halfPlrPrefetchAcrossPersistentLabel().getLabelName(),
              comment="join shared HalfPLR PAP body"))
        module.add(self.halfPlrPrefetchAcrossPersistentLabel())
        self.states.papIssueInLastTrip = self.halfPlrPapIssuesInLastTrip(kernel)
        try:
          module.add(self.prefetchAcrossPersistent(
              kernel, tensorParametersA, tensorParametersB, skipBarrier=False))
        finally:
          self.states.papIssueInLastTrip = False
        module.add(self.papMaskLastTripIncrements(kernel, tensorParametersA, tensorParametersB))

        returnIds = sorted(returnLabels)
        for loopCopy in returnIds[:-1]:
          module.add(SCmpEQU32(
              src0=sgpr(returnSelector),
              src1=loopCopy,
              comment="return to HalfPLR loop copy %u" % loopCopy))
          module.add(SCBranchSCC1(
              labelName=returnLabels[loopCopy].getLabelName(),
              comment="return to matching HalfPLR loop copy"))
        module.add(SBranch(
            labelName=returnLabels[returnIds[-1]].getLabelName(),
            comment="return to the final HalfPLR loop copy"))
      module.add(afterLabel)
      return module

    def isPrefetchAcrossPersistentEnabled(self, kernel):
      """Consume PAP capability resolved during solution derivation."""
      return bool(kernel.get("_PrefetchAcrossPersistentEnabled",
                             kernel.get("PrefetchAcrossPersistent", 0)))

    # ReuseAcrossPersistent has no predicate of its own: emitters read
    # kernel["ReuseAcrossPersistent"] the way they read kernel["_HalfPLR"]. Every
    # precondition RAP has is a reject in Solution.assignDerivedParameters -- or,
    # for nonpersistent work, a clear of the flag itself -- so a solution that
    # reaches codegen with the flag set has already been checked.
    #
    # RAP is deliberately independent of PrefetchAcrossPersistent. They share a
    # persistent loop and nothing else: PAP overlaps the next tile's loads with
    # this tile's compute, RAP holds A across tiles, and RAP 1 with PAP 0 is a
    # supported combination. RAP requires full-K tiles; PAP also supports partitioned work.

    # Which operand ReuseAcrossPersistent holds, by value. The parameter names one
    # operand, not a set of them: 1 holds A and 2 holds B, never both.
    _RAP_RESIDENT_TCS = {0: (), 1: ("A", "MXSA"), 2: ("B", "MXSB")}

    def rapResidentTcs(self, kernel):
      """Tensor chars held resident: A and its scales, B and its scales, or none.

      Emitters ask this rather than testing the parameter's value, so the operand a
      site handles decides what it does, and the same code serves either side.
      """
      return self._RAP_RESIDENT_TCS[kernel["ReuseAcrossPersistent"]]

    def rapResidentTileSgpr(self, kernel):
      """The persistent SGPR naming the tile coordinate the resident operand depends on.

      A depends on the M-tile and B on the N-tile, each after DefaultWGM; both also
      depend on the batch, which RAPResidentBatch holds.
      """
      return "RAPResidentMTile" if "A" in self.rapResidentTcs(kernel) else "RAPResidentNTile"

    def rapResidentKTiles(self, kernel):
      """How many k-tiles of the resident operand are held; 1 (i.e. no residency) when RAP is off."""
      if not kernel["ReuseAcrossPersistent"]:
        return 1
      return kernel["_RAPNumResidentKTiles"]

    def rapResidentBufferSets(self, kernel, tc, default):
      """Register buffer sets for tc: LoopIters per resident k-tile if tc is resident.

      rapResidentBufferIdx numbers a resident operand's sets k-tile * LoopIters + u,
      so the block holds one set per iteration of every resident k-tile, whatever
      the prefetch slots. A tensor that is not resident keeps the default count.
      """
      if tc not in self.rapResidentTcs(kernel):
        return default
      return kernel["LoopIters"] * self.rapResidentKTiles(kernel)

    def rapSkipsResidentLoads(self, kernel, tc):
      """Does the section being emitted skip tc's loads because tc is already resident?"""
      return self.states.rapDropResidentLoads and tc in self.rapResidentTcs(kernel)

    # Suffix worn by the labels of the reuse copy of the compute section. Empty
    # everywhere else, so every other kernel -- and RAP's own fill copy -- keeps the
    # names it had before this feature existed.
    RAP_ITERN_SUFFIX = "_RAPIterN"
    rapLabelSuffix = ""

    @contextmanager
    def rapIterNLabels(self):
      """Suffix every label built in this block, for the reuse copy of the section."""
      self.rapLabelSuffix = self.RAP_ITERN_SUFFIX
      try:
        yield
      finally:
        self.rapLabelSuffix = ""

    def rapLabel(self, name):
      """Disambiguate a label built from a literal across the two emissions.

      Labels from labels.getNameInc are already unique: the counter keeps running
      across both copies. The ones that collide are built from literals, which is
      deliberate -- it is what lets a branch emitted at one site agree with a target
      emitted at another. Emitting the section twice then defines the same label
      twice, which the CFG builder rejects outright.
      """
      return name + self.rapLabelSuffix

    def unrollLoopEndLabelName(self, kernel, loopIdx, nta=0, ntb=0):
      """Name of the unroll loop's end label.

      Built in one place because closeLoop defines it and anything leaving the loop
      early has to name the same thing. Two independent constructions of one label
      name is how the reuse copy's "do not enter LoopL" escape came to point at the
      fill copy's end.
      """
      loopChar = self.states.indexChars[kernel["ProblemType"]["IndicesSummation"][loopIdx]]
      strNta = "" if kernel["AdaptiveGemmNTAB"] == 0 else "_NTA%s"%nta
      strNtb = "" if kernel["AdaptiveGemmNTAB"] == 0 else "_NTB%s"%ntb
      return self.rapLabel(loop_end_label(loopChar, strNta, strNtb))

    def rapGetName(self, name):
      """labels.getName with the reuse copy's suffix applied.

      getName deliberately returns the same string every time so a branch and its
      target agree, which is exactly what collides when the section is emitted
      twice, so the suffix goes on top.
      """
      return self.rapLabel(self.labels.getName(name))

    def rapPersistentLoopEntryLabel(self, kernel):
      """Label the persistent loop branches back to.

      With the compute section peeled, only the very first tile runs the copy that
      fills the resident A registers; every later tile re-enters at the second copy.
      """
      return "RAP_IterN" if kernel["ReuseAcrossPersistent"] else "PersistentLoopStart"

    # Per-tensor emitter state that advances as the compute section is emitted.
    # Cannot go through saveLocalPointers: these keys are created during emission,
    # so at snapshot time (before the first copy) they do not exist yet.
    _RAP_TENSOR_KEYS = ("localReadOffset", "localReadSwapByteOffset", "localWriteSwapByteOffset")

    def _rapTensorParams(self, kernel, tPA, tPB):
      params = [tPA, tPB]
      if kernel["ProblemType"]["MXBlockA"]:
        params.append(tPA["MX"])
      if kernel["ProblemType"]["MXBlockB"]:
        params.append(tPB["MX"])
      return params

    def rapSnapshotEmitterState(self, kernel, tPA, tPB):
      """Capture the emitter state that emitting the compute section once mutates.

      Containers are deep-copied: the section mutates several of them in place
      (freeSgprVarPool, lraTileProperties, the per-iteration local-write skip list),
      so keeping a reference would "restore" an object that had already been
      changed, and the second copy would silently allocate different temporaries.
      """
      states = {}
      for name, value in vars(self.states).items():
        states[name] = deepcopy(value) if isinstance(value, (dict, list, set)) else value
      tensors = [{key: tp[key] for key in self._RAP_TENSOR_KEYS if key in tp}
                 for tp in self._rapTensorParams(kernel, tPA, tPB)]
      # The register pools and the SGPR definition table go along: the section
      # checks registers out and in and undefines SGPRs, so without this the second
      # copy would release what the first already released. This is the same
      # deepcopy-and-swap-back the OptNLL alternative path uses.
      pools = (deepcopy(self.vgprPool), deepcopy(self.sgprPool), deepcopy(self.sgprs))
      return states, tensors, pools

    def rapRestoreEmitterState(self, kernel, tPA, tPB, snapshot):
      states, tensors, pools = snapshot
      for name, value in states.items():
        setattr(self.states, name, value)
      for tp, saved in zip(self._rapTensorParams(kernel, tPA, tPB), tensors):
        for key in self._RAP_TENSOR_KEYS:
          if key in saved:
            tp[key] = saved[key]
          elif key in tp:
            del tp[key]
      savedVgprPool, savedSgprPool, savedSgprs = pools
      # Keep whatever peak the first copy reached; allocation is driven by pool size.
      savedVgprPool.appendPool(self.vgprPool.size())
      savedSgprPool.appendPool(self.sgprPool.size())
      self.vgprPool = savedVgprPool
      self.sgprPool = savedSgprPool
      self.sgprs = savedSgprs

    def rapUnrolledLoopCopies(self, kernel):
      """How many copies of the unroll loop body RAP emits inside the loop shell.

      One per resident k-tile: each must live in a section that is emitted once,
      because the register set it addresses is a codegen-time constant, and under RAP
      the loop shell owns all of them.

      The NGLL and NLL sections used to own the last PrefetchGlobalRead of them, but
      their k-tile indices are absolute (numKTiles-1-remainPgr and numKTiles-1), so
      they only ever fit a K that uses every resident k-tile. Owning the whole range
      here is what lets one kernel serve a range of K. What the drain sections did is
      now done inside the body: not issuing global reads near the end is the
      branchless TDM disable, and not issuing the lookahead local reads is replaced by
      draining them at the exit.
      """
      if not kernel["ReuseAcrossPersistent"]:
        return 1
      return self.rapResidentKTiles(kernel)

    def rapStoreWithheldVgprs(self, kernel):
      """Registers RAP keeps out of the store's hands: the resident operand plus its scales.

      Derived from the same ranges the reclaim sites use, so the guard and the
      reclaim cannot drift apart: whatever of the two blocks is not lent is withheld.
      """
      if not kernel["ReuseAcrossPersistent"]:
        return 0
      ab = self.states.lastValuAB - self.states.a.startVgprValu
      ab -= sum(size for _, size in self.rapReclaimableValuABRanges(kernel))
      mxs = self.states.lastValuMXSAB
      mxs -= sum(size for _, size in self.rapReclaimableValuMXSABRanges(kernel))
      return ab + mxs

    def rapResidentBufferIdx(self, kernel, tc, unwrappedIdx, defaultIdx):
      """Buffer-set index for an access to tc, or None when it leaves the resident block.

      Without RAP the buffer index wraps every LoopIters (`u % numVgprBuffer`),
      because only the PLR window is held. With RAP the whole K extent is held, so
      the index is absolute: the section's own k-tile times LoopIters, plus the
      iteration within it.

      Returning None means "do not emit this access". That happens for local reads,
      which run one iteration ahead of the MFMAs: on the last resident k-tile the
      lookahead addresses the k-tile after the block. That access is the prefetch
      of the *next* tile's resident operand -- exactly the transfer RAP exists to
      remove -- and without the guard the index would wrap onto resident k-tile 0
      and overwrite it.

      An operand that is not resident keeps the wrapping index it is given.
      """
      if tc not in self.rapResidentTcs(kernel):
        return defaultIdx
      if self.rapLookaheadLeavesBlock(kernel, unwrappedIdx):
        return None
      return self.states.rapKTileIdx * kernel["LoopIters"] + unwrappedIdx

    def rapIsLastResidentSection(self, kernel):
      """Is the section being emitted the last one of the resident block?

      Work whose only consumer is the next section is dead here. Two things qualify:
      the local-read address swaps, which select the buffer the next section would
      read from, and the loop counter decrement, whose readers were the next
      section's silencing gate and this section's own early exit -- and the last
      section has no early exit, while after the loop the counter is written before
      it is read again.

      Leaving the addresses unswapped does not leak into the next persistent
      iteration: every tile entry resets them with v_and 0xffff.
      """
      if not kernel["ReuseAcrossPersistent"]:
        return False
      return self.states.rapKTileIdx == self.rapResidentKTiles(kernel) - 1

    def rapTdmPrefetchIsDead(self, kernel):
      """Is this section's TDM prefetch silenced on every path that reaches it?

      The runtime gate in globalReadDo zeroes the descriptor when the loop counter
      has PrefetchGlobalRead or fewer k-tiles left. Section i (1-based) only runs
      when K reaches it, and it sees the counter at ceil(K / DepthU) - (i - 1), so
      it is silenced exactly when i >= ceil(K / DepthU) - PrefetchGlobalRead + 1.
      ceil(K / DepthU) ranges up to the count the kernel holds, so the sections
      silenced for *every* K it serves are the last PrefetchGlobalRead of the block,
      and only those: with 8 resident k-tiles and PGR 2, section 6 is live at
      K = 8 tiles and cannot go.

      For those last sections the descriptor writes and the transfer are dead weight
      rather than a runtime decision, so the load need not be issued at all. This is
      what the NGLL/NLL drain used to achieve by not containing a prefetch.

      Callers must also be in the unroll loop (mode 1). The pre-loop prologue issues
      the first PrefetchGlobalRead transfers and has to keep them, and rapKTileIdx
      does not describe a section there -- it still holds whatever the previous
      section left.
      """
      if not kernel["ReuseAcrossPersistent"] or not kernel["PrefetchGlobalRead"]:
        return False
      return self.states.rapKTileIdx >= \
          self.rapResidentKTiles(kernel) - kernel["PrefetchGlobalRead"]

    def rapLookaheadLeavesBlock(self, kernel, unwrappedIdx):
      """Does this access run past the last resident k-tile?

      Local reads run an iteration ahead of the MFMAs, so on the last section the
      lookahead addresses a k-tile that is not there. For the resident operand
      that would wrap onto resident k-tile 0 and overwrite it, which is why
      rapResidentBufferIdx refuses the access. The other operand and its scales
      cannot wrap -- they are re-read every tile from a PLR window, so their buffer
      index is unaffected -- but the read is still pointless: nothing consumes it,
      because the section it was fetched for does not exist. Skipping it saves the
      LDS traffic and, more importantly, stops handing the exit path loads that are
      still in flight with no consumer.

      Only the section's own position decides this, so the other operand asks the
      same question without going through the resident buffer-index path.
      """
      if not kernel["ReuseAcrossPersistent"]:
        return False
      idx = self.states.rapKTileIdx * kernel["LoopIters"] + unwrappedIdx
      return idx >= self.rapResidentKTiles(kernel) * kernel["LoopIters"]

    def rapResidentValuABRange(self, kernel):
      """[start, end) of the ValuA/B block RAP holds across the persistent loop.

      ValuA and ValuB are allocated contiguously, A first, and the resident one is
      grown to cover the whole K extent. A's block reaches up to ValuB, whatever
      padding sits between; B's reaches up to lastValuAB. None when RAP is off.
      """
      tcs = self.rapResidentTcs(kernel)
      if "A" in tcs:
        return self.states.a.startVgprValu, self.states.b.startVgprValu
      if "B" in tcs:
        return self.states.b.startVgprValu, self.states.lastValuAB
      return None

    def rapResidentValuMXSABRange(self, kernel):
      """[start, end) of the ValuMXSA/B block RAP holds; None when RAP is off.

      MXSA is pinned at the bottom of the register file (s_set_vgpr_msb has no
      field for the WMMA scale operands, so scales must live in v0-v255), so the
      resident MXSA block is the prefix up to its end. MXSB follows MXSA, so a
      resident MXSB sits in the middle of the scale registers.
      """
      tcs = self.rapResidentTcs(kernel)
      if "MXSA" in tcs:
        return 0, self.states.mxsa.startVgprValu + self.states.mxsa.numVgprValu
      if "MXSB" in tcs:
        return self.states.mxsb.startVgprValu, self.states.mxsb.startVgprValu + self.states.mxsb.numVgprValu
      return None

    @staticmethod
    def _rapLendableRanges(start, end, resident):
      """[(start, size)] of [start, end) outside the resident block.

      Without RAP the whole block is lendable. A side that is empty is dropped only
      when the other is not, so a kernel that lent one empty range still does.
      """
      if resident is None:
        return [(start, end - start)]
      ranges = [(start, resident[0] - start), (resident[1], end - resident[1])]
      kept = [r for r in ranges if r[1] > 0]
      return kept if kept else ranges[1:]

    def rapReclaimableValuABRanges(self, kernel):
      """[(start, size)] of the ValuA/B block that may be lent out as scratch.

      Under RAP the resident operand stays live across the whole persistent loop --
      that is the feature -- so only the other one is lendable: [b.startVgprValu,
      lastValuAB) when A is held, [a.startVgprValu, b.startVgprValu) when B is.
      """
      return self._rapLendableRanges(self.states.a.startVgprValu, self.states.lastValuAB,
                                     self.rapResidentValuABRange(kernel))

    def rapReclaimableValuMXSABRanges(self, kernel):
      """[(start, size)] of the ValuMXSA/B block that may be lent out as scratch.

      A resident MXSA leaves the part after it; a resident MXSB leaves the parts on
      both sides of it, which is why this is a list.
      """
      return self._rapLendableRanges(0, self.states.lastValuMXSAB,
                                     self.rapResidentValuMXSABRange(kernel))

    @staticmethod
    def rapPoolRangeEnd(start, size, regionEnd, legacyEnd):
      """End to print for a lent range in the asm comments.

      A range that runs to the end of its block keeps the end its comment always
      printed, so kernels whose lending did not change emit the same text; a range
      that stops short of it -- below a resident B -- prints its own.
      """
      return legacyEnd if start + size == regionEnd else start + size

class PersistentLoop(Component):
    """
    Persistent loop code.
    """
    def __call__(self):
        assert(0)

    def initialize(self, writer, kernel):
        processing = Component.TileProcessingStrategy.find(writer)
        writer.states.currentTileWork = processing.tileWork(kernel)
        return Component.WorkAssignment.find(writer).initialize(writer, kernel, processing)

    def activateReservedOrAcquire(self, writer, kernel, tPA, tPB):
        processing = Component.TileProcessingStrategy.find(writer)
        return Component.WorkAssignment.find(writer).activateReservedOrAcquire(writer, kernel, processing, tPA, tPB)

    def compute(self, writer, kernel, tensorParametersA, tensorParametersB, module, expand, tPM):
        if kernel["ReuseAcrossPersistent"]:
          # The resident operand, and the tile coordinate it depends on besides the
          # batch: A the M-tile, B the N-tile.
          op = writer.rapResidentTcs(kernel)[0]
          coord = "M" if op == "A" else "N"
          residentTile = writer.rapResidentTileSgpr(kernel)
          assignment = Component.WorkAssignment.find(writer)
          def peek(dstBatch, dstTile):
            if op == "A":
              return assignment.peekTileBatch(writer, kernel, dstBatch, dstMTileSgpr=dstTile)
            return assignment.peekTileBatch(writer, kernel, dstBatch, dstNTileSgpr=dstTile)
          # Peel the compute section in two: the first tile runs a copy that fills the
          # resident registers, every later tile re-enters at the second copy and
          # reuses them. Only the compute half is duplicated -- the store is the bulk
          # of the kernel and stays shared, which keeps the instruction cache footprint
          # roughly unchanged.
          # Record which operand the fill below loads. Read here, at the loop head,
          # because tile activation advances the cursor past this tile and PAP goes on
          # to overwrite WorkGroup* with the next tile's, so neither survives the section.
          module.add(peek("RAPResidentBatch", residentTile))
          snapshot = writer.rapSnapshotEmitterState(kernel, tensorParametersA, tensorParametersB)
          writer.states.rapDeferSgprUndef = True
          pack = writer._persistentComputeSection(kernel, tensorParametersA, tensorParametersB, module, expand, tPM)

          storeJoin = Label("RAP_StoreJoin", "")
          # Conditional, not s_branch: the CFG builder gives an unconditional branch no
          # fall-through edge, so iterN would have no predecessor, the backend would
          # skip it, and it would come out with no waitcnts and no barriers at all --
          # which a functional simulator still reports as PASSED.
          cursor = Component.TileProcessingStrategy.find(writer).staticPartition().cursor
          module.add(SCmpEQU32(src0=sgpr(cursor), src1=sgpr(cursor),
                               comment="RAP: always true; keeps a CFG edge into iterN"))
          module.add(SCBranchSCC1(labelName=storeJoin.getLabelName(),
                                  comment="RAP: first tile skips the reuse copy"))
          module.add(Label("RAP_IterN", ""))
          # A is indexed by M and by the batch, B by N and the batch, so the resident
          # copy only serves tiles sharing both with the one it was filled from. This
          # copy has no loads of the resident operand to supply any other, so send a
          # tile that changed either through the fill copy instead -- it pays one
          # tile's worth of reloads and leaves the operand resident for the tiles
          # after it. Ahead of everything else in the section: the cursor
          # still names this tile and nothing has claimed WorkGroup* for it, so the
          # loop head can take it from the top.
          #
          # Two compares each branching to the same target, rather than one combined
          # condition: the combining would itself write SCC, and there is nothing to
          # gain from it here -- the second compare is only reached when the first
          # found a match, which is the common case in either arrangement.
          with writer.allocTmpSgpr(2, tag="RAPTileGuard") as sGuard:
            sBatch, sTile = sGuard.idx, sGuard.idx + 1
            module.add(peek(sBatch, sTile))
            module.add(SCmpEQU32(src0=sgpr(sBatch), src1=sgpr("RAPResidentBatch"),
                                 comment="RAP: is the resident %s this tile's batch?" % op))
            module.add(writer.longBranchScc0(Label("PersistentLoopStart", ""), posNeg=-1,
                                           comment="RAP: batch changed, refill %s" % op))
            module.add(SCmpEQU32(src0=sgpr(sTile), src1=sgpr(residentTile),
                                 comment="RAP: is the resident %s this tile's %s-tile?" % (op, coord)))
            module.add(writer.longBranchScc0(Label("PersistentLoopStart", ""), posNeg=-1,
                                           comment="RAP: %s-tile changed, refill %s" % (coord, op)))
          module.add(self.reinitWaveIdx(writer, kernel))
          writer.rapRestoreEmitterState(kernel, tensorParametersA, tensorParametersB, snapshot)
          # From here on the resident operand and its scales come from the resident
          # registers, so the reuse copy issues neither their LDS reads nor their
          # global transfers. numReadsPerIter* feeds the analytically computed
          # s_wait_dscnt immediate and the scheduler's latency budget, so it has to
          # shrink with them.
          writer.states.rapDropResidentLoads = True
          for tc in writer.rapResidentTcs(kernel):
            setattr(writer.states, "numReadsPerIter%s" % tc, 0)
          with writer.rapIterNLabels():
            pack = writer._persistentComputeSection(kernel, tensorParametersA, tensorParametersB, module, expand, tPM)
          module.add(storeJoin)
          # Drain the local reads a small-K exit left in flight, before the store
          # reuses their registers.
          #
          # A section reads one k-tile ahead. When K does not fill the block, the
          # section that takes the early exit has already issued that lookahead for a
          # successor this K never runs, so those ds_reads are still outstanding with
          # nothing to consume them. The store then borrows the value registers as
          # scratch -- the MX scale blocks sit at the bottom of the register file, so
          # computeStoreVgprs writes v36/v37 while a pending read of ValuMXSB targets
          # v34-v37 -- and a read landing late puts LDS data over the wave offset the
          # store is about to compute with. It is a write-after-write, so a functional
          # simulator retires the read at issue, always sees the VALU win, and cannot
          # fail on it.
          #
          # Here rather than at the loop exit for two reasons. This is where every path
          # into the store converges, so one wait covers both copies and every K. And
          # it is late: the tile-mapping and store setup run in between, so the reads
          # have long landed and the wait is normally already satisfied. Only the
          # exit that skips the PAP block -- a workgroup's last tile -- actually needs
          # it; the PAP block drains before its own LDS writes.
          module.add(SWaitCnt(dscnt=0,
                              comment="RAP: drain a small-K exit's unconsumed local reads"))
        else:
          pack = writer._persistentComputeSection(kernel, tensorParametersA, tensorParametersB, module, expand, tPM)

        return pack

    def prefetch(self, writer, kernel, tPA, tPB, *, subtile=False, preloopGrModule=None, skipBarrier=False,
                 issueAfterSync=None):
        """The PAP block. issueAfterSync, (bank PAP writes, bank the NLL reads) from
        KernelWriter._papIssueAfterNllSyncTokens, holds the group back until one barrier
        naming both banks (deferredIssue); None issues in place."""
        module = Module("prefetchAcrossPersistentSubtile" if subtile else "prefetchAcrossPersistent")
        if not writer.isPrefetchAcrossPersistentEnabled(kernel):
            return module
        if subtile and (not kernel.get("UseSubtileImpl") or tPA is None or tPB is None):
            return module
        processing = Component.TileProcessingStrategy.find(writer)
        assignment = Component.WorkAssignment.find(writer)
        skip = Label(writer.labels.getNameInc("PersistentSkipSubtilePrefetch" if subtile else "PersistentSkipPrefetch"), "")
        fromRecord = not subtile and writer.papNgllDecodeUnsupportedReason(kernel) is None
        module.add(processing.prefetchEligibility(writer, kernel, skip))
        module.add(assignment.reserveNext(writer, kernel, skip))
        if not fromRecord:
            # The record-driven issue runs only in the NLL, after the head cleared the state.
            module.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=0, comment="Next assignment data already issued?"))
            module.add(SCBranchSCC1(labelName=skip.getLabelName(), comment="Do not prefetch a reservation twice"))
        splitClusterHandoff = self.papSplitsClusterHandoff(writer, kernel, subtile, issueAfterSync)
        if splitClusterHandoff:
            # Release the bank now; the acquire goes in front of the issue, so the
            # peers' arrivals overlap the next-tile setup. With the last-trip issue
            # the block issues nothing and keeps both.
            module.add(assignment.persistentClusterPrefetchRelease(writer, kernel))
        elif persistentSpatialCluster(kernel):
            module.add(assignment.persistentClusterPrefetchHandoff(writer, kernel))
        elif not skipBarrier:
            module.add(SBarrier(comment="Subtile PAP: sync before next-tile prefetch" if subtile else "PAP: sync before next-tile prefetch"))
        if splitClusterHandoff:
            assert writer.states.papDeferredIssue is None, "nested PAP hold-back"
            writer.states.papDeferredIssue = Module("PAP issue after the cluster acquire")

            def acquireAndIssue():
                issue = writer.states.papDeferredIssue
                assert writer._countTensorLoads(issue) > 0 or writer.states.papIssueInLastTrip, \
                    "PAP cluster acquire: no tensor load held back"
                assert not writer.papZeroIterGuard(kernel), \
                    "PAP cluster acquire: a K range's zero-iteration latch has no consumer here"
                handoff = Module("PAP cluster acquire and issue")
                handoff.add(assignment.persistentClusterPrefetchAcquire(writer, kernel))
                handoff.add(issue)
                return handoff
            try:
                module.add(self.prefetchBody(writer, kernel, tPA, tPB, subtile, fromRecord, preloopGrModule,
                                             issueBeforeRestore=acquireAndIssue))
            finally:
                writer.states.papDeferredIssue = None
            module.add(self.papLastTripIssue(writer, kernel, tPA, tPB))
            module.add(skip)
            return module
        assert issueAfterSync is None or not subtile, "subtile PAP has no TDM group to hold back"
        # The last-trip issue only applies to DataParallel spatial clusters, which split the handoff.
        assert not writer.states.papIssueInLastTrip, "PAP last-trip issue without the split cluster handoff"
        if issueAfterSync is None:
            module.add(self.prefetchBody(writer, kernel, tPA, tPB, subtile, fromRecord, preloopGrModule))
            module.add(skip)
            return module
        # Set up here, issue after the NLL's barrier (_papIssueAfterNllSyncTokens).
        assert writer.states.papDeferredIssue is None, "nested PAP hold-back"
        writer.states.papDeferredIssue = Module("PAP issue after NLL sync")
        try:
            module.add(self.prefetchBody(writer, kernel, tPA, tPB, subtile, fromRecord, preloopGrModule, saveBank=False))
            issue = writer.states.papDeferredIssue
        finally:
            writer.states.papDeferredIssue = None
        # setupPrefetchAcrossPersistentLoads latched the zero-iteration skip exactly when this holds.
        module.add(self.deferredIssue(writer, kernel, issueAfterSync, issue, writer.papZeroIterGuard(kernel), skip))
        return module

    @staticmethod
    def papLastTripIssue(writer, kernel, tPA, tPB):
        """After the bank is recorded: undo the last trip's advance so its loads are PAP's."""
        if not writer.states.papIssueInLastTrip:
            return Module("PAP issues its own loads")
        return writer.papUndoLastTripAdvance(kernel, tPA, tPB)

    @staticmethod
    def papSplitsClusterHandoff(writer, kernel, subtile, issueAfterSync=None):
        """Whether PAP splits its multicast handoff into a release before the
        next-tile setup and an acquire right before the issue.

        Only the HalfPLR block takes the split: its setup runs serially inside the
        main loop. The NLL path keeps its combined handoff (layer C's placement),
        and a StreamK cluster has its own handoff barrier.
        """
        if subtile or not kernel["_HalfPLR"]:
            return False
        if not persistentSpatialCluster(kernel) or isStreamKSpatialCluster(kernel):
            return False
        # A load held back for the NLL's barrier has its own sync (papIssueSync).
        return issueAfterSync is None

    def prefetchBody(self, writer, kernel, tPA, tPB, subtile, fromRecord, preloopGrModule, saveBank=True,
                     issueBeforeRestore=None):
        """Next-tile setup and first PGR group issue (or hold-back), without the skip label.

        issueBeforeRestore() returns the held-back issue, emitted while the next tile's
        identity is still in place: before a borrowing issue restores the current tile's.
        A stashed member's issue rewrites its set's rows left from WorkGroup0/1
        (_tdmStashedIssue), so after the restore it would get the current tile's bounds.
        """
        if fromRecord:
            body = self.prefetchFromRecord(writer, kernel, tPA, tPB, saveBank=saveBank)
            if issueBeforeRestore is None:
                return body
            module = Module("PAP issue from the record")
            module.add(body)
            module.add(issueBeforeRestore())
            return module
        module = Module("PAP next-tile setup and issue")
        processing = Component.TileProcessingStrategy.find(writer)
        with writer.allocPapTileIdentity(kernel, subtile=subtile) as previous:
            module.add(writer.papCheckpointCurrentTileIdentity(kernel, previous, subtile=subtile))
            module.add(processing.prefetchAcrossPersistentSetupNextTile(writer, kernel, tPA, tPB, skipLroReset=True))
            rapOuter = writer.states.rapInPapNextTilePrefetch
            writer.states.rapInPapNextTilePrefetch = kernel["ReuseAcrossPersistent"]
            try:
                if subtile:
                    module.add(writer.setupPrefetchAcrossPersistentSubtileLoads(kernel, tPA, tPB, preloopGrModule))
                else:
                    module.add(self.prefetchClassicLoads(writer, kernel, tPA, tPB, saveBank=saveBank))
            finally:
                writer.states.rapInPapNextTilePrefetch = rapOuter
            if issueBeforeRestore is not None:
                module.add(issueBeforeRestore())
            module.add(writer.papRestoreCurrentTileIdentity(kernel, previous, subtile=subtile))
        return module

    def deferredIssue(self, writer, kernel, tokens, issue, zeroIterGuard, skip):
        """The held-back PAP group behind its barrier, then the skip path's own barrier."""
        module = Module("PAP issue after NLL sync")
        assert writer._countTensorLoads(issue) > 0, "PAP issue after NLL sync: no tensor load held back"
        module.add(writer.papIssueSync(kernel, tokens, "PAP issue"))
        if zeroIterGuard:
            # The StreamK zero-iteration skip latched by setupPrefetchAcrossPersistentLoads:
            # the next range runs no full DepthU iteration, so its full-DepthU TDM
            # read could run past the end of A/B.
            skipIssue = Label(writer.labels.getNameInc("PapSkipZeroIterIssue"), "")
            module.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=PAP_ZERO_ITER_SKIP_BIT,
                                   comment="PAP: next K range has no full DepthU iteration?"))
            module.add(SCBranchSCC1(labelName=skipIssue.getLabelName(),
                                    comment="PAP: skip loads past the next range's K extent"))
            module.add(issue)
            module.add(skipIssue)
            module.add(SAndB32(dst=sgpr("PersistentPrefetchState"), src0=sgpr("PersistentPrefetchState"),
                               src1=hex(~PAP_ZERO_ITER_SKIP_MASK & 0xffffffff),
                               comment="PAP: clear the zero-iteration skip bit"))
        else:
            module.add(issue)
        module.add(writer.papTdmSaveLdsBank(kernel))
        # A skipped prefetch still needs the NLL's barrier.
        # The token planner walks this block in layout order, so past afterSync it
        # carries the skip path's state (both banks standby after its barrier), not
        # the issue path's (the PAP bank being written). Sound because the rest of
        # the NLL reads only the other bank, and the next tile's loop entry plans
        # its own waits on the PAP bank; emitting the skip block first would carry
        # the issue path's state but change the layout of every deferred kernel.
        # test_PapIssuePlacement pins it.
        afterSync = Label(writer.labels.getNameInc("PapAfterIssueSync"), "")
        module.add(SBranch(labelName=afterSync.getLabelName(), comment="PAP issued after its sync"))
        module.add(skip)
        module.add(writer.papIssueSync(kernel, tokens, "PAP skipped"))
        module.add(afterSync)
        return module

    def prefetchFromRecord(self, writer, kernel, tPA, tPB, saveBank=True):
        """Issue the next tile's first PGR group from the record.

        The NGLL leaf normally decoded the tile already (bit 2); on the path that
        bypasses the NGLL the same decode runs here, still into the record. The
        descriptor refresh, the next loop count and the issue read the record, so
        the current tile's identity and loop counters are never borrowed.
        """
        module = Module("Persistent PAP issue from the record")
        if writer.states.papDecodeLeafEmitted:
            ready = Label(writer.labels.getNameInc("PapRecordReady"), "")
            module.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=PAP_RECORD_READY_BIT,
                                   comment="NGLL decoded the next tile?"))
            module.add(SCBranchSCC1(labelName=ready.getLabelName(), comment="record ready"))
            module.add(writer.papDecodeSerial(kernel))
            module.add(ready)
        else:
            module.add(writer.papDecodeSerial(kernel))
        processing = Component.TileProcessingStrategy.find(writer)
        with writer.papTileRegisters(kernel):
            module.add(writer.papTdmUpdateDescriptor(kernel, tPA, tPB))
            if kernel["ProblemType"]["MXBlockA"] and kernel["ProblemType"]["MXBlockB"]:
                module.add(writer.papTdmUpdateDescriptor(kernel, tPA["MX"], tPB["MX"]))
            if not writer.papZeroIterGuard(kernel):
                # Only the zero-iteration skip of a K range reads the next loop count
                # (the loop counter still holds the current tile's).
                module.add(writer.setupPrefetchAcrossPersistentLoads(kernel, tPA, tPB, isOptNLL=True))
            else:
                with writer.allocTmpSgpr(1, tag="PAP next loop count") as count, \
                     writer.allocTmpSgpr(3, tag="PAP next loop count scratch") as scratch:
                    module.add(processing.calculateLoopNumIter(writer, kernel, count.idx, writer.states.unrollIdx, scratch))
                    module.add(writer.setupPrefetchAcrossPersistentLoads(kernel, tPA, tPB, isOptNLL=True,
                                                                         nextLoopCounter=count.idx))
        if saveBank:
            module.add(writer.papTdmSaveLdsBank(kernel))
        return module

    def prefetchClassicLoads(self, writer, kernel, tPA, tPB, saveBank=True):
        module = Module("Persistent classic PAP load handoff")
        if kernel["enableTDMA"] and kernel["enableTDMB"]:
            module.add(writer.papTdmUpdateDescriptor(kernel, tPA, tPB))
            if kernel["ProblemType"]["MXBlockA"] and kernel["ProblemType"]["MXBlockB"]:
                module.add(writer.papTdmUpdateDescriptor(kernel, tPA["MX"], tPB["MX"]))
        loopCounterName = writer.loopCounterName(kernel, writer.states.unrollIdx)
        snapshotLoopCounter = kernel["_HalfPLR"] or writer.states.currentTileWork.k_start is not None
        if snapshotLoopCounter:
            previous = writer.vgprPool.checkOutAligned(2, 1, "PAP loop counters")
            module.add(VMovB32(dst=vgpr(previous), src=sgpr(loopCounterName), comment="checkpoint LoopCounter for PAP restore"))
            module.add(VMovB32(dst=vgpr(previous + 1), src=sgpr("OrigLoopCounter"), comment="checkpoint OrigLoopCounter for PAP restore"))
        module.add(writer.calculateLoopNumIter(kernel, tPA, tPB, writer.states.unrollIdx))
        module.add(writer.setupPrefetchAcrossPersistentLoads(kernel, tPA, tPB, isOptNLL=True))
        if snapshotLoopCounter:
            module.add(VReadfirstlaneB32(dst=sgpr(loopCounterName), src=vgpr(previous), comment="restore LoopCounter after PAP"))
            module.add(VReadfirstlaneB32(dst=sgpr("OrigLoopCounter"), src=vgpr(previous + 1), comment="restore OrigLoopCounter after PAP"))
            writer.vgprPool.checkIn(previous)
        if saveBank and kernel["enableTDMA"] and kernel["enableTDMB"]:
            module.add(writer.papTdmSaveLdsBank(kernel))
        return module

    @abc.abstractmethod
    def openPersistentLoop(self, writer, kernel):
        pass

    @abc.abstractmethod
    def recalcLocalWriteAddresses(self, writer, kernel, tc):
        pass

    @abc.abstractmethod
    def recalcLocalReadAddressesAB(self, writer, kernel):
        pass

    @abc.abstractmethod
    def closePersistentLoop(self, writer, kernel):
        pass

class PersistentLoopOff(PersistentLoop):
    kernel = {"TileProcessingStrategy": "None"}

    def initialize(self, writer, kernel):
        return Module("Ordinary kernel initialization")

    def activateReservedOrAcquire(self, writer, kernel, tPA, tPB):
        return Module("Ordinary workgroup activation")

    def openPersistentLoop(self, writer, kernel):
        module = Module("PersistentLoop Off openPersistentLoop")
        return module

    def recalcLocalWriteAddresses(self, writer, kernel, tc):
        module = Module("PersistentLoop Off recalcLocalWriteAddresses")
        return module

    def recalcLocalReadAddressesAB(self, writer, kernel):
        module = Module("PersistentLoop Off recalcLocalReadAddressesAB")
        return module

    def closePersistentLoop(self, writer, kernel):
        module = Module("PersistentLoop Off closePersistentLoop")
        return module

class PersistentLoopOn(PersistentLoop):
    # Shared persistent-loop boundaries

    @classmethod
    def matches(cls, writer, debug=False):
        return isPersistent(writer.states.kernel)

    def openPersistentLoop(self, writer, kernel):
        module = Module("PersistentLoop On openPersistentLoop")

        # Label start of persistent loop
        module.addComment2("Persistent Loop Start")
        persistentLabel = Label(label="PersistentLoopStart", comment="")
        module.add(persistentLabel)

        module.add(self.reinitWaveIdx(writer, kernel))

        # TODO remove?
        # kStr += inst("s_add_u32", sgpr("PersistentLoopIter"), sgpr("PersistentLoopIter"), hex(1), "Inc PersistentLoop Iter")     # Back-up: not needed now
        #kStr += str(Code.WaitCnt(self.version, 0,0,"wait for outstanding stores"))
        return module

    def reinitWaveIdx(self, writer, kernel):
        """Re-init sgprWaveIdx, which every persistent iteration needs afresh.

        TDM init reads s[sgprWaveIdx], but the same sgpr is later UNDEFed and
        reused as a temp, so on the second iteration the value would be stale.
        Emitted at whichever label the persistent loop actually branches back to,
        which under ReuseAcrossPersistent is the peeled iterN entry rather than
        the loop head.
        """
        module = Module("PersistentLoop On reinitWaveIdx")
        if kernel["enableTDMA"] or kernel["enableTDMB"]:
            wavelen = kernel["WavefrontSize"]
            with writer.allocTmpSgpr(1, tag="PersistentLoopOn_openPersistentLoop_tmpSgprRes") as tmpSgprRes:
                module.add(VReadfirstlaneB32(sgpr(tmpSgprRes.idx), vgpr("Serial"), "first tId"))
                module.add(SLShiftRightB32(sgpr("WaveIdx"), ceil(log2(wavelen)), sgpr(tmpSgprRes.idx),
                                           "re-init WaveIdx for persistent loop iteration"))
        return module

    def recalcLocalWriteAddresses(self, writer, kernel, tc):
        module = Module("PersistentLoop On recalcLocalWriteAddresses")

        if getattr(writer, "oriLwa%s" % tc) is None:
            setattr(writer, "oriLwa%s" % tc, writer.vgprPool.checkOut(1, "OriLocalWriteddr%s" % tc))
            module.add(VMovB32(dst=vgpr(getattr(writer, "oriLwa%s" % tc)), src=vgpr("LocalWriteAddr%s" % tc), comment="back up LWA for persistent kernel + wider local read"))

        return module

    def recalcLocalReadAddressesAB(self, writer, kernel):
        # Tile activation rebuilds local-read addresses. Backend tail handling
        # owns any temporary pointer save/restore inside a tile.
        return Module("PersistentLoop On recalcLocalReadAddressesAB")

    def closePersistentLoop(self, writer, kernel):
        module = Module("PersistentLoop closePersistentLoop")
        module.add(Label("PersistentLoopClose", ""))
        assignment = Component.WorkAssignment.find(writer)
        if kernel.get("DebugPersistentKernelLoopForever", False):
            module.add(assignment.persistentTileHandoff(writer, kernel))
            with writer.allocTmpSgpr(3, tag="PersistentLoop_close") as tmp:
                module.add(SLongBranchNegative(Label("PersistentLoopStart", ""), tmp))
        else:
            module.add(assignment.closeLoop(writer, kernel))
        return module
