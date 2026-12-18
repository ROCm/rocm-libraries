# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Instruction scheduler for subtile-based mainloop.

Interleaves non-MFMA instructions between MFMAs using a slot-based placer
with pluggable scheduling rules.
"""

import math
from typing import List, Tuple, Optional
from rocisa.code import Module, TextBlock
from rocisa.instruction import (
    MFMAInstruction, MXMFMAInstruction, SMemLoadInstruction,
)
from .InstructionPredicates import (
    _MAX_LGKM_WAIT, _dsReadDstAddr, _incrementsLgkm, _isBarrier, _isBufferLoad, _isDsRead,
    _isDtlLoad, _isFullLgkmDrain, _isM0Update, _isPartialLgkmWait, _isScalarAlu, _isVALU,
    _isWaitCnt, _isWaitGr, _mayReorder, _operandsVisible, _readsScc, _vgprIndices, _writesScc,
)


class _SlotPlacer:
    """Generic slot placement engine for interleaving instructions between MFMAs.

    The legacy schedule has 2 placement slots between adjacent MFMAs.
    MXFP8 partition prefetch uses five, one instruction each.
    Rules are injected via callbacks:
      - validators: (placer, pos, inst) -> bool — reject invalid slots
      - preferences: (placer, pos, inst) -> bool — like validators, but
        dropped when no slot satisfies them
      - adjusters:  (placer, limit, inst) -> limit — shift search start
      - reverseAdjusters: like adjusters, for a reverse walk
      - onPlace:    (placer, pos, inst) -> None — update rule state after placement
    """

    def __init__(self, intervals: int, numModules: int,
                 pathOrders: List[List[int]],
                 validators=None, adjusters=None, onPlace=None,
                 reverseAdjusters=None,
                 slotsPerInterval: int = 2,
                 maxPerSlot: int = 2,
                 dataDsReadCap: Optional[Tuple[int, int]] = None,
                 maxInstructionsPerInterval: Optional[int] = None,
                 preferences=None):
        self.slotsPerInterval = slotsPerInterval
        self.maxPerSlot = maxPerSlot
        self.dataDsReadCap = dataDsReadCap
        self.maxInstructionsPerInterval = maxInstructionsPerInterval
        self.totalSlots = intervals * slotsPerInterval
        self._n = numModules
        self._prevInPath: List[int] = [-1] * numModules
        self._nextInPath: List[int] = [-1] * numModules
        for order in pathOrders:
            for a, b in zip(order, order[1:]):
                self._prevInPath[b] = a
                self._nextInPath[a] = b
        self._validators = validators or []
        self._preferences = preferences or []
        self._adjusters = adjusters or []
        self._reverseAdjusters = reverseAdjusters or []
        # Set by placePath for the path being walked (see there).
        self.pathOrderOnly = False
        self._onPlace = onPlace
        self.denseToFit = False
        # (first, last) slot every search and forced placement stays within.
        self.window: Optional[Tuple[int, int]] = None

        self._placed: List[List[Tuple[int, object]]] = [[] for _ in range(self.totalSlots)]
        self._firstPos: List[Optional[int]] = [None] * numModules
        self._lastPos: List[Optional[int]] = [None] * numModules
        self.leftovers: List[Tuple[int, object]] = []

    # ── Placement ──

    def _canPlace(self, pos: int, inst) -> bool:
        if pos < 0 or pos >= self.totalSlots or len(self._placed[pos]) >= self.maxPerSlot:
            return False
        return all(v(self, pos, inst) for v in self._validators)

    def _prefers(self, pos: int, inst) -> bool:
        return all(p(self, pos, inst) for p in self._preferences)

    def _intervalHasDtlLoad(self, pos: int) -> bool:
        begin = (pos // self.slotsPerInterval) * self.slotsPerInterval
        end = min(self.totalSlots, begin + self.slotsPerInterval)
        return any(
            _isDtlLoad(item[1])
            for slot in range(begin, end)
            for item in self._placed[slot]
        )

    def adjustLimit(self, limit: int, inst, reverse: bool = False) -> int:
        for adj in (self._reverseAdjusters if reverse else self._adjusters):
            limit = adj(self, limit, inst)
        return limit

    def bounds(self, mid: int) -> Tuple[int, int]:
        if self.pathOrderOnly:
            return 0, self.totalSlots - 1
        lo = 0
        pred = self._prevInPath[mid]
        if 0 <= pred < self._n and self._lastPos[pred] is not None:
            lo = self._lastPos[pred] + 1
        hi = self.totalSlots - 1
        succ = self._nextInPath[mid]
        if 0 <= succ < self._n and self._firstPos[succ] is not None:
            hi = self._firstPos[succ] - 1
        if self.window is not None:
            lo = max(lo, self.window[0])
            hi = min(hi, self.window[1])
        return lo, hi

    def findSlot(self, mid: int, inst, limit: int, reverse: bool = False) -> Optional[int]:
        lo, hi = self.bounds(mid)
        if reverse:
            hi = min(hi, limit)
        else:
            lo = max(lo, limit)
        if hi < lo:
            return None
        order = range(hi, lo - 1, -1) if reverse else range(lo, hi + 1)
        if self._preferences:
            for pos in order:
                if self._canPlace(pos, inst) and self._prefers(pos, inst):
                    return pos
        for pos in order:
            if self._canPlace(pos, inst):
                return pos
        return None

    def _forceSlot(self, mid: int, limit: int, reverse: bool) -> int:
        """Find the closest valid slot respecting dependencies, allowing >2 items per slot."""
        lo, hi = self.bounds(mid)
        if reverse:
            hi = min(hi, limit)
            lo = max(lo, 0)
            if hi < lo:
                hi = lo
            return hi
        else:
            lo = max(lo, limit)
            hi = min(hi, self.totalSlots - 1)
            if lo > hi:
                lo = hi
            return lo

    def place(self, pos: int, item: Tuple[int, object], reverse: bool = False):
        mid = item[0]
        if reverse:
            self._placed[pos].insert(0, item)
        else:
            self._placed[pos].append(item)
        if self._firstPos[mid] is None or pos < self._firstPos[mid]:
            self._firstPos[mid] = pos
        if self._lastPos[mid] is None or pos > self._lastPos[mid]:
            self._lastPos[mid] = pos
        if self._onPlace:
            self._onPlace(self, pos, item[1])

    def _placeAtomicDtlPair(self, setupItem, loadItem, limit: int) -> Optional[int]:
        """Keep a final m0 setup and its direct-to-LDS load in one MFMA interval."""
        setupMid, setupInst = setupItem
        loadMid, loadInst = loadItem
        setupLo, setupHi = self.bounds(setupMid)
        loadLo, loadHi = self.bounds(loadMid)
        step = self.slotsPerInterval
        first = max(limit, setupLo)
        for preferred in ((True, False) if self._preferences else (False,)):
            for setupPos in range(first, setupHi + 1):
                intervalEnd = min(
                    self.totalSlots - 1,
                    (setupPos // step + 1) * step - 1)
                if not self._canPlace(setupPos, setupInst) or (
                        preferred and not self._prefers(setupPos, setupInst)):
                    continue
                for loadPos in range(max(setupPos, loadLo), min(intervalEnd, loadHi) + 1):
                    if loadPos == setupPos and (
                            self.maxPerSlot <= 1 or self._placed[setupPos]):
                        continue
                    if not self._canPlace(loadPos, loadInst) or (
                            preferred and not self._prefers(loadPos, loadInst)):
                        continue
                    self.place(setupPos, setupItem)
                    self.place(loadPos, loadItem)
                    return loadPos
        # The interval rule can reject sharing a slot pair. Still keep the
        # request together: the load must not cross an MFMA away from its m0.
        firstInterval = max(0, first // step)
        lastInterval = (self.totalSlots - 1) // step
        for interval in range(firstInterval, lastInterval + 1):
            intervalBegin = interval * step
            intervalEnd = min(self.totalSlots - 1, intervalBegin + step - 1)
            setupPos = max(first, intervalBegin)
            loadPos = max(setupPos, loadLo)
            if self.maxPerSlot <= 1 and loadPos <= setupPos:
                loadPos = setupPos + 1
            if (setupPos <= min(setupHi, intervalEnd)
                    and loadPos <= min(loadHi, intervalEnd)):
                self.place(setupPos, setupItem)
                self.place(loadPos, loadItem)
                return loadPos
        return None

    def _forceAtomicDtlPair(self, setupItem, loadItem, limit: int) -> int:
        """Keep one m0/load pair together after interval capacity is exhausted.

        The load stays in the same MFMA interval as its m0. limit is
        already past every earlier m0, so this cannot move the setup ahead
        of a previous direct-to-LDS request.
        """
        setupMid, _setupInst = setupItem
        loadMid, _loadInst = loadItem
        setupLo, setupHi = self.bounds(setupMid)
        _loadLo, loadHi = self.bounds(loadMid)
        setupPos = min(max(limit, setupLo), setupHi, self.totalSlots - 1)
        intervalEnd = min(
            self.totalSlots - 1,
            (setupPos // self.slotsPerInterval + 1)
            * self.slotsPerInterval - 1,
        )
        loadPos = min(intervalEnd, max(setupPos, loadHi))
        if self.maxPerSlot <= 1 and loadPos <= setupPos:
            loadPos = min(intervalEnd, setupPos + 1)
        if loadPos <= setupPos or loadPos >= self.totalSlots:
            self.place(setupPos, setupItem)
            self.place(setupPos, loadItem)
            return setupPos
        self.place(setupPos, setupItem)
        self.place(loadPos, loadItem)
        return loadPos

    def placePath(self, pathInsts: List[Tuple[int, object]], reverse: bool = False,
                  multiDU: bool = False, startLimit: Optional[int] = None,
                  atomicDtl: bool = False, keepPairs: bool = False,
                  pathOrderOnly: bool = False):
        """Place a sequence of (moduleId, instruction) items into slots.

        Walks pathInsts in order, applying adjusters (forward only) and
        finding valid slots. When no empty slot is found, force-places at
        the closest valid position respecting dependencies (allowing >2
        items per slot).

        When multiDU is True, wait_gr immediately followed by barrier is
        placed as an atomic pair in the same slot so other paths cannot
        insert m0 setup between them.

        startLimit and atomicDtl select the dual-period half-disjoint phase
        placer.  The rest apply to a reverse walk: keepPairs keeps each m0 or
        SCC pair (_mustStayTogether) in one slot, and pathOrderOnly makes the
        walk's own ordering the only constraint, for a path interleaved across
        its modules.
        """
        assert reverse or not (keepPairs or pathOrderOnly)
        self.pathOrderOnly = pathOrderOnly
        try:
            self._walkPath(pathInsts, reverse, multiDU, startLimit, atomicDtl, keepPairs)
        finally:
            self.pathOrderOnly = False

    def _walkPath(self, pathInsts, reverse, multiDU, startLimit, atomicDtl, keepPairs):
        phase = startLimit is not None or atomicDtl
        limit = (self.totalSlots - 1) if reverse else 0
        if phase and not reverse and not multiDU:
            limit = 0 if startLimit is None else startLimit
            idx = 0
            while idx < len(pathInsts):
                item = pathInsts[idx]
                mid, inst = item
                if (atomicDtl and idx + 1 < len(pathInsts)
                        and _isM0Update(inst)
                        and _isDtlLoad(pathInsts[idx + 1][1])):
                    pairEnd = self._placeAtomicDtlPair(
                        item, pathInsts[idx + 1], limit)
                    if pairEnd is None:
                        pairEnd = self._forceAtomicDtlPair(
                            item, pathInsts[idx + 1], limit)
                    if pairEnd is not None:
                        limit = pairEnd + 1
                        idx += 2
                        continue
                limit = self.adjustLimit(limit, inst)
                pos = self.findSlot(mid, inst, limit, reverse=False)
                if pos is None:
                    pos = self._forceSlot(mid, limit, False)
                self.place(pos, item, reverse=False)
                limit = pos + 1
                idx += 1
            return
        if not multiDU:
            idx = 0
            while idx < len(pathInsts):
                item = pathInsts[idx]
                mid, inst = item
                limit = self.adjustLimit(limit, inst, reverse)
                pos = self.findSlot(mid, inst, limit, reverse=reverse)
                if pos is None:
                    pos = self._forceSlot(mid, limit, reverse)
                # m0 and SCC are shared by every path: a pair that passes one
                # (_mustStayTogether) goes in one slot, where another path's
                # instruction cannot land between them.  The reverse walk
                # meets the consumer first and places at the slot's front,
                # which keeps the pair in issue order.
                producer = pathInsts[idx + 1][1] if idx + 1 < len(pathInsts) else None
                pair = keepPairs and producer is not None and _mustStayTogether(producer, inst)
                self.place(pos, item, reverse=reverse)
                if pair:
                    self.place(pos, pathInsts[idx + 1], reverse=reverse)
                limit = (pos - 1) if reverse else (pos + 1)
                idx += 2 if pair else 1
            return

        idx = 0
        while idx < len(pathInsts):
            item = pathInsts[idx]
            mid, inst = item
            if (not reverse and idx + 1 < len(pathInsts)
                    and _isWaitGr(inst) and _isBarrier(pathInsts[idx + 1][1])):
                if not reverse:
                    limit = self.adjustLimit(limit, inst)
                pos = self.findSlot(mid, inst, limit, reverse=reverse)
                if pos is None:
                    pos = self._forceSlot(mid, limit, reverse)
                self.place(pos, item, reverse=reverse)
                sync_item = pathInsts[idx + 1]
                if self._canPlace(pos, sync_item[1]):
                    self.place(pos, sync_item, reverse=reverse)
                else:
                    sync_pos = self.findSlot(sync_item[0], sync_item[1],
                                             pos + 1, reverse=reverse)
                    if sync_pos is None:
                        sync_pos = self._forceSlot(sync_item[0], pos + 1, reverse)
                    self.place(sync_pos, sync_item, reverse=reverse)
                    pos = sync_pos
                limit = (pos - 1) if reverse else (pos + 1)
                idx += 2
                continue
            if not reverse:
                limit = self.adjustLimit(limit, inst)
            pos = self.findSlot(mid, inst, limit, reverse=reverse)
            if pos is None:
                pos = self._forceSlot(mid, limit, reverse)
            self.place(pos, item, reverse=reverse)
            limit = (pos - 1) if reverse else (pos + 1)
            idx += 1

    # ── Assembly ──

    def assemble(self, mfmas) -> Module:
        intervals = len(mfmas) - 1
        result = Module()
        result.add(mfmas[0])
        width = self.slotsPerInterval
        for i in range(intervals):
            for slot in range(width * i, width * i + width):
                for item in self._placed[slot]:
                    result.add(item[1])
            result.add(mfmas[i + 1])
        for _, inst in self.leftovers:
            result.add(inst)
        return result


# ── Scheduling rules ──

# Hardcoded gap to hide ds_read latency. TODO: compute this more accurately.
# gfx1250 needs a larger gap (8); other archs use 4.
_MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT = 4
_MIN_MFMA_GAP_DS_READ_TO_WAIT_GFX1250 = 8
# The LD_SCALE half of v_mfma_scale (V_MFMA_LD_SCALE_B32) loads the per-block
# E8M0 scales ahead of every MXFP MFMA and takes one quad-cycle of its interval.
_MX_LD_SCALE_QUADS = 1


def mxFollowerSlots(miLatencyLeft: int) -> int:
    """Follower slots of one MXFP MFMA interval.

    miLatencyLeft is KernelWriter's states.miLatencyLeft, the quad-cycles
    its MFMA latency model leaves for other instructions (6 for a gfx950
    MXFP8 MFMA: 8 quad-cycles less the issue and the sync buffer). LD_SCALE
    takes one more. ExtraMiLatencyLeft widens it, as it does miLatencyLeft."""
    slots = miLatencyLeft - _MX_LD_SCALE_QUADS
    if slots < 1:
        raise ValueError(
            f"an MXFP MFMA interval has no follower slot (miLatencyLeft={miLatencyLeft})")
    return slots


# Every ds_read counts toward two per interval, or three when denseToFit
# says a two-read schedule cannot fit.
_MXFP8_DATA_DS_READS = 2
_MXFP8_DATA_DS_READ_OVERFLOW = 3
# A half-disjoint cell holds at most this many consecutive MFMA gaps
# with a direct-to-LDS load. SALU per gap stays under the follower cap.
_MXFP8_MAX_DTL_RUN = 5


# Gap tiers for a C0-entry scale refresh, tried in order: (may share a
# gap with m0 or a direct-to-LDS load, may sit fewer than
# _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT MFMAs ahead of the next
# local-read wait, may take the back-edge gap, may share a barrier or a
# VMEM wait, ds_reads per gap).  A read follows a local-read wait in its
# own gap.  A cap of None takes only a gap with no other instruction, up
# to every follower slot.
_SCALE_SHADOW_TIERS = (
    (False, False, False, False, _MXFP8_DATA_DS_READS),
    (False, True, False, False, _MXFP8_DATA_DS_READS),
    (True, False, False, False, _MXFP8_DATA_DS_READS),
    (True, True, False, False, _MXFP8_DATA_DS_READS),
    (True, True, True, False, _MXFP8_DATA_DS_READS),
    (True, True, True, True, _MXFP8_DATA_DS_READS),
    (True, True, True, True, _MXFP8_DATA_DS_READ_OVERFLOW),
    (True, True, True, True, None),
)


def placeScaleShadowReads(
        entries, gaps, start, base=0, backEdge=None,
        tiers=_SCALE_SHADOW_TIERS,
        avoid=(), taken=(), *, followerSlots):
    """Choose the C1 MFMA gap of each C0-entry scale refresh.

    ``gaps[i]`` holds the instructions after body MFMA ``base + i``, and
    ``gaps[backEdge]`` is the one the loop branch follows; no read takes
    a gap in ``avoid``, and each index in ``taken`` holds one refresh
    already.  A local-read
    wait is taken to follow the last gap: the next C0 entry, or the head
    of the next partition.  Reads go in first-C0-use order, SA before SB,
    and each takes the earliest gap at or after ``start`` and its floor
    in the first tier that has room.  The floor is the gap after the
    scale's last C1 consumer, so the direct write never precedes a
    reader of the value it replaces.
    Returns ``([(index, entry)], unplaced)``.
    """
    reserved = [0] * len(gaps)
    for index in taken:
        reserved[index] += 1
    drains = [
        index for index, group in enumerate(gaps)
        if any(_isWaitCnt(x) and (getattr(x, "waitAll", False) or x.dscnt >= 0)
               for x in group)] + [len(gaps)]

    def fits(tier, index):
        shareLoad, nearDrain, takeBackEdge, shareSync, readCap = tier
        group = [inst for inst in gaps[index] if not isinstance(inst, TextBlock)]
        if index in avoid or (index == backEdge and not takeBackEdge):
            return False
        if not nearDrain and next(d for d in drains if d > index) - index < (
                _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT):
            return False
        if not shareSync and any(_isBarrier(x) or (_isWaitCnt(x) and (
                getattr(x, "waitAll", False) or x.vlcnt >= 0 or x.vscnt >= 0))
                for x in group):
            return False
        if not shareLoad and any(_isDtlLoad(x) or _isM0Update(x) for x in group):
            return False
        if readCap is None:
            return not group and reserved[index] < followerSlots
        if len(group) + reserved[index] >= followerSlots:
            return False
        return sum(map(_isDsRead, group)) + reserved[index] < readCap

    placed, unplaced = [], []
    for entry in sorted(
            entries,
            key=lambda entry: (
                entry["firstC0Mfma"],
                0 if entry["tensor"] == "SA" else 1,
                entry["canonicalVgpr"])):
        earliest = max(start, entry["lastC1Mfma"] - base)
        target = next(
            (index for tier in tiers
             for index in range(earliest, len(gaps)) if fits(tier, index)),
            None)
        if target is None:
            unplaced.append(entry)
            continue
        placed.append((target, entry))
        reserved[target] += 1
    return placed, unplaced


def _mustStayTogether(first, second) -> bool:
    """Instructions another path must not come between: a DTL load and the m0
    write it consumes, or an SALU op and the SCC it sets for the next."""
    return ((_isM0Update(first) and _isDtlLoad(second))
            or (_writesScc(first) and _readsScc(second)))


class _SchedulingRules:
    """Scheduling rules for slot placement: validators, adjusters, and placement hooks.

    Owns all rule state (ds_read/waitcnt tracking, buffer-load spreading).
    Bound methods are passed as callbacks to _SlotPlacer.
    """

    def __init__(
            self, totalSlots: int,
            minGapDsReadToWait: int = _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT,
            allowReadsAcrossWait: bool = False):
        # Cross-path state
        self.lastDsReadPos = -1
        self.earliestWaitCntPos = totalSlots
        self.waitGrBarrierPos: Optional[int] = None
        self.maxDsReadAfterWaitGr = -1
        self.minGap = minGapDsReadToWait
        self.allowReadsAcrossWait = allowReadsAcrossWait
        self.dtlDsReadLimit: Optional[int] = None
        # Per-path state
        self._resetPath()

    def _resetPath(self):
        self.firstBufLoadPos: Optional[int] = None
        self.bufLoadIdx = 0
        self.bufLoadMaxSlot = 0
        self.numBufLoads = 0
        self.reverseBufLoadStride = 0
        self.reverseBufLoadIdx = 0
        self.reverseBufLoadCount = 0

    # ── Validators: (placer, pos, inst) -> bool ──

    def oneDsReadPerInterval(self, placer, pos, inst):
        """Cap ds_reads in one MFMA interval.

        The legacy pair keeps the other slot free of ds_reads. The MXFP8
        budget is two, or three when denseToFit is set. SA and SB count.
        A split slot's interleaved path (_interleaveReadsAndLoads) is not
        capped, so its reads end early enough to leave the slot's gated
        loads room.
        """
        if not _isDsRead(inst) or placer.pathOrderOnly:
            return True
        explicit = placer.dataDsReadCap
        if explicit is None:
            peer = pos ^ 1
            return not (0 <= peer < placer.totalSlots
                        and any(_isDsRead(item[1]) for item in placer._placed[peer]))
        ideal, overflow = explicit
        first = (pos // placer.slotsPerInterval) * placer.slotsPerInterval
        end = min(first + placer.slotsPerInterval, placer.totalSlots)
        reads = sum(
            _isDsRead(item[1])
            for slot in range(first, end)
            for item in placer._placed[slot])
        limit = overflow if placer.denseToFit else ideal
        return reads < limit

    def oneDtlLoadPerInterval(self, placer, pos, inst):
        """At most one direct-to-LDS load in an MFMA interval."""
        return not _isDtlLoad(inst) or not placer._intervalHasDtlLoad(pos)

    def maxDtlRun(self, length):
        """Validator: at most length consecutive intervals with a
        direct-to-LDS load."""
        def validate(placer, pos, inst):
            if not _isDtlLoad(inst):
                return True
            step = placer.slotsPerInterval
            interval = pos // step
            last = (placer.totalSlots - 1) // step
            run = 1
            before = interval - 1
            while before >= 0 and placer._intervalHasDtlLoad(before * step):
                run += 1
                before -= 1
            after = interval + 1
            while after <= last and placer._intervalHasDtlLoad(after * step):
                run += 1
                after += 1
            return run <= length
        return validate

    def noDsReadOrValuInFirstSlot(self, placer, pos, inst):
        """Reserve each interval's first slot from ds_reads and VALU.

        SALU, m0, waits, and the barrier may use it.
        """
        if pos % placer.slotsPerInterval != 0:
            return True
        return not (_isDsRead(inst) or _isVALU(inst))

    def minGapDsReadBeforeWait(self, placer, pos, inst):
        """Reject ds_read too close to an already-placed waitcnt ahead."""
        if not _isDsRead(inst):
            return True
        # MXFP8 partition prefetch may issue a read on the far side of a wait.
        # The default gap still applies to every other schedule.
        if self.allowReadsAcrossWait and pos >= self.earliestWaitCntPos:
            return True
        gap = self.minGap * placer.slotsPerInterval
        return self.earliestWaitCntPos - pos >= gap

    def minGapDsReadToWait(self, placer, pos, inst):
        """Reject waitcnt too close to the last placed ds_read."""
        if not _isWaitCnt(inst) or self.lastDsReadPos < 0:
            return True
        if self.allowReadsAcrossWait and pos <= self.lastDsReadPos:
            return True
        gap = self.minGap * placer.slotsPerInterval
        return pos - self.lastDsReadPos >= gap

    def noM0WithBufferLoad(self, placer, pos, inst):
        """Avoid placing M0 updates and buffer_loads in the same MFMA interval."""
        if not _isM0Update(inst) and not _isBufferLoad(inst):
            return True
        begin = (pos // placer.slotsPerInterval) * placer.slotsPerInterval
        end = min(placer.totalSlots, begin + placer.slotsPerInterval)
        if _isM0Update(inst):
            return not any(
                _isBufferLoad(item[1])
                for slot in range(begin, end)
                for item in placer._placed[slot])
        return not any(
            _isM0Update(item[1])
            for slot in range(begin, end)
            for item in placer._placed[slot])

    def valuNeedsLeader(self, placer, pos, inst):
        """Prefer a slot with another instruction ahead of a VALU.

        A VALU first after an MFMA waits out the MFMA's issue, and an
        empty first slot does not help. Paths placed early see empty
        intervals, so this is a preference; keepValuBehindLeader fixes
        what it could not once the body is complete.
        """
        if not _isVALU(inst):
            return True
        begin = (pos // placer.slotsPerInterval) * placer.slotsPerInterval
        return any(
            not _isVALU(item[1]) and not isinstance(item[1], TextBlock)
            for slot in range(begin, pos)
            for item in placer._placed[slot])

    def dtlAvoidsDsRead(self, placer, pos, inst):
        """Prefer an MFMA interval with at most dtlDsReadLimit ds_reads
        for m0 and a direct-to-LDS load. No limit when it is None."""
        if self.dtlDsReadLimit is None or not (
                _isDtlLoad(inst) or _isM0Update(inst)):
            return True
        begin = (pos // placer.slotsPerInterval) * placer.slotsPerInterval
        end = min(placer.totalSlots, begin + placer.slotsPerInterval)
        return sum(
            _isDsRead(item[1])
            for slot in range(begin, end)
            for item in placer._placed[slot]) <= self.dtlDsReadLimit

    def noValuWithDtl(self, placer, pos, inst):
        """Keep VALU and direct-to-LDS requests in different MFMA intervals."""
        begin = (pos // placer.slotsPerInterval) * placer.slotsPerInterval
        end = min(placer.totalSlots, begin + placer.slotsPerInterval)
        placed = [item[1] for slot in range(begin, end) for item in placer._placed[slot]]
        if _isVALU(inst):
            return not any(_isDtlLoad(x) or _isM0Update(x) for x in placed)
        if _isDtlLoad(inst) or _isM0Update(inst):
            return not any(_isVALU(x) for x in placed)
        return True

    def grAfterWaitGrDsReads(self, placer, pos, inst):
        """Keep GR (m0 / buffer_load) out of the window after wait_gr+barrier until ds_reads finish."""
        if not (_isBufferLoad(inst) or _isM0Update(inst)):
            return True
        if self.waitGrBarrierPos is None or self.maxDsReadAfterWaitGr < 0:
            return True
        if pos <= self.waitGrBarrierPos:
            return True
        return pos > self.maxDsReadAfterWaitGr

    # ── Adjusters: (placer, limit, inst) -> limit ──

    def deferGrAfterWaitGrDsReads(self, placer, limit, inst):
        """Once past wait_gr, start searching for GR only after post-barrier ds_reads."""
        if not (_isBufferLoad(inst) or _isM0Update(inst)):
            return limit
        if self.waitGrBarrierPos is None or self.maxDsReadAfterWaitGr < 0:
            return limit
        if limit <= self.waitGrBarrierPos:
            return limit
        return max(limit, self.maxDsReadAfterWaitGr + 1)

    def spreadBufferLoads(self, placer, limit, inst):
        """Spread buffer_load instructions evenly across available range."""
        if not _isBufferLoad(inst) or self.bufLoadMaxSlot <= 0:
            return limit
        if self.firstBufLoadPos is not None:
            stride = max(1, (self.bufLoadMaxSlot - self.firstBufLoadPos)
                         // self.numBufLoads)
            limit = max(limit, self.firstBufLoadPos
                        + self.bufLoadIdx * stride)
        self.bufLoadIdx += 1
        return limit

    def spreadBufferLoadsReverse(self, placer, limit, inst):
        """Spread a reverse path's buffer_loads back from the region's end:
        the n-th placed may sit no later than n strides before it."""
        if (not _isBufferLoad(inst) or self.reverseBufLoadStride <= 0
                or self.reverseBufLoadIdx >= self.reverseBufLoadCount):
            return limit
        limit = min(limit, placer.totalSlots - 1
                    - self.reverseBufLoadIdx * self.reverseBufLoadStride)
        self.reverseBufLoadIdx += 1
        return max(limit, 0)

    def setupBufLoadSpreadingReverse(self, placer, pathInsts):
        """Spread an interleaved reverse path's buffer_loads, among its reads
        or after them, evenly over the whole region."""
        self.reverseBufLoadCount = sum(1 for _, inst in pathInsts if _isBufferLoad(inst))
        self.reverseBufLoadStride = max(1, placer.totalSlots // self.reverseBufLoadCount)

    # ── Placement hook: (placer, pos, inst) -> None ──

    def trackPlacement(self, placer, pos, inst):
        """Update rule state after a successful placement."""
        if _isDsRead(inst):
            self.lastDsReadPos = max(self.lastDsReadPos, pos)
        if _isWaitCnt(inst):
            self.earliestWaitCntPos = min(self.earliestWaitCntPos, pos)
        if _isBufferLoad(inst) and self.firstBufLoadPos is None:
            self.firstBufLoadPos = pos

    # ── Per-path setup ──

    def resetPath(self):
        self._resetPath()

    def setupBufLoadSpreading(self, placer, pathInsts, order):
        """Compute buffer-load spreading bounds for a forward path.

        Reserves tail slots for non-buffer-load instructions in modules that
        follow the last GR module (e.g. GR_INC SRD updates, LDS buffer swaps).
        """
        self.numBufLoads = sum(1 for _, inst in pathInsts if _isBufferLoad(inst))
        if self.numBufLoads > 1:
            _, rawMax = placer.bounds(pathInsts[-1][0])
            grModuleIds = {mid for mid, inst in pathInsts if _isBufferLoad(inst)}
            lastGrIdx = max(order.index(m) for m in grModuleIds if m in order)
            tailModuleIds = set(order[lastGrIdx + 1:])
            numTailInsts = sum(1 for mid, _ in pathInsts if mid in tailModuleIds)
            # this is an approximation as we don't know exactly how many slots will be use by modules after the GR yet (in this codepath)
            self.bufLoadMaxSlot = max(0, rawMax - numTailInsts)

    def setPostWaitGrDsReadFence(self, placer) -> None:
        """After the wait_gr path is placed, record ds_read coverage for GR deferral."""
        wg_pos = None
        for pos, slot in enumerate(placer._placed):
            for _, inst in slot:
                if _isWaitGr(inst):
                    wg_pos = pos if wg_pos is None else min(wg_pos, pos)
        if wg_pos is None:
            self.waitGrBarrierPos = None
            self.maxDsReadAfterWaitGr = -1
            return
        max_ds = -1
        for pos, slot in enumerate(placer._placed):
            if pos <= wg_pos:
                continue
            for _, inst in slot:
                if _isDsRead(inst):
                    max_ds = max(max_ds, pos)
        self.waitGrBarrierPos = wg_pos
        self.maxDsReadAfterWaitGr = max_ds


def _classifyPaths(pathOrders, emittedModules):
    """Classify paths by wait_gr presence, sorted: wait_gr first, then by index."""
    paths = []
    for order in pathOrders:
        hasWaitGR = any(emittedModules[i].opType == "wait_gr" for i in order)
        paths.append((order, hasWaitGR))
    paths.sort(key=lambda p: (0 if p[1] else 1, p[0][0] if p[0] else 10**9))
    return paths


def _flattenPath(order, emittedModules, reverse=False):
    """Flatten a path of module indices into (moduleId, instruction) pairs."""
    pathInsts = [(mid, inst) for mid in order for inst in emittedModules[mid].instructions]
    if reverse:
        pathInsts.reverse()
    return pathInsts


def _nextPlacementSlot(placer):
    for pos in range(placer.totalSlots - 1, -1, -1):
        if placer._placed[pos]:
            return pos + 1
    return 0


def _isMx8Schedule(mfmas) -> bool:
    return bool(mfmas) and all(
        isinstance(inst, MXMFMAInstruction) and inst.getIssueLatency() == 8
        for inst in mfmas
    )


def _feedsCell(em, cellSources) -> bool:
    """A local read whose destination one of this cell's MFMAs reads."""
    return em.opType == "lr" and any(
        set(_vgprIndices(_dsReadDstAddr(inst)[0])) & cellSources
        for inst in em.instructions if _isDsRead(inst))


def _isDataRead(em) -> bool:
    """A local read of A or B (not of a scale tensor)."""
    return em.opType == "lr" and getattr(em.source, "tensor", None) in ("A", "B")


def _splitHalfDisjointCell(emittedModules, pathOrders, preMfmaOrders, mfmas):
    """Sort a half-disjoint cell's paths into what each placement step takes.

    Returns (syncItems, prefix, reads, requests, others) as lists of
    (moduleId, instruction). syncItems is the half's opening VMEM wait,
    drain and barrier. prefix stays ahead of MFMA 0: the cell's local-read
    wait, the reads the cell's own MFMAs consume, and the opener when such
    a read needs it. reads, requests and others are the paths that carry a
    local read, a global read, or neither.

    The chain ahead of the MFMAs is kept up to the last read that feeds
    the cell. In a cell with a scale fix-up that read is a scale read (the
    epoch-start reads of a "perm" odd tile that does not prefetch its
    entry scales), and an A or B read ordered ahead of it feeds a later
    cell: it goes with reads, into the MFMA gaps, so the cell does not
    issue the next cell's data reads in front of its own first MFMA. A
    scale read that feeds a later cell stays where it is: the swap of its
    address register is an op of the same chain. A cell without a fix-up
    keeps the whole chain; the even kernels whose scale reads stay in C0
    are split as they were.
    """
    cellSources = set()
    for mfma in mfmas:
        for name in ("a", "b", "mxsa", "mxsb"):
            cellSources.update(_vgprIndices(getattr(mfma, name, None)))
    # An odd-MIWaveTile scale fix-up (ScaleFixOp) rewrites a scale register in
    # front of its first consumer, which is an MFMA of this cell: it stays
    # ahead of MFMA 0 behind the cell's local-read wait, and so do the reads
    # of the registers it takes its bytes from ("perm" reads the next
    # register as read), whether or not an MFMA of this cell names them.
    # A fix-up is an op of its consumer MFMA (LogicalScheduler._attach_scale_fix_ops),
    # so it is only ever part of the chain ahead of the MFMAs, and its op emits
    # nothing but the v_perm_b32 on vgprs (InstructionEmitter.emit_scale_fix).
    # Anything else is a defect of the writer, not a kernel to drop:
    # OddScaleSchemeError stops the build (a RuntimeError would become error
    # code -2).  The caller that knows them names the kernel and the region
    # (LogicalScheduler._emitLoop).
    from .SubtileScaleEmit import OddScaleSchemeError    # (imported here, as LogicalScheduler.checkScaleFixOrder does)
    from .WaitAluInsertion import vgprPermRegisters

    def firstMfma():
        return str(mfmas[0]).strip() if mfmas else "none"

    for order in pathOrders:
        for mid in order:
            if emittedModules[mid].opType == "scale_fix":
                raise OddScaleSchemeError(
                    "a scale fix-up outside the pre-MFMA chain of its cell (first MFMA: %s): %s"
                    % (firstMfma(), "; ".join(str(inst).strip() for inst in emittedModules[mid].instructions)))
    for order in preMfmaOrders:
        for mid in order:
            if emittedModules[mid].opType == "scale_fix":
                for inst in emittedModules[mid].instructions:
                    operands = vgprPermRegisters(inst)
                    if operands is None:
                        raise OddScaleSchemeError(
                            "a scale fix-up op holds something other than a v_perm_b32 on vgprs "
                            "(first MFMA of its cell: %s): %s" % (firstMfma(), str(inst).strip()))
                    dst, src0 = operands[:2]
                    cellSources.update((dst, src0))
    # Whether the cell holds a fix-up: only then do the next cell's data reads leave the prefix (see above).
    fixesScales = any(emittedModules[mid].opType == "scale_fix" for order in preMfmaOrders for mid in order)
    syncItems, prefix, reads, requests, others = [], [], [], [], []
    for order, preMfma in ([(o, True) for o in preMfmaOrders]
                           + [(o, False) for o in pathOrders]):
        hasRead = any(emittedModules[mid].opType == "lr" for mid in order)
        hasRequest = any(emittedModules[mid].opType == "gr" for mid in order)
        dest = reads if hasRead else (requests if hasRequest else others)
        keepUntil = -1
        inSync = False
        for i, mid in enumerate(order if preMfma else ()):
            em = emittedModules[mid]
            if em.opType == "wait_gr" or inSync:
                inSync = em.opType != "sync"
            elif _feedsCell(em, cellSources):
                keepUntil = i
        inSync = False
        for i, mid in enumerate(order):
            em = emittedModules[mid]
            items = [(mid, inst) for inst in em.instructions]
            if em.opType == "wait_gr" or inSync:
                inSync = em.opType != "sync"
                (prefix if i <= keepUntil else syncItems).extend(items)
            elif fixesScales and i <= keepUntil and _isDataRead(em) and not _feedsCell(em, cellSources):
                reads.extend(items)
            elif i <= keepUntil or (preMfma and em.opType in ("wait_lr", "scale_fix")):
                prefix.extend(items)
            else:
                dest.extend(items)
    return syncItems, prefix, reads, requests, others


def _detachComments(items, anchors):
    """items without their comments, which take no slot.

    Each run of comments rides on the next instruction of items, or on the
    last one when none follows; anchors gets (comments, anchor, ahead).
    """
    code, held = [], []
    for item in items:
        if isinstance(item[1], TextBlock):
            held.append(item)
            continue
        if held:
            anchors.append((held, item[1], True))
            held = []
        code.append(item)
    if held:
        if not code:
            return held
        anchors.append((held, code[-1][1], False))
    return code


def _attachComments(placer, anchors):
    """Put every detached comment back beside its instruction's slot."""
    ahead, behind = {}, {}
    for comments, anchor, isAhead in anchors:
        (ahead if isAhead else behind).setdefault(id(anchor), []).extend(comments)
    for slot in placer._placed + [placer.leftovers]:
        items = []
        for item in slot:
            items += ahead.pop(id(item[1]), []) + [item] + behind.pop(id(item[1]), [])
        slot[:] = items
    for comments in list(ahead.values()) + list(behind.values()):
        placer.leftovers.extend(comments)


_MXFP8_SALU_PER_GAP = 3


def _requestUnits(requests):
    """A request stream as m0/load pairs and scalar ALU units, or None.

    Each entry is (isPair, items) in stream order. An SCC reader joins the
    unit of the writer right ahead of it, so a unit issues as one run and
    no other SCC writer lands inside it. None when the stream holds
    anything else, which keeps the stream chained.
    """
    units = []
    index = 0
    while index < len(requests):
        inst = requests[index][1]
        if _isM0Update(inst):
            if index + 1 == len(requests) or not _isDtlLoad(requests[index + 1][1]):
                return None
            units.append((True, requests[index:index + 2]))
            index += 2
            continue
        if not _isScalarAlu(inst) or not _operandsVisible(inst):
            return None
        if _readsScc(inst):
            if not units or units[-1][0] or not _writesScc(units[-1][1][-1][1]):
                return None
            units[-1][1].append(requests[index])
        else:
            units.append((False, [requests[index]]))
        index += 1
    return units


def _requestBundles(requests):
    """Split a request stream after each load: (bundles, trailing items)."""
    bundles, pending = [], []
    for item in requests:
        pending.append(item)
        if _isBufferLoad(item[1]):
            bundles.append(pending)
            pending = []
    return bundles, pending


def _scheduleHalfDisjointCell(
        emittedModules, pathOrders, preMfmaOrders, mfmas,
        minGapDsReadToWait, mfmaBase=0,
        scaleShadows=None, commentsTakeSlots=None, *, followerSlots):
    """Schedule one partition of a half-disjoint body.

    The VMEM wait, local-read drain, and barrier that open a half follow
    the first MFMA, so wave skew hides behind it.  Reads the cell's own
    MFMAs consume and the MFMA's local-read wait stay ahead of that MFMA;
    when such a read needs the barrier, as the epoch's scale reads do, the
    barrier stays ahead of the MFMA too.  Every other ds_read and
    direct-to-LDS request follows the barrier.  A barrier placed after
    MFMA 0 keeps that MFMA gap to itself while the cell has intervals to
    spare, since anything sharing the gap stalls behind the wave skew.
    Reads keep their chain order and go first.  Requests keep their order
    and are spaced evenly over the MFMA gaps after the barrier that the
    reads left free, so a load issues alone.  When too few gaps are free,
    only the requests left over take gaps with the fewest reads; when no
    such placement fits, requests are spaced over every gap after the
    barrier.  placeTailScaleRefreshes later adds the ``scaleShadows``
    C0-entry scale refreshes to the C1 tail.  The gaps of this cell that
    placeScaleShadowReads gives them without sharing a load stay free of
    requests, and the entries placed here are removed from the list, so
    a later tail cell reserves only the rest.  Comments take no slot and
    issue beside the instruction they describe, unless the schedule with
    comments taking slots is estimated to run closer to the MFMA cadence
    (_issueExcess); the forced placements of a dense cell can land either way.
    """
    if commentsTakeSlots is None:
        waits = [inst for em in emittedModules for inst in em.instructions
                 if _isWaitCnt(inst)]
        counts = [(inst.vlcnt, inst.dscnt) for inst in waits]
        shadows = list(scaleShadows) if scaleShadows else None

        def build(slotted):
            for inst, (vlcnt, dscnt) in zip(waits, counts):
                inst.vlcnt, inst.dscnt = vlcnt, dscnt
            if shadows:
                scaleShadows[:] = shadows
            return _scheduleHalfDisjointCell(
                emittedModules, pathOrders, preMfmaOrders, mfmas,
                minGapDsReadToWait, mfmaBase,
                scaleShadows, slotted, followerSlots=followerSlots)

        detached = build(False)
        slotted = build(True)
        if _issueExcess(_moduleGaps(slotted)) < _issueExcess(_moduleGaps(detached)):
            return slotted
        return build(False)

    spi = followerSlots
    syncItems, prefix, reads, requests, others = _splitHalfDisjointCell(
        emittedModules, pathOrders, preMfmaOrders, mfmas)

    if len(mfmas) < 2:
        result = Module()
        for _, inst in prefix:
            result.add(inst)
        for mfma in mfmas:
            result.add(mfma)
        for _, inst in syncItems + reads + requests + others:
            result.add(inst)
        return result
    anchors = []
    if not commentsTakeSlots:
        syncItems, reads, requests, others = (
            _detachComments(items, anchors)
            for items in (syncItems, reads, requests, others))

    rules = _SchedulingRules(
        totalSlots=(len(mfmas) - 1) * spi,
        minGapDsReadToWait=minGapDsReadToWait,
        allowReadsAcrossWait=True)
    dtlRun = rules.maxDtlRun(_MXFP8_MAX_DTL_RUN)
    placer = _SlotPlacer(
        len(mfmas) - 1, len(emittedModules), list(preMfmaOrders) + list(pathOrders),
        validators=[
            rules.oneDsReadPerInterval, rules.oneDtlLoadPerInterval,
            rules.noDsReadOrValuInFirstSlot, rules.minGapDsReadBeforeWait,
            rules.minGapDsReadToWait, rules.noM0WithBufferLoad,
            rules.noValuWithDtl, dtlRun,
        ],
        preferences=[rules.valuNeedsLeader, rules.dtlAvoidsDsRead],
        onPlace=rules.trackPlacement,
        slotsPerInterval=spi,
        maxPerSlot=1,
        dataDsReadCap=(_MXFP8_DATA_DS_READS, _MXFP8_DATA_DS_READ_OVERFLOW),
        maxInstructionsPerInterval=spi)

    if syncItems:
        placer.placePath(syncItems, startLimit=0)
    opened = _nextPlacementSlot(placer)
    if any(_isBarrier(inst) for _, inst in syncItems) and opened % spi:
        rounded = (opened // spi + 1) * spi
        if rounded < placer.totalSlots - spi:
            opened = rounded
    if reads:
        placer.placePath(
            reads,
            startLimit=opened)

    bundles, pending = _requestBundles(requests)
    intervals = len(mfmas) - 1
    firstInterval = opened // spi

    def intervalInsts(interval):
        return [item[1] for slot in placer._placed[interval * spi:(interval + 1) * spi]
                for item in slot if not isinstance(item[1], TextBlock)]

    def loadable(interval):
        insts = intervalInsts(interval)
        return (not any(_isWaitCnt(x) or _isBarrier(x) or _isVALU(x) for x in insts)
                and len(insts) <= spi - 2)

    # The prefix sits in the gap ahead of the cell's first MFMA, so a
    # cell without the half's barrier offers that gap too.  A scale
    # refresh keeps a gap a request could take only while the requests
    # have such gaps to spare.
    shadowReads = [0] * intervals
    if scaleShadows:
        opensHalf = any(_isBarrier(inst) for _, inst in syncItems)
        reservedShadows, scaleShadows[:] = placeScaleShadowReads(
            scaleShadows,
            [[inst for _, inst in prefix]] + [intervalInsts(i) for i in range(intervals)],
            firstInterval + 1 if opensHalf else 0, base=mfmaBase - 1,
            tiers=[tier for tier in _SCALE_SHADOW_TIERS if not tier[0]],
            followerSlots=spi)
        spare = sum(
            loadable(interval) and sum(map(_isDsRead, intervalInsts(interval)))
            <= _MXFP8_DATA_DS_READ_OVERFLOW
            for interval in range(firstInterval, intervals)) - len(bundles)
        for gap, _entry in reservedShadows:
            interval = gap - 1
            if interval < 0:
                continue
            if not shadowReads[interval] and loadable(interval):
                if spare <= 0:
                    continue
                spare -= 1
            shadowReads[interval] += 1

    def emptySlots(interval):
        return spi - shadowReads[interval] - sum(
            map(len, placer._placed[interval * spi:(interval + 1) * spi]))

    # The items after the last load need empty slots behind its m0 and load.
    tailEnd = intervals
    while tailEnd > firstInterval and emptySlots(tailEnd - 1) - 2 + sum(
            map(emptySlots, range(tailEnd, intervals))) < len(pending):
        tailEnd -= 1

    def loadGaps(reads):
        """Gaps after the barrier with this many ds_reads and room for a request."""
        return [
            interval for interval in range(firstInterval, tailEnd)
            if not shadowReads[interval] and loadable(interval)
            and sum(map(_isDsRead, intervalInsts(interval))) == reads]

    def evenly(gaps, count):
        return [gaps[index * len(gaps) // count] for index in range(count)]

    def placeRequestsAndOthers(targets):
        limit = opened
        for bundle, target in zip(bundles, targets):
            start = max(limit, target * spi)
            # Address updates ahead of a request issue after the previous
            # load, so only m0 and its load wait for the target gap.
            if (rules.dtlDsReadLimit is not None and len(bundle) > 2
                    and _isM0Update(bundle[-2][1])):
                lead, bundle = bundle[:-2], bundle[-2:]
                placer.placePath(lead, startLimit=limit)
                start = max(start, max(placer._lastPos[mid] for mid, _ in lead) + 1)
            placer.placePath(bundle, startLimit=start, atomicDtl=True)
            limit = max(placer._lastPos[mid] for mid, _ in bundle) + 1
        if pending:
            placer.placePath(pending, startLimit=limit)
        if others:
            placer.placePath(others, startLimit=opened)

    def overfullIntervals():
        count = 0
        for begin in range(0, placer.totalSlots, spi):
            insts = [item[1] for slot in placer._placed[begin:begin + spi]
                     for item in slot if not isinstance(item[1], TextBlock)]
            count += sum(_isDtlLoad(inst) for inst in insts) > 1
            count += len(insts) > spi
        return count

    def longestDtlRun():
        run = longest = 0
        for begin in range(0, placer.totalSlots, spi):
            run = run + 1 if placer._intervalHasDtlLoad(begin) else 0
            longest = max(longest, run)
        return longest

    # Requests first take the gaps the reads left free, and only the
    # requests left over take gaps with one read, then two, under the run
    # cap. The run cap only spreads loads that fit. When that forces a
    # second load or an extra instruction into some gap, or a longer run,
    # requests are spaced over every gap, with the cap and then without it.
    attempts, chosen = [], []
    for reads in range(_MXFP8_DATA_DS_READ_OVERFLOW + 1) if bundles else ():
        gaps, need = loadGaps(reads), len(bundles) - len(chosen)
        if len(gaps) >= need:
            attempts.append((sorted(chosen + evenly(gaps, need)), reads, True))
            break
        chosen += gaps
    spaced = evenly(
        [interval for interval in range(firstInterval, max(intervals, firstInterval + 1))
         if interval >= intervals or not shadowReads[interval]] or [firstInterval],
        len(bundles))
    attempts += [(spaced, None, True), (spaced, None, False)]
    saved = ([list(slot) for slot in placer._placed], list(placer._firstPos),
             list(placer._lastPos), dict(rules.__dict__))
    before = overfullIntervals()
    for targets, readLimit, capped in attempts:
        placer._placed = [list(slot) for slot in saved[0]]
        placer._firstPos, placer._lastPos = list(saved[1]), list(saved[2])
        rules.__dict__.update(saved[3])
        rules.dtlDsReadLimit = readLimit
        if not capped:
            placer._validators.remove(dtlRun)
        placeRequestsAndOthers(targets)
        if not capped or (overfullIntervals() <= before and (
                readLimit is None or longestDtlRun() <= _MXFP8_MAX_DTL_RUN)):
            break
    _attachComments(placer, anchors)

    scheduled = Module()
    for _, inst in prefix:
        scheduled.add(inst)
    scheduled.add(placer.assemble(mfmas))
    bufLoadCount = 0
    for inst in scheduled.flatitems():
        if _isBufferLoad(inst):
            bufLoadCount += 1
        elif _isWaitCnt(inst) and inst.vlcnt >= 0:
            if getattr(inst, "adjustVmcnt", True):
                inst.vlcnt += bufLoadCount
    return scheduled


# Measured on gfx950 (sol 101 ATT, 32-cycle MFMA cadence): cycles of
# non-MFMA issue one MFMA gap absorbs, and what each class costs there.
_GAP_ISSUE_BUDGET = 28
_BARRIER_CYCLES = 17
_WAITING_DRAIN_CYCLES = 20
# A drain behind older reads still waits over 20 cycles a third of the
# time (pre-barrier lgkmcnt(0): 65% one slot, 35% over five).
_LIVE_DRAIN_CYCLES = 12
_LOAD_CYCLES = 12
_VALU_AFTER_MFMA_STALL = 8
_ONE_ISSUE_CYCLES = 4
_LOAD_BESIDE_FENCE_EXCESS = 20
_LOAD_PAST_RUN_EXCESS = 23
_SALU_BURST = 5
_SALU_BURST_EXCESS = 6


def _issueExcess(gaps):
    """Estimated cycles a run of MFMA gaps adds over the MFMA cadence.

    gaps holds each gap's instructions in issue order. A gap costs what it
    issues beyond _GAP_ISSUE_BUDGET: a barrier 17 cycles, a local-read
    drain 20 while a ds_read is fewer than _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT
    MFMAs old, 12 behind older ones and nothing when no LDS op issued
    since the last drain (dropDominatedLgkmWaits removes it), a load 12,
    a VALU 4 plus 8 when it opens the gap, anything else 4. More than
    _SALU_BURST SALUs add 6, a load beside a barrier or wait 20, every
    load past _MXFP8_MAX_DTL_RUN in a row 23, and every ds_read past the
    first beside a load 1.
    """
    total, run, lastRead, live = 0.0, 0, None, True
    for index, gap in enumerate(gaps):
        insts = [inst for inst in gap if not isinstance(inst, TextBlock)]
        issue = 0.0
        for position, inst in enumerate(insts):
            if _isBarrier(inst):
                issue += _BARRIER_CYCLES
            elif _isFullLgkmDrain(inst):
                if live and lastRead is not None and (
                        index - lastRead < _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT):
                    issue += _WAITING_DRAIN_CYCLES
                elif live:
                    issue += _LIVE_DRAIN_CYCLES
                live = False
            elif _incrementsLgkm(inst):
                live = True
                issue += _ONE_ISSUE_CYCLES
            elif _isBufferLoad(inst):
                issue += _LOAD_CYCLES
            elif _isVALU(inst):
                issue += _ONE_ISSUE_CYCLES + (_VALU_AFTER_MFMA_STALL if position == 0 else 0)
            else:
                issue += _ONE_ISSUE_CYCLES
        excess = max(0.0, issue - _GAP_ISSUE_BUDGET)
        if sum(map(_isScalarAlu, insts)) > _SALU_BURST:
            excess += _SALU_BURST_EXCESS
        if any(_isBufferLoad(inst) for inst in insts):
            run += 1
            if any(_isBarrier(inst) or _isWaitCnt(inst) for inst in insts):
                excess += _LOAD_BESIDE_FENCE_EXCESS
            if run > _MXFP8_MAX_DTL_RUN:
                excess += _LOAD_PAST_RUN_EXCESS
            excess += max(0, sum(map(_isDsRead, insts)) - 1)
        else:
            run = 0
        if any(_isDsRead(inst) for inst in insts):
            lastRead = index
        total += excess
    return total


def _moduleGaps(module):
    """A scheduled module's MFMA gaps: the instructions after each MFMA."""
    gaps = []
    for inst in module.flatitems():
        if isinstance(inst, (MFMAInstruction, MXMFMAInstruction)):
            gaps.append([])
        elif gaps:
            gaps[-1].append(inst)
    return gaps


def _halfMemoryPlan(eligible, readGroups, loadCount, evenLoads=False):
    """Joint ds_read and load gaps for one half, one memory op a gap
    where the half has room.

    eligible lists, in order, the MFMA gaps open to a ds_read or a load.
    readGroups holds (allowed gaps, read count) per group of reads that
    keep their order; a group's last allowed gap is its deadline. Loads
    are paced evenly over the capacity the reads leave: a gap counts only
    for the share of it no read group needs. With evenLoads the loads are
    first paced over the whole half, which keeps them from bunching late
    when wide read windows overlap narrow ones, and fall back to the
    read-aware pacing only if the reads then miss a deadline. Reads take
    the other gaps, earliest deadline first and as early as allowed, two
    to a gap only where one a gap would miss a deadline. A load never
    shares its gap.

    Returns (gaps per read group, load gaps), or None when the reads
    leave the loads no capacity or a group cannot meet its deadline.
    """
    n = len(eligible)
    index = {gap: i for i, gap in enumerate(eligible)}
    allowed = []
    capacity = [1.0] * n
    for gaps, count in readGroups:
        positions = sorted(index[gap] for gap in set(gaps) if gap in index)
        if count and not positions:
            return None
        allowed.append(positions)
        for i in positions if count else ():
            capacity[i] -= min(1.0, count / len(positions))
    capacity = [max(0.0, c) for c in capacity]
    allowedSets = [set(positions) for positions in allowed]
    deadline = [positions[-1] if positions else -1 for positions in allowed]
    order = sorted(range(len(readGroups)), key=lambda g: (deadline[g], g))

    def paced(capacity):
        loads = []
        room = sum(capacity)
        if not loadCount:
            return loads
        if room <= 0:
            return None
        acc = 0.0
        for i, c in enumerate(capacity):
            acc += c
            while (len(loads) < loadCount
                   and acc + 1e-9 >= (len(loads) + 0.5) * room / loadCount):
                loads.append(max(i, loads[-1] + 1) if loads else i)
        if len(loads) < loadCount or loads[-1] >= n:
            return None
        return loads

    def assigned(loads):
        loadSet = set(loads)
        free = [i for i in range(n) if i not in loadSet]
        remaining = [count for _, count in readGroups]
        targets = [[] for _ in readGroups]
        for cursor, i in enumerate(free):
            pending = [g for g in order if remaining[g]]
            if not pending:
                break
            if any(deadline[g] < i for g in pending):
                return None
            doubled = False
            for g in pending:
                group = [k for k in pending if deadline[k] <= deadline[g]]
                demand = sum(remaining[k] for k in group)
                avail = sum(
                    1 for j in free[cursor:]
                    if j <= deadline[g] and any(j in allowedSets[k] for k in group))
                if demand > 2 * avail:
                    return None
                doubled = doubled or demand > avail
            for _ in range(2 if doubled else 1):
                ready = [g for g in order if remaining[g] and i in allowedSets[g]]
                if not ready:
                    break
                targets[ready[0]].append(eligible[i])
                remaining[ready[0]] -= 1
        if any(remaining):
            return None
        return targets, [eligible[i] for i in loads]

    for pacing in ([1.0] * n, capacity) if evenLoads else (capacity,):
        loads = paced(pacing)
        plan = None if loads is None else assigned(loads)
        if plan is not None:
            return plan
    return None


def _halfCellOrderSafe(sequence, cellOf, pathOrders, modules):
    """Whether a half's final order keeps every cross-cell dependency.

    sequence is the half's (moduleId, instruction) in issue order, MFMAs
    included. Per-cell scheduling issued every instruction of a cell after
    those of earlier cells, so each pair the half cell inverted must be
    free to reorder by register spans, nothing may cross a barrier or a
    VMEM wait, and every SCC reader must still see the SCC writer ahead
    of it in its own path. Local-read waits only gain coverage when a
    read moves ahead of them, so reads may cross them.
    """
    producer = {}
    for order in pathOrders:
        last = None
        for mid in order:
            for inst in modules[mid].instructions:
                if _readsScc(inst):
                    producer[id(inst)] = last
                if _writesScc(inst):
                    last = id(inst)

    def skipped(inst):
        return isinstance(inst, TextBlock) or (
            _isWaitCnt(inst) and getattr(inst, "vlcnt", -1) < 0)

    def fence(inst):
        return _isBarrier(inst) or (
            _isWaitCnt(inst) and getattr(inst, "vlcnt", -1) >= 0)

    lastWriter = None
    early = {}
    for mid, inst in sequence:
        cell = cellOf[mid]
        if _readsScc(inst) and producer.get(id(inst), lastWriter) != lastWriter:
            return False
        if _writesScc(inst):
            lastWriter = id(inst)
        if skipped(inst):
            continue
        for later, items in early.items():
            if later <= cell:
                continue
            for other in items:
                if fence(inst) or fence(other) or not _mayReorder(
                        inst, other, scc=False):
                    return False
        early.setdefault(cell, []).append(inst)
    return True


def _crossCellReadFloors(readPath, mfmas, start, end, openGap, scaleModules=frozenset()):
    """Earliest gap for each item of a later cell's read path in its half.

    A ds_read may leave its cell for an earlier one once its LDS data is
    there, which is from openGap, the half's barrier, on. It still issues
    an MFMA after every MFMA ahead of its cell that reads its destination.
    A scale read (scaleModules holds their module ids) stays in its cell:
    its last reader can sit in the half before. So does a read whose destination an MFMA of its own
    cell reads. Floors never decrease along the path.
    """
    operands = [
        (set().union(*(_vgprIndices(getattr(m, name, None)) for name in ("a", "b"))),
         set().union(*(_vgprIndices(getattr(m, name, None)) for name in ("mxsa", "mxsb"))))
        for m in mfmas]
    scales = set().union(*(scale for _data, scale in operands))
    floor, floors = openGap, []
    for mid, inst in readPath:
        if _isDsRead(inst):
            dest = set(_vgprIndices(_dsReadDstAddr(inst)[0]))
            if (dest & scales or mid in scaleModules
                    or any(dest & (data | scale) for data, scale in operands[start:end])):
                floor = max(floor, start)
            for j, (data, _scale) in enumerate(operands[:start]):
                if dest & data:
                    floor = max(floor, j + 1)
        floors.append(floor)
    return floors


def _relaxCrossedFences(sequence, cellOf, fenceCell, relaxed):
    """Let a later cell's local-read drain leave the reads moved ahead of it.

    sequence is a half's (moduleId, instruction) in issue order and
    fenceCell maps a cell's leading wait to its cell. A full drain there
    only owes the cell the LDS ops of the cells before it. LDS ops return
    in order, so it waits with lgkmcnt(N), N the LDS ops of this or later
    cells issued after the last one of an earlier cell. A scalar load
    among those keeps the full drain: it may return out of order.
    Later passes still add reads to the body, so whether such a fence
    retires anything is decided on the final order
    (dropRelaxedFencesThatRetireNothing): each wait relaxed here is appended
    to ``relaxed`` for it. An instruction cannot carry a Python attribute.
    """
    issued = []
    for mid, inst in sequence:
        cell = cellOf.get(mid)
        if id(inst) in fenceCell and _isFullLgkmDrain(inst) and not getattr(
                inst, "waitAll", False) and inst.kmcnt < 0:
            c = fenceCell[id(inst)]
            last = max((i for i, (k, _) in enumerate(issued) if k < c), default=-1)
            tail = issued[last + 1:]
            if tail and not any(isinstance(op, SMemLoadInstruction) for _, op in tail):
                count = min(len(tail), _MAX_LGKM_WAIT)
                inst.dscnt = count
                relaxed.append(inst)
                issued = issued[-count:]
                continue
        if _isFullLgkmDrain(inst):
            issued = []
        elif _incrementsLgkm(inst):
            issued.append((cell, inst))


def _scheduleHalfDisjointHalf(
        cells, minGapDsReadToWait, mfmaBase=0,
        scaleShadows=None, cellComments=(), crossCellReads=False, *, followerSlots,
        relaxedFences=None):
    """Schedule a group of half-disjoint cells together.

    The group is the partition cells of one half, or the two cells of a
    partition split at a balanced read in a body that schedules its
    partitions one at a time (instructionScheduleHalf). "The half" below
    is that group.

    cells holds (emittedModules, pathOrders, preMfmaOrders, mfmas) per cell
    in issue order; only the first may open the half. The MFMAs are
    concatenated and the cells share one placer. Each later cell's
    local-read wait stays in the gap right before its first MFMA, alone,
    so it fences the reads of the cells before it. Reads stay inside
    their own cell and at least minGapDsReadToWait MFMAs ahead of the
    next fence. Loads keep their half and their order, but no longer
    their cell: when the half has a gap for every ds_read and load, the
    two are interleaved so each gap holds at most one of them, loads
    paced evenly over the gaps the reads leave (_halfMemoryPlan). A half
    with more memory ops than gaps keeps each cell's reads where the
    cell scheduler puts them, and places the loads over the whole half
    by the cell scheduler's rules. The scalar address updates between the
    loads then leave the load gaps for the least loaded gaps their own
    register dependences allow (_requestUnits).

    With crossCellReads a later cell's reads may also take the gaps of
    earlier cells in the half, from their floors (_crossCellReadFloors)
    on, and at least minGapDsReadToWait MFMAs ahead of every fence they
    cross. Every local-read wait given must be a full drain: a partial
    count was sized for some other read order, so it raises.

    placeTailScaleRefreshes later adds the ``scaleShadows`` C0-entry
    scale refreshes to the C1 tail. The gaps placeScaleShadowReads gives
    them without sharing a load, from the half's barrier and fences, are
    left out of the plan and take no load and no data read past the
    two-read cap. The entries placed here are removed from the list.

    cellComments is the marker emitted ahead of each later cell's wait.
    Comments of the cells' paths take no slot.
    Returns None when the cells do not fit this scheme, no load placement
    keeps every gap within its limits and the load-run cap, or the result
    would reorder a cross-cell dependency; the caller then schedules each
    cell on its own.
    """
    spi = followerSlots
    modules, mfmas, starts, split, orders, cellOf = [], [], [], [], [], {}
    for c, (emitted, pathOrders, preMfmaOrders, cellMfmas) in enumerate(cells):
        if len(cellMfmas) < 2:
            return None
        base = len(modules)
        modules.extend(emitted)
        for mid in range(base, len(modules)):
            cellOf[mid] = c
        pre = [[base + mid for mid in order] for order in preMfmaOrders]
        paths = [[base + mid for mid in order] for order in pathOrders]
        orders += pre + paths
        split.append(_splitHalfDisjointCell(modules, paths, pre, cellMfmas))
        starts.append(len(mfmas))
        mfmas.extend(cellMfmas)
    ends = starts[1:] + [len(mfmas)]
    anchors = []
    split = [(_detachComments(sync, anchors), prefix, _detachComments(reads, anchors),
              _detachComments(requests, anchors), _detachComments(others, anchors))
             for sync, prefix, reads, requests, others in split]
    for c in range(1, len(cells)):
        if split[c][0] or any(
                _isBarrier(inst) or (_isWaitCnt(inst) and inst.vlcnt >= 0)
                for _, inst in split[c][1]):
            return None

    intervals = len(mfmas) - 1
    seams = {starts[c] - 1: c for c in range(1, len(cells)) if split[c][1]}

    rules = _SchedulingRules(
        totalSlots=intervals * spi, minGapDsReadToWait=minGapDsReadToWait,
        allowReadsAcrossWait=True)
    dtlRun = rules.maxDtlRun(_MXFP8_MAX_DTL_RUN)

    def outsideSeams(placer, pos, inst):
        return pos // spi not in seams

    shadowReads = [0] * intervals

    def besideScaleShadows(placer, pos, inst):
        gap = pos // spi
        if not shadowReads[gap] or not (
                _isDsRead(inst) or _isDtlLoad(inst) or _isM0Update(inst)):
            return True
        return _isDsRead(inst) and sum(map(_isDsRead, intervalInsts(gap))) + (
            shadowReads[gap]) < _MXFP8_DATA_DS_READS

    # The logical schedule emits every local-read wait as a full drain; only
    # this scheduler relaxes one (_relaxCrossedFences), for the read order it
    # builds. A partial count on the way in was written for another order.
    for em in modules:
        for inst in em.instructions:
            if _isPartialLgkmWait(inst):
                raise RuntimeError(
                    f"half-disjoint cell given a partial local-read wait "
                    f"(lgkmcnt {max(inst.dscnt, inst.kmcnt)}): {inst.comment}")

    def clearOfLaterFences(placer, pos, inst):
        gap = pos // spi
        return not _isDsRead(inst) or all(
            fence - gap >= minGapDsReadToWait for fence in seams if fence > gap)

    placer = _SlotPlacer(
        intervals, len(modules), orders,
        validators=[outsideSeams, besideScaleShadows] + (
            [clearOfLaterFences] if crossCellReads else []) + [
            rules.oneDsReadPerInterval, rules.oneDtlLoadPerInterval,
            rules.noDsReadOrValuInFirstSlot, rules.minGapDsReadBeforeWait,
            rules.minGapDsReadToWait, rules.noM0WithBufferLoad,
            rules.noValuWithDtl, dtlRun,
        ],
        preferences=[rules.valuNeedsLeader, rules.dtlAvoidsDsRead],
        onPlace=rules.trackPlacement,
        slotsPerInterval=spi,
        maxPerSlot=1,
        dataDsReadCap=(_MXFP8_DATA_DS_READS, _MXFP8_DATA_DS_READ_OVERFLOW),
        maxInstructionsPerInterval=spi)

    syncItems = split[0][0]
    if syncItems:
        placer.placePath(syncItems, startLimit=0)
    opened = _nextPlacementSlot(placer)
    if any(_isBarrier(inst) for _, inst in syncItems) and opened % spi:
        rounded = (opened // spi + 1) * spi
        if rounded < ends[0] * spi - spi:
            opened = rounded
    for gap, c in seams.items():
        for j, item in enumerate(split[c][1]):
            placer.place(gap * spi + min(j, spi - 1), item)
    cellOpen = [opened] + [starts[c] * spi for c in range(1, len(cells))]
    firstInterval = opened // spi

    def intervalInsts(interval):
        return [item[1] for slot in placer._placed[interval * spi:(interval + 1) * spi]
                for item in slot if not isinstance(item[1], TextBlock)]

    def emptySlots(interval):
        return spi - shadowReads[interval] - sum(
            map(len, placer._placed[interval * spi:(interval + 1) * spi]))

    def memoryGap(interval):
        return interval not in seams and not any(
            _isWaitCnt(x) or _isBarrier(x) or _isVALU(x) for x in intervalInsts(interval))

    # As in the cell scheduler, a refresh keeps a gap the reads and loads
    # could take only while the half has such gaps to spare, one per load
    # and per _MXFP8_DATA_DS_READS reads. Past that, a refresh takes a gap
    # no load can take if one fits it, and placeTailScaleRefreshes finds
    # it there; one with no such gap keeps its own, so no refresh is left
    # to share a gap with a load.
    if scaleShadows:
        shadowGaps = [[inst for _, inst in split[0][1]]] + [
            intervalInsts(i) for i in range(intervals)]
        shadowStart = firstInterval + 1 if any(
            _isBarrier(inst) for _, inst in syncItems) else 0
        shadowTiers = [tier for tier in _SCALE_SHADOW_TIERS if not tier[0]]
        reservedShadows, scaleShadows[:] = placeScaleShadowReads(
            scaleShadows, shadowGaps, shadowStart, base=mfmaBase - 1, tiers=shadowTiers,
            followerSlots=spi)
        reads = sum(_isDsRead(inst) for c in range(len(cells)) for _, inst in split[c][2])
        spare = sum(map(memoryGap, range(firstInterval, intervals))) - sum(
            _isBufferLoad(inst) for c in range(len(cells)) for _, inst in split[c][3]
        ) - math.ceil(reads / _MXFP8_DATA_DS_READS)
        kept, displaced = [], []
        for gap, entry in reservedShadows:
            if gap and memoryGap(gap - 1) and all(g != gap for g, _ in kept):
                if spare <= 0:
                    displaced.append((gap, entry))
                    continue
                spare -= 1
            kept.append((gap, entry))
        if displaced:
            elsewhere, _ = placeScaleShadowReads(
                [entry for _, entry in displaced], shadowGaps, shadowStart,
                base=mfmaBase - 1, tiers=shadowTiers,
                avoid={i + 1 for i in range(intervals) if memoryGap(i)},
                taken=[g for g, _ in kept], followerSlots=spi)
            moved = {id(entry) for _, entry in elsewhere}
            kept += elsewhere + [
                (gap, entry) for gap, entry in displaced if id(entry) not in moved]
        for gap, _entry in kept:
            if gap:
                shadowReads[gap - 1] += 1

    readPaths = [split[c][2] for c in range(len(cells))]
    requests = [item for c in range(len(cells)) for item in split[c][3]]
    bundles, pending = _requestBundles(requests)

    def tailFrom(begin):
        # The items after the last load need empty slots behind its m0 and load.
        end = intervals
        while end > begin and emptySlots(end - 1) - 2 + sum(
                map(emptySlots, range(end, intervals))) < len(pending):
            end -= 1
        return end

    eligible = [
        interval for interval in range(firstInterval, tailFrom(firstInterval))
        if interval not in seams and not shadowReads[interval] and not any(
            _isWaitCnt(x) or _isBarrier(x) or _isVALU(x)
            for x in intervalInsts(interval))]
    # Each item's earliest gap; a cell's reads are planned in groups of
    # equal floor, which keep their path order.
    floors = [[-(-cellOpen[c] // spi)] * len(readPaths[c]) for c in range(len(cells))]
    if crossCellReads:
        scaleModules = {
            mid for mid, module in enumerate(modules)
            if module.opType == "lr" and module.source.tensor in ("SA", "SB")}
        for c in range(1, len(cells)):
            floors[c] = [
                max(floor, -(-opened // spi)) for floor in _crossCellReadFloors(
                    readPaths[c], mfmas, starts[c], ends[c], firstInterval,
                    scaleModules)]
    nearFence = {
        gap for fence in seams if crossCellReads
        for gap in range(fence - minGapDsReadToWait + 1, fence)}
    groups, groupCells = [], []
    for c in range(len(cells)):
        high = ends[c] - 1 - minGapDsReadToWait
        runs = {}
        for (_mid, inst), floor in zip(readPaths[c], floors[c]):
            runs[floor] = runs.get(floor, 0) + _isDsRead(inst)
        for low, count in runs.items():
            if count:
                groups.append(([g for g in eligible if low <= g <= high
                                and g not in nearFence], count))
                groupCells.append(c)
    plan = _halfMemoryPlan(eligible, groups, len(bundles),
                           evenLoads=crossCellReads)

    def placeReads(c, targets):
        """One cell's read path from its floor on, inside its own cell
        unless crossCellReads lets it into earlier cells.

        Without targets the reads pack as the cell scheduler packs them,
        which keeps them minGapDsReadToWait MFMAs ahead of the cell's end.
        """
        placer.window = (opened if crossCellReads else cellOpen[c],
                         (ends[c] - 1) * spi - 1)
        savedWait = rules.earliestWaitCntPos
        if c:
            rules.earliestWaitCntPos = (ends[c] - 1) * spi
        remaining = iter(targets or ())
        limit = opened if crossCellReads else cellOpen[c]
        for (mid, inst), floor in zip(readPaths[c], floors[c]):
            if crossCellReads and c:
                limit = max(limit, floor * spi)
            if targets is not None and _isDsRead(inst):
                target = next(remaining, None)
                if target is not None:
                    limit = max(limit, target * spi)
            limit = placer.adjustLimit(limit, inst)
            pos = placer.findSlot(mid, inst, limit)
            if pos is None:
                # A forced read skips the fence rules, so it stays in its cell.
                pos = placer._forceSlot(mid, max(limit, cellOpen[c]), False)
            placer.place(pos, (mid, inst))
            limit = pos + 1
        rules.earliestWaitCntPos = savedWait
        placer.window = None

    readTargets = {}
    if plan is not None:
        for c, targets in zip(groupCells, plan[0]):
            readTargets.setdefault(c, []).extend(targets)
    for c in range(len(cells)):
        if readPaths[c]:
            placeReads(c, readTargets.get(c) if plan is not None else None)

    tailEnd = tailFrom(firstInterval)

    def loadGaps(reads):
        """Gaps after the barrier with this many ds_reads and room for a request."""
        return [
            interval for interval in range(firstInterval, tailEnd)
            if interval not in seams and not shadowReads[interval]
            and sum(map(_isDsRead, intervalInsts(interval))) == reads
            and not any(_isWaitCnt(x) or _isBarrier(x) or _isVALU(x)
                        for x in intervalInsts(interval))
            and len(intervalInsts(interval)) <= spi - 2]

    def evenly(gaps, count):
        return [gaps[index * len(gaps) // count] for index in range(count)]

    # Scalar ALU leave the stream's chain only when no other path of the
    # half shares a register with them; waits and barriers stay ahead of
    # opened or in the seams, which units never take.
    units = _requestUnits(requests)
    if units is not None and any(
            not _mayReorder(a, b, scc=False)
            for isPair, items in units if not isPair
            for _, a in items
            for c in range(len(cells))
            for path in (split[c][0], split[c][1], readPaths[c], split[c][4])
            for _, b in path
            if not (isinstance(b, TextBlock) or _isWaitCnt(b) or _isBarrier(b))):
        units = None
    if units is not None:
        conflict = [[any(not _mayReorder(a, b, scc=False)
                         for _, a in first for _, b in second)
                     for _, second in units] for _, first in units]

    def saluCount(insts):
        return sum(_isScalarAlu(x) or _isM0Update(x) for x in insts)

    def moveScalarUnits():
        """Move every scalar ALU unit of the chained stream to where its
        register dependences on the stream allow.

        The loads keep their chained gaps. In stream order, a unit takes
        the least loaded gap between the stream entries it depends on,
        under _MXFP8_SALU_PER_GAP scalar ALU and away from loads and
        waits, outside the gaps kept for scale refreshes. Returns False
        when a unit finds no run of free slots.
        """
        lifted = {id(inst) for isPair, items in units if not isPair for _, inst in items}
        for slot in placer._placed:
            slot[:] = [item for item in slot if id(item[1]) not in lifted]
        where = {}
        for p, slot in enumerate(placer._placed):
            for item in slot:
                where[id(item[1])] = p
        for u, (isPair, items) in enumerate(units):
            if isPair:
                continue
            low, latest = opened, placer.totalSlots - 1
            for k, (_, others) in enumerate(units):
                spots = [where[id(inst)] for _, inst in others if id(inst) in where]
                if k == u or not spots or not conflict[u][k]:
                    continue
                if k < u:
                    low = max(low, max(spots) + 1)
                else:
                    latest = min(latest, min(spots) - 1)
            high = latest
            best = None
            for gap in range(max(low // spi, firstInterval), high // spi + 1):
                if gap in seams or shadowReads[gap]:
                    continue
                insts = intervalInsts(gap)
                for p in range(max(low, gap * spi),
                               min(high, gap * spi + spi - 1) - len(items) + 2):
                    if all(not placer._placed[p + t] and placer._canPlace(p + t, inst)
                           for t, (_, inst) in enumerate(items)):
                        salu = saluCount(insts) + len(items)
                        key = (salu > _MXFP8_SALU_PER_GAP,
                               any(_isDtlLoad(x) or _isM0Update(x) for x in insts),
                               any(_isWaitCnt(x) or _isBarrier(x) for x in insts),
                               len(insts), salu, gap)
                        if best is None or key < best[0]:
                            best = (key, p)
                        break
            if best is None:
                return False
            for t, item in enumerate(items):
                placer._placed[best[1] + t].append(item)
                where[id(item[1])] = best[1] + t
        placer._firstPos = [None] * len(placer._firstPos)
        placer._lastPos = [None] * len(placer._lastPos)
        for p, slot in enumerate(placer._placed):
            for mid, _inst in slot:
                if placer._firstPos[mid] is None:
                    placer._firstPos[mid] = p
                placer._lastPos[mid] = p
        return True

    def placeRequestsAndOthers(targets):
        placeChained(targets)
        if units is not None:
            chained = ([list(slot) for slot in placer._placed], list(placer._firstPos),
                       list(placer._lastPos))
            if not moveScalarUnits():
                placer._placed = chained[0]
                placer._firstPos, placer._lastPos = chained[1], chained[2]
        for c in range(len(cells)):
            if split[c][4]:
                placer.placePath(split[c][4], startLimit=cellOpen[c])

    def placeChained(targets):
        limit = opened
        for bundle, target in zip(bundles, targets):
            start = max(limit, target * spi)
            # Address updates ahead of a request issue after the previous
            # load, so only m0 and its load wait for the target gap.
            if (rules.dtlDsReadLimit is not None and len(bundle) > 2
                    and _isM0Update(bundle[-2][1])):
                lead, bundle = bundle[:-2], bundle[-2:]
                placer.placePath(lead, startLimit=limit)
                start = max(start, max(placer._lastPos[mid] for mid, _ in lead) + 1)
            placer.placePath(bundle, startLimit=start, atomicDtl=True)
            limit = max(placer._lastPos[mid] for mid, _ in bundle) + 1
        if pending:
            placer.placePath(pending, startLimit=limit)

    def overfullIntervals():
        count = 0
        for begin in range(0, placer.totalSlots, spi):
            insts = [item[1] for slot in placer._placed[begin:begin + spi]
                     for item in slot if not isinstance(item[1], TextBlock)]
            count += sum(_isDtlLoad(inst) for inst in insts) > 1
            count += len(insts) > spi
        return count

    def longestDtlRun():
        run = longest = 0
        for begin in range(0, placer.totalSlots, spi):
            run = run + 1 if placer._intervalHasDtlLoad(begin) else 0
            longest = max(longest, run)
        return longest

    # The joint plan goes first. Otherwise, as in the cell scheduler,
    # requests take the gaps the reads left free and only the ones left
    # over take gaps with one read, then two, under the run cap; then
    # requests are spaced over every gap, with the cap and then without.
    def snapped(targets):
        """Planned load gaps moved to the nearest gaps the reads left free.

        A read path's pointer swaps can take a planned load gap. A load
        takes a gap with one read only when too few free gaps are left.
        Returns (gaps, most reads beside a load), or None."""
        free = set(loadGaps(0))
        pool = sorted(free | set(loadGaps(1)))
        result = []
        for i, target in enumerate(targets):
            ahead = len(targets) - i - 1
            options = [g for g in pool if not result or g > result[-1]]
            options = options[:len(options) - ahead] if ahead else options
            if not options:
                return None
            result.append(min(
                options, key=lambda g: (g not in free, abs(g - target), g)))
        return result, int(any(g not in free for g in result))

    attempts, chosen = [], []
    planned = snapped(plan[1]) if plan is not None and bundles else None
    if planned is not None:
        attempts.append((planned[0], planned[1], True))
    for reads in range(_MXFP8_DATA_DS_READ_OVERFLOW + 1) if bundles else ():
        gaps, need = loadGaps(reads), len(bundles) - len(chosen)
        if len(gaps) >= need:
            attempts.append((sorted(chosen + evenly(gaps, need)), reads, True))
            break
        chosen += gaps
    open_ = [g for g in range(firstInterval, max(intervals, firstInterval + 1))
             if g not in seams and (g >= intervals or not shadowReads[g])] or [firstInterval]
    spaced = evenly(open_, len(bundles)) if bundles else []
    attempts += [(spaced, None, True), (spaced, None, False)]
    saved = ([list(slot) for slot in placer._placed], list(placer._firstPos),
             list(placer._lastPos), dict(rules.__dict__))
    before = overfullIntervals()

    def attempt(targets, readLimit, capped):
        placer._placed = [list(slot) for slot in saved[0]]
        placer._firstPos, placer._lastPos = list(saved[1]), list(saved[2])
        rules.__dict__.update(saved[3])
        rules.dtlDsReadLimit = readLimit
        if capped and dtlRun not in placer._validators:
            placer._validators.append(dtlRun)
        if not capped and dtlRun in placer._validators:
            placer._validators.remove(dtlRun)
        placeRequestsAndOthers(targets)

    # The first attempt that keeps the rules wins. When none does, the
    # half is too dense to place jointly; its cells keep their own
    # schedules, which measure faster there than any joint packing.
    for targets, readLimit, capped in attempts:
        attempt(targets, readLimit, capped)
        if capped and overfullIntervals() <= before and (
                readLimit is None or longestDtlRun() <= _MXFP8_MAX_DTL_RUN):
            break
    else:
        return None
    _attachComments(placer, anchors)

    sequence = [item for item in split[0][1]] + [(None, mfmas[0])]
    scheduled = Module()
    for _, inst in split[0][1]:
        scheduled.add(inst)
    scheduled.add(mfmas[0])
    mfmaCell = [c for c in range(len(cells)) for _ in range(ends[c] - starts[c])]
    for i in range(intervals):
        placed = [item for slot in placer._placed[i * spi:(i + 1) * spi]
                  for item in slot]
        c = mfmaCell[i + 1]
        if c != mfmaCell[i] and i not in seams:
            for item in placed:
                scheduled.add(item[1])
            if c - 1 < len(cellComments):
                scheduled.add(cellComments[c - 1])
        else:
            if c != mfmaCell[i] and c - 1 < len(cellComments):
                scheduled.add(cellComments[c - 1])
            for item in placed:
                scheduled.add(item[1])
        sequence += placed + [(None, mfmas[i + 1])]
        scheduled.add(mfmas[i + 1])
    for mid, inst in placer.leftovers:
        scheduled.add(inst)
        sequence.append((mid, inst))

    mfmaOf = {id(m): c for c in range(len(cells)) for m in mfmas[starts[c]:ends[c]]}
    cellOf = dict(cellOf)
    keyed = []
    for mid, inst in sequence:
        if mid is None:
            mid = ("mfma", id(inst))
            cellOf[mid] = mfmaOf[id(inst)]
        keyed.append((mid, inst))
    if not _halfCellOrderSafe(keyed, cellOf, orders, modules):
        return None
    if crossCellReads:
        _relaxCrossedFences(
            keyed, cellOf,
            {id(inst): c for c in seams.values() for _, inst in split[c][1]},
            [] if relaxedFences is None else relaxedFences)

    bufLoadCount = 0
    for inst in scheduled.flatitems():
        if _isBufferLoad(inst):
            bufLoadCount += 1
        elif _isWaitCnt(inst) and inst.vlcnt >= 0:
            if getattr(inst, "adjustVmcnt", True):
                inst.vlcnt += bufLoadCount
    return scheduled


def _spreadUnitsOverReads(items):
    """Spread a section's buffer_loads, each with the setup before it, evenly
    over its ds_reads.  Reads and loads each keep their own order, so wait
    counts hold; what follows the last load stays at the end.  Returns None
    if the section has fewer than two loads, no reads, or a ds_read inside a
    load's setup, whose order against the other reads the spreading would
    not keep."""
    reads, units, unit = [], [], []
    for item in items:
        if _isDsRead(item[1]) and not unit:
            reads.append(item)
            continue
        unit.append(item)
        if _isBufferLoad(item[1]):
            if any(_isDsRead(x) for _, x in unit):
                return None
            units.append(unit)
            unit = []
    if len(units) < 2 or not reads:
        return None
    # Unit u goes after read floor(u * len(reads) / len(units)).
    after = [[] for _ in reads]
    for u, unitItems in enumerate(units):
        after[u * len(reads) // len(units)].extend(unitItems)
    return [item for r, tail in zip(reads, after) for item in [r] + tail] + unit


def _interleaveReadsAndLoads(pathInsts):
    """Interleave a split or staged slot's ds_reads with its buffer_loads.

    From the slot's first LR to the next waitcnt (the gate in front of its
    remaining GRs, if any) sit only the slot's LRs and the GRs issued ahead
    of them (LogicalScheduler._markIssueEarly), which touch disjoint LDS.
    A staged slot (LogicalScheduler._chainStaged) also opens a later section
    with a barrier, its ring GRs, then the LRs behind them.  Each such
    section's loads are spread over its reads (_spreadUnitsOverReads).
    Returns None if the path has no such section.
    """
    insts = [inst for _, inst in pathInsts]
    start = next((i for i, x in enumerate(insts) if _isDsRead(x)), None)
    if start is None:
        return None
    bounds = [i for i in range(start, len(insts)) if _isWaitCnt(insts[i])] + [len(insts)]
    result, changed = list(pathInsts[:start]), False
    sectionStart = start
    for end in bounds:
        items = pathInsts[sectionStart:end]
        body = 0
        if sectionStart != start:
            # A later section: its opening wait and barrier stay in front.
            while body < len(items) and (_isWaitCnt(items[body][1]) or _isBarrier(items[body][1])):
                body += 1
            if not any(_isBarrier(inst) for _, inst in items[:body]):
                body = len(items)
        spread = _spreadUnitsOverReads(items[body:])
        if spread is None:
            result.extend(items)
        else:
            result.extend(items[:body] + spread)
            changed = True
        sectionStart = end
    return result if changed else None


def extractPathsFromBeforeDeps(emittedModules) -> Tuple[int, List[List[int]], List[List[int]]]:
    """Extract non-MFMA dependency paths using only EmittedModule.before links.

    Returns:
      (mfmaIdx, paths, preMfmaPaths)
      - mfmaIdx: index of the MFMA emitted module in emittedModules
      - paths: list of non-MFMA module-index paths to interleave between MFMAs
      - preMfmaPaths: paths that must be emitted before the first MFMA
        (reachable from the MFMA's before link)
    """
    idToIdx = {em.moduleId: i for i, em in enumerate(emittedModules)}
    n = len(emittedModules)

    mfmaModuleIds = [i for i, em in enumerate(emittedModules) if em.opType == "mfma"]
    assert len(mfmaModuleIds) == 1, "extractPathsFromBeforeDeps expects exactly one MFMA emitted module"
    mfmaIdx = mfmaModuleIds[0]
    nonMfmaIds = [i for i in range(n) if i != mfmaIdx]
    nonMfmaSet = set(nonMfmaIds)

    # Identify the non-MFMA module the MFMA depends on (if any).
    mfmaBefore = emittedModules[mfmaIdx].before
    preMfmaTarget = None
    if mfmaBefore is not None:
        bi = idToIdx.get(mfmaBefore)
        if bi is not None and bi in nonMfmaSet:
            preMfmaTarget = bi

    # Each non-MFMA module has at most one predecessor (its `before` link), but a
    # predecessor may be referenced by more than one child (e.g. single-partition
    # PGR2+PLR0, where the MFMA's wait_lr and the GR-prefetch LDS-swap chain both
    # depend on the same local read). The downstream slot placer requires simple
    # linear chains, so at a branch point only ONE child may continue the chain;
    # the others must start their own paths.
    #
    # Crucially, keep the branch that leads to the MFMA's dependency
    # (preMfmaTarget) attached, so that branch — and only that branch — is
    # classified pre-MFMA. The other branches (notably the GR-prefetch
    # buffer_loads, which the MFMA does NOT depend on) are detached into their own
    # regular paths so `spreadBufferLoads` can interleave them across the MFMA
    # stream. The real wait/barrier instructions inside each branch still enforce
    # the LDS read-before-write ordering at runtime, so detaching only drops a
    # scheduling hint, not a correctness guarantee.
    raw_pred: List[int] = [-1 for _ in range(n)]
    children_of: List[List[int]] = [[] for _ in range(n)]
    for i in nonMfmaIds:
        b = emittedModules[i].before
        if b is not None:
            bi = idToIdx.get(b)
            if bi is not None and bi != i and bi in nonMfmaSet:
                raw_pred[i] = bi
                children_of[bi].append(i)

    # For each node on preMfmaTarget's ancestor chain, record which child
    # continues toward the target so we keep that branch attached.
    preferredChild = {}
    if preMfmaTarget is not None:
        c = preMfmaTarget
        guard = 0
        while raw_pred[c] != -1 and guard < n:
            preferredChild[raw_pred[c]] = c
            c = raw_pred[c]
            guard += 1

    pred: List[int] = [-1 for _ in range(n)]
    child: List[int] = [-1 for _ in range(n)]
    for p in nonMfmaIds:
        kids = children_of[p]
        if not kids:
            continue
        primary = preferredChild.get(p, kids[0])
        if primary not in kids:
            primary = kids[0]
        # Only the primary child continues p's chain; others become path heads
        # (their pred stays -1), detaching those subtrees into separate paths.
        child[p] = primary
        pred[primary] = p

    def _findHead(mid: int) -> int:
        cur = mid
        seen = [False for _ in range(n)]
        while pred[cur] != -1 and not seen[cur]:
            seen[cur] = True
            cur = pred[cur]
        return cur

    def _walkFromHead(head: int, used: List[bool]) -> List[int]:
        order: List[int] = []
        localSeen = [False for _ in range(n)]
        cur = head
        while cur != -1 and not used[cur] and not localSeen[cur]:
            order.append(cur)
            localSeen[cur] = True
            cur = child[cur]
        return order

    used = [False for _ in range(n)]
    paths: List[List[int]] = []
    for mid in nonMfmaIds:
        if used[mid]:
            continue
        head = _findHead(mid)
        order = _walkFromHead(head, used)
        assert order, f"extractPathsFromBeforeDeps produced empty path for module {mid}"
        for i in order:
            used[i] = True
        paths.append(order)

    # Separate paths that the MFMA depends on (must go before first MFMA).
    preMfmaPaths: List[List[int]] = []
    regularPaths: List[List[int]] = []
    for path in paths:
        if preMfmaTarget is not None and preMfmaTarget in path:
            preMfmaPaths.append(path)
        else:
            regularPaths.append(path)

    return mfmaIdx, regularPaths, preMfmaPaths


def instructionScheduleHalf(
        emittedLists, minGapDsReadToWait=_MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT,
        mfmaBase: int = 0, scaleShadows=None,
        cellComments=(), *, followerSlots, relaxedFences=None):
    """Schedule a group of half-disjoint MXFP8 cells that issue back to back.

    The group is the partition cells of one half in the bodies that
    schedule a half together (the main loop and its NGLL copies). In the
    other exit bodies (NLL_C*, NGLL_C*_INIT, NLL_C*_FUSED) it is the two
    cells of a partition split at a balanced read's consumer
    (LogicalScheduler._splitBalancedCells).

    emittedLists holds each cell's emitted modules in issue order and
    cellComments the marker ahead of every cell after the first. The
    group is scheduled as one cell (_scheduleHalfDisjointHalf), with reads
    free to move into earlier cells and then without, or each cell on its
    own as instructionSchedule would; the schedule estimated to run
    closest to the MFMA cadence (_issueExcess) wins.
    The C0-entry scale refreshes the winner reserves leave ``scaleShadows``.
    The local-read drains the winner relaxed are appended to ``relaxedFences``
    for dropRelaxedFencesThatRetireNothing.
    """
    cells = []
    for emitted in emittedLists:
        mfmaIdx, pathOrders, preMfmaOrders = extractPathsFromBeforeDeps(emitted)
        mfmas = [
            inst for inst in emitted[mfmaIdx].instructions
            if isinstance(inst, (MFMAInstruction, MXMFMAInstruction))]
        cells.append((emitted, pathOrders, preMfmaOrders, mfmas))
    # The schedulers add the loads ahead of a VMEM wait to its count, and
    # relax the local-read drains reads were moved ahead of.
    waits = [inst for emitted in emittedLists for em in emitted
             for inst in em.instructions if _isWaitCnt(inst)]
    counts = [(inst.vlcnt, inst.dscnt) for inst in waits]

    def restoreCounts():
        for inst, (vlcnt, dscnt) in zip(waits, counts):
            inst.vlcnt, inst.dscnt = vlcnt, dscnt

    def joint(crossCellReads, shadows, relaxed):
        if not all(_isMx8Schedule(cell[3]) for cell in cells):
            return None
        return _scheduleHalfDisjointHalf(
            cells, minGapDsReadToWait, mfmaBase,
            shadows, cellComments, crossCellReads, followerSlots=followerSlots,
            relaxedFences=relaxed)

    def alone(shadows, relaxed):
        result = Module()
        base = mfmaBase
        for c, cell in enumerate(cells):
            if c:
                result.add(cellComments[c - 1])
            result.add(_scheduleHalfDisjointCell(
                *cell, minGapDsReadToWait, base, shadows,
                followerSlots=followerSlots))
            base += len(cell[3])
        return result

    # In order of preference on equal cost. Each build reserves from its
    # own copy of the refreshes.
    builds = [lambda shadows, relaxed: joint(True, shadows, relaxed),
              lambda shadows, relaxed: joint(False, shadows, relaxed), alone]
    best = None
    for index, build in enumerate(builds):
        restoreCounts()
        shadows = None if scaleShadows is None else list(scaleShadows)
        relaxed = []
        scheduled = build(shadows, relaxed)
        if scheduled is None:
            continue
        cost = _issueExcess(_moduleGaps(scheduled))
        if best is None or cost < best[0]:
            best = (cost, index, scheduled, shadows, relaxed)
    _cost, index, scheduled, shadows, relaxed = best
    if index != len(builds) - 1:
        restoreCounts()
        shadows = None if scaleShadows is None else list(scaleShadows)
        relaxed = []
        scheduled = builds[index](shadows, relaxed)
    if scaleShadows is not None:
        scaleShadows[:] = shadows
    if relaxedFences is not None:
        relaxedFences.extend(relaxed)
    return scheduled


def instructionSchedule(emittedModules, multiDU: bool = False,
                      minGapDsReadToWait=_MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT,
                      partitionPrefetch: bool = False,
                      mfmaBase: int = 0,
                      halfDisjoint: bool = False,
                      scaleShadows=None,
                      followerSlots=None):
    """Interleave non-MFMA instructions between MFMAs using 2 slots/interval.

    Rules (shared):
      - MFMA order is preserved.
      - Between two adjacent MFMAs there are 2 placement slots.
      - At most one ds_read (LocalReadInstruction) per interval.
      - Before dependencies are respected at module order level.
      - Minimm distance between ds_read and it waitcnt (hardcoded for now)
      - Module-internal instruction order is preserved.
      - GR path is spread as much as possible across remaining valid slots.

    When multiDU is False (single-DU / legacy path):
      - LR path containing a WAIT_GR is packed from the end backwards.

    When multiDU is True (MX multi-DU path):
      - LR path containing a WAIT_GR is placed forward (wait_gr → sync → LR insts).
      - wait_gr+barrier stay contiguous; GR m0/buffer_load defer until that path's
        post-barrier ds_reads complete.

      TODO : To be tested on multi-partition setup.
    """
    if not emittedModules:
        return Module()

    isMFMA = lambda x: isinstance(x, (MFMAInstruction, MXMFMAInstruction))
    n = len(emittedModules)

    mfmaIdx, pathOrders, preMfmaOrders = extractPathsFromBeforeDeps(emittedModules)
    mfmas = [x for x in emittedModules[mfmaIdx].instructions if isMFMA(x)]
    if (halfDisjoint and partitionPrefetch and not multiDU
            and _isMx8Schedule(mfmas)):
        if followerSlots is None:
            raise ValueError("a half-disjoint cell needs followerSlots (mxFollowerSlots)")
        return _scheduleHalfDisjointCell(
            emittedModules, pathOrders, preMfmaOrders, mfmas,
            minGapDsReadToWait, mfmaBase, scaleShadows,
            followerSlots=followerSlots)

    def _emitPreMfma(result):
        for order in preMfmaOrders:
            for mid in order:
                for inst in emittedModules[mid].instructions:
                    result.add(inst)

    # Single MFMA: no slots to interleave into — emit preMfma, MFMA, then paths.
    if len(mfmas) < 2:
        result = Module()
        _emitPreMfma(result)
        for m in mfmas:
            result.add(m)
        for order in pathOrders:
            for mid in order:
                for inst in emittedModules[mid].instructions:
                    result.add(inst)
        return result

    paths = _classifyPaths(pathOrders, emittedModules)
    rules = _SchedulingRules(totalSlots=(len(mfmas) - 1) * 2,
                             minGapDsReadToWait=minGapDsReadToWait)
    base_validators = [rules.oneDsReadPerInterval, rules.minGapDsReadBeforeWait,
                       rules.minGapDsReadToWait, rules.noM0WithBufferLoad]
    base_adjusters = [rules.spreadBufferLoads]
    if multiDU:
        base_validators.append(rules.grAfterWaitGrDsReads)
        base_adjusters.insert(0, rules.deferGrAfterWaitGrDsReads)
    placer = _SlotPlacer(
        len(mfmas) - 1, n, pathOrders,
        validators=base_validators,
        adjusters=base_adjusters,
        reverseAdjusters=[rules.spreadBufferLoadsReverse],
        onPlace=rules.trackPlacement)

    for order, hasWaitGR in paths:
        if not order:
            continue
        reverse = (not multiDU) and hasWaitGR
        pathInsts = _flattenPath(order, emittedModules, reverse=reverse)
        rules.resetPath()
        spread = {}
        grs = [emittedModules[mid].source for mid in order if emittedModules[mid].opType == "gr"]
        if not hasWaitGR:
            rules.setupBufLoadSpreading(placer, pathInsts, order)
        elif reverse and any(gr.issueEarly or gr.staged for gr in grs):
            # Split and staged ring and cacheline-image slots
            # (LogicalScheduler._markIssueEarly, _chainStaged).
            mixed = _interleaveReadsAndLoads(pathInsts[::-1])
            if mixed is not None:
                pathInsts = mixed[::-1]
                rules.setupBufLoadSpreadingReverse(placer, pathInsts)
            spread = dict(keepPairs=True, pathOrderOnly=mixed is not None)
        placer.placePath(pathInsts, reverse=reverse, multiDU=multiDU, **spread)
        if multiDU and hasWaitGR:
            rules.setPostWaitGrDsReadFence(placer)

    scheduled = Module()
    _emitPreMfma(scheduled)
    scheduled.add(placer.assemble(mfmas))

    # Post-pass: adjust vmcnt of any SWaitCnt to account for buffer_loads
    # that the scheduler placed before it within this subIterK.
    bufLoadCount = 0
    for inst in scheduled.flatitems():
        if _isBufferLoad(inst):
            bufLoadCount += 1
        elif _isWaitCnt(inst) and inst.vlcnt >= 0:
            if getattr(inst, 'adjustVmcnt', True):
                inst.vlcnt += bufLoadCount

    return scheduled
