# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from rocisa.container import sgpr, vgpr, SMEMModifiers, GLOBALModifiers, EXEC, VCC
from rocisa.code import Label
from rocisa.enum import CacheScope
from rocisa.instruction import (
    VAddU32, VAddCOU32, VAddCCOU32, VLShiftLeftB32, VCmpGtU32, VMovB32, VReadfirstlaneB32,
    GlobalStoreB32, GlobalStoreB64, GlobalStoreB128,
    GlobalAtomicCmpswapB64Saddr, GlobalAtomicMaxU64Saddr,
    SMovB32, SMovB64, SLoadB64, SLoadB128,
    SAddU32, SAddCU32, SSubU32, SSubBU32, SMinU32,
    SAndB32, SLShiftRightB32,
    SCmpEQU32, SCmpEQU64, SCmpLeU32, SCmpLtU32, SCmpLgU32,
    SCBranchSCC0, SCBranchSCC1, SBranch,
    SWaitCnt, SSleep,
    SStoreB32, SStoreB64, SStoreB128, SAtomicCmpswapX2, SAtomicUmaxX2,
)


# 256 KB SDMA ring, matching client/include/SdmaQueue.hpp SDMA_QUEUE_SIZE. Power of
# two => wrapping is an AND mask, never a divide; under 4 GiB => a wrapped index
# fits the low dword and its high dword is always 0.
SDMA_QUEUE_SIZE = 256 * 1024
assert (SDMA_QUEUE_SIZE & (SDMA_QUEUE_SIZE - 1)) == 0, "ring size must be a power of two"

# One kernarg group per peer: everything a work-group needs for the peer it
# talks to, so the group base is computed once and every field is an immediate
# offset off it. Signature.py builds the segment slots from this same tuple, so
# the offsets below cannot drift from the layout.
FUSED_A2A_PEER_FIELDS = ("flagPtr", "bufPtr", "queueBuf", "rptr", "wptr", "doorbell")
PEER_GROUP_BYTES      = len(FUSED_A2A_PEER_FIELDS) * 8

OFF_flagPtr  = 8 * FUSED_A2A_PEER_FIELDS.index("flagPtr")   # flag array, indexed by source rank
OFF_bufPtr   = 8 * FUSED_A2A_PEER_FIELDS.index("bufPtr")    # GemmA2A recv buffer; A2AGemm peer B, own gathered
OFF_queueBuf = 8 * FUSED_A2A_PEER_FIELDS.index("queueBuf")  # ring base
OFF_rptr     = 8 * FUSED_A2A_PEER_FIELDS.index("rptr")      # hardware read pointer
OFF_wptr     = 8 * FUSED_A2A_PEER_FIELDS.index("wptr")      # hardware write pointer
OFF_doorbell = 8 * FUSED_A2A_PEER_FIELDS.index("doorbell")

assert OFF_doorbell == OFF_wptr + 8, "submitPacket's x4 load needs wptr then doorbell"
assert OFF_wptr == OFF_rptr + 8, "emitSeedCursorsAndCache's x4 load needs rptr then wptr"
assert OFF_bufPtr == OFF_flagPtr + 8, "the SDMA loader's x4 needs flagPtr then bufPtr"

# Cursor pair, at the front of this device's counter buffer; the caller passes
# the block base and its queue's byte offset (client/src/DeviceContext.cpp).
CUR_cachedWptr    = 0  # producer reservation cursor (CAS target)
CUR_committedWptr = 8  # commit-serialization cursor
CURSOR_PAIR_BYTES = 16

def peerLoad(groupImm, cls, dst, peerGroupS, fieldOff, comment):
    """SLoad of one peer-group field: KernArgAddress + peerGroup + immediate."""
    imm = groupImm + fieldOff
    assert imm != 0, "peer-group load immediate must be nonzero"
    return cls(dst=dst, base=sgpr("KernArgAddress", 2), soffset=sgpr(peerGroupS),
               smem=SMEMModifiers(offset=imm), comment=comment)

class SdmaRingEmitter:
    """Packet-independent SDMA ring producer, emitted as rocisa Modules.

    Persistent per-producer state lives in caller-owned SGPRs:
      * peerGroup (1 SGPR): this peer's group offset, rank*PEER_GROUP_BYTES,
        used as the SOFFSET of every peer-group load.
      * cursorBase (2 SGPRs) + cursorOff (1 SGPR): the counter-block base and
        this peer's byte offset into the leading cursor region, passed as SBASE
        and SOFFSET. cursorBase is 2-ALIGNED, and the pair it addresses is
        8-byte aligned in memory for the 64-bit atomics.
      * cachedHwReadIdx (2 SGPRs): the private room-check cache. The caller
        seeds it ONCE at setup with emitSeedCursorsAndCache(); this emitter refreshes
        it in-register and NEVER stores it back to memory.

    On gfx1250 the ring, cursor and doorbell writes are VMEM from the active
    lanes, and polls are s_loads with a scope.
    """

    def __init__(self, queueSize: int = SDMA_QUEUE_SIZE, groupImm: int = 0, gfx1250: bool = False):
        assert (queueSize & (queueSize - 1)) == 0, "ring size must be a power of two"
        self.queueSize = queueSize
        self.ringMask  = queueSize - 1
        # Segment base, folded into every peer-group load's immediate.
        self.groupImm  = groupImm
        self.gfx1250   = gfx1250

    def _peerLoad(self, cls, dst, peerGroupS, fieldOff, comment):
        return peerLoad(self.groupImm, cls, dst, peerGroupS, fieldOff, comment)

    def _pollSmem(self, scope, offset=0):
        if self.gfx1250:
            return SMEMModifiers(scope=scope, offset=offset)
        return SMEMModifiers(glc=True, offset=offset)

    @staticmethod
    def sysModifier(gfx1250, offset=0, isStore=True):
        """GLOBAL modifiers of a system-scope access."""
        if gfx1250:
            return GLOBALModifiers(offset=offset, scope=CacheScope.SCOPE_SYS)
        return GLOBALModifiers(offset=offset, glc=True, slc=True, isStore=isStore)

    def _emitAtomicU64(self, module, w, cls, dstS, baseS, offS, offset, dataS, dataDwords, comment):
        """dstS (2 SGPRs) = pre-op of a returning 64-bit global atomic at
        baseS + offS + offset, with dataDwords of data from dataS. Needs a single
        active lane."""
        vOff  = w.vgprPool.checkOut(1, tag="sdma_atomic_off")
        vData = w.vgprPool.checkOutAligned(dataDwords, 2, tag="sdma_atomic_data")
        vRet  = w.vgprPool.checkOutAligned(2, 2, tag="sdma_atomic_ret")
        module.add(VMovB32(dst=vgpr(vOff), src=sgpr(offS), comment="cursor pair offset"))
        for i in range(dataDwords):
            module.add(VMovB32(dst=vgpr(vData + i), src=sgpr(dataS + i), comment="atomic data[%d]" % i))
        module.add(cls(dst=vgpr(vRet, 2), vaddr=vgpr(vOff), data=vgpr(vData, dataDwords),
                       saddr=sgpr(baseS, 2),
                       modifier=GLOBALModifiers(offset=offset, scope=CacheScope.SCOPE_DEV),
                       comment=comment))
        module.add(SWaitCnt(vlcnt=0, comment="wait atomic return"))
        module.add(VReadfirstlaneB32(dst=sgpr(dstS), src=vgpr(vRet), comment="pre-op lo"))
        module.add(VReadfirstlaneB32(dst=sgpr(dstS + 1), src=vgpr(vRet + 1), comment="pre-op hi"))
        w.vgprPool.checkIn(vRet)
        w.vgprPool.checkIn(vData)
        w.vgprPool.checkIn(vOff)

    def _emitStoreU64(self, module, w, srcS, baseS, offS, offset, comment):
        """Global store of the 2-SGPR value srcS at baseS (+ offS) + offset."""
        vOff  = w.vgprPool.checkOut(1, tag="sdma_store_off")
        vData = w.vgprPool.checkOutAligned(2, 2, tag="sdma_store_data")
        if offS is None:
            module.add(VMovB32(dst=vgpr(vOff), src=0, comment="no lane offset"))
        else:
            module.add(VMovB32(dst=vgpr(vOff), src=sgpr(offS), comment="cursor pair offset"))
        module.add(VMovB32(dst=vgpr(vData), src=sgpr(srcS), comment="store data lo"))
        module.add(VMovB32(dst=vgpr(vData + 1), src=sgpr(srcS + 1), comment="store data hi"))
        module.add(GlobalStoreB64(vaddr=vgpr(vOff), src=vgpr(vData, 2), saddr=sgpr(baseS, 2),
                                  modifier=self.sysModifier(self.gfx1250, offset), comment=comment))
        w.vgprPool.checkIn(vData)
        w.vgprPool.checkIn(vOff)

    # ---- room check -------------------------------------------------------

    def _emitRoomCheck(self, module, w, cachedHwReadIdxS, uptoIdxS, tmpPairS, what):
        """SCC = ((upto - cachedHwReadIndex) < queueSize). Registers only.

        Both exits leave SCC correct: the high-dword branch is taken exactly
        when SCC is already 0, and the fall-through path ends on the compare
        that decides it. There is no s_cmp_lt_u64 -- gfx950 has only the u64
        equality forms -- hence the split; and queueSize is under 2^32, so any
        nonzero high dword already means no room.
        """
        noRoom = Label(w.labels.getNameInc("sdma_roomcheck_no"), "RoomCheck: gap >= 2^32, SCC already 0")
        module.add(SSubU32(dst=sgpr(tmpPairS + 0), src0=sgpr(uptoIdxS + 0),
                           src1=sgpr(cachedHwReadIdxS + 0),
                           comment="RoomCheck: %s (lo)" % what))
        module.add(SSubBU32(dst=sgpr(tmpPairS + 1), src0=sgpr(uptoIdxS + 1),
                            src1=sgpr(cachedHwReadIdxS + 1),
                            comment="RoomCheck: %s (hi, borrow)" % what))
        module.add(SCmpEQU32(src0=sgpr(tmpPairS + 1), src1=0, comment="diff hi == 0? (gap < 2^32)"))
        module.add(SCBranchSCC0(labelName=noRoom.getLabelName(), comment="hi != 0 -> no room, SCC=0"))
        module.add(SCmpLtU32(src0=sgpr(tmpPairS + 0), src1=self.queueSize,
                             comment="SCC = diff < queueSize? (room)"))
        module.add(noRoom)

    def emitRefreshCache(self, module, w, peerGroupS, cachedHwReadIdxS):
        """cachedHwReadIdx = *rptr, re-read past the caches with glc.

        Emits only s_load and s_waitcnt, neither of which writes SCC, so a room
        check on either side of this keeps its answer.

        The load lands STRAIGHT IN the caller's private pair: it is the refresh,
        so there is nothing to relay.
        """
        rptrPtrS = w.sgprPool.checkOutAligned(2, 2, tag="sdma_cw_rptrPtr", preventOverflow=False)
        module.add(self._peerLoad(SLoadB64, sgpr(rptrPtrS, 2), peerGroupS, OFF_rptr,
                                  "load rptr pointer"))
        module.add(SWaitCnt(kmcnt=0, comment="wait rptr pointer load"))
        module.add(SLoadB64(dst=sgpr(cachedHwReadIdxS, 2), base=sgpr(rptrPtrS, 2),
                            soffset=hex(0), smem=self._pollSmem(CacheScope.SCOPE_SYS),
                            comment="cachedHwReadIndex = hardware rptr"))
        module.add(SWaitCnt(kmcnt=0, comment="wait rptr load"))
        w.sgprPool.checkIn(rptrPtrS)

    # ---- cursor lazy-init --------------------------------------------------

    def emitSeedCursorsAndCache(self, module, w, peerGroupS, cursorBaseS, cursorOffS,
                                cachedHwReadIdxS):
        """Raise cachedWptr to at least the hardware write pointer, and
        committedWptr too, but only when cachedWptr was below it; seed
        cachedHwReadIdx as emitRefreshCache does.

        MUST be emitted before the reserve loop: once a producer has reserved
        from a cursor that is too low, the damage is done.

        The trailing s_waitcnt is not optional: the reserve loop reads the same
        cursor, and SMEM ops are not ordered against each other without it.
        """
        skipLabel = Label(w.labels.getNameInc("sdma_lazy_skip_commit"),
                          "LazyInit: cachedWptr already >= hwWptr, leave committedWptr")
        ptrsS   = w.sgprPool.checkOutAligned(4, 4, tag="sdma_seed_ptrs", preventOverflow=False)
        hwWptrS = w.sgprPool.checkOutAligned(2, 2, tag="sdma_seed_hwWptr", preventOverflow=False)
        module.add(self._peerLoad(SLoadB128, sgpr(ptrsS, 4), peerGroupS, OFF_rptr,
                                  "load rptr, wptr pointers"))
        module.add(SWaitCnt(kmcnt=0, comment="wait rptr, wptr pointer load"))
        module.add(SLoadB64(dst=sgpr(hwWptrS, 2), base=sgpr(ptrsS + (OFF_wptr - OFF_rptr) // 4, 2),
                            soffset=hex(0), smem=self._pollSmem(CacheScope.SCOPE_SYS),
                            comment="hwWptr = *wptr (glc: past the caches)"))
        module.add(SLoadB64(dst=sgpr(cachedHwReadIdxS, 2), base=sgpr(ptrsS, 2),
                            soffset=hex(0), smem=self._pollSmem(CacheScope.SCOPE_SYS),
                            comment="cachedHwReadIndex = hardware rptr"))
        module.add(SWaitCnt(kmcnt=0, comment="wait hwWptr, rptr loads"))
        # ptrsS is dead past the loads above; it takes the pre-op cachedWptr.
        oldS = ptrsS
        if self.gfx1250:
            self._emitAtomicU64(module, w, GlobalAtomicMaxU64Saddr, oldS, cursorBaseS, cursorOffS,
                                CUR_cachedWptr, hwWptrS, 2,
                                "old = cachedWptr; cachedWptr = max(cachedWptr, hwWptr)")
        else:
            module.add(SMovB64(dst=sgpr(oldS, 2), src=sgpr(hwWptrS, 2), comment="SDATA in = hwWptr"))
            module.add(SAtomicUmaxX2(dst=sgpr(oldS, 2), base=sgpr(cursorBaseS, 2),
                                     soffset=sgpr(cursorOffS),
                                     smem=SMEMModifiers(glc=True, offset=CUR_cachedWptr),
                                     comment="old = cachedWptr; cachedWptr = max(cachedWptr, hwWptr)"))
            module.add(SWaitCnt(kmcnt=0, comment="wait cachedWptr pre-op"))
        module.add(SSubU32(dst=sgpr(oldS + 0), src0=sgpr(oldS + 0), src1=sgpr(hwWptrS + 0),
                           comment="old - hwWptr (lo)"))
        module.add(SSubBU32(dst=sgpr(oldS + 1), src0=sgpr(oldS + 1), src1=sgpr(hwWptrS + 1),
                            comment="old - hwWptr (hi, borrow): SCC = old < hwWptr"))
        module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(),
                                comment="old >= hwWptr -> leave committedWptr"))
        if self.gfx1250:
            self._emitAtomicU64(module, w, GlobalAtomicMaxU64Saddr, hwWptrS, cursorBaseS, cursorOffS,
                                CUR_committedWptr, hwWptrS, 2,
                                "committedWptr = max(committedWptr, hwWptr)")
        else:
            module.add(SAtomicUmaxX2(dst=sgpr(hwWptrS, 2), base=sgpr(cursorBaseS, 2),
                                     soffset=sgpr(cursorOffS),
                                     smem=SMEMModifiers(offset=CUR_committedWptr),
                                     comment="committedWptr = max(committedWptr, hwWptr)"))
            module.add(SWaitCnt(kmcnt=0, comment="committedWptr raised"))
        module.add(skipLabel)
        w.sgprPool.checkIn(hwWptrS)
        w.sgprPool.checkIn(ptrsS)

    @staticmethod
    def emitClearCursors(module, w, cursorBaseS, regionBytes):
        """Zero [0, regionBytes) at cursorBase."""
        if w.states.version[:2] == (12, 5):
            vZero = w.vgprPool.checkOutAligned(5, 4, tag="fusedA2A_cursorZero")
            for i in range(5):
                module.add(VMovB32(dst=vgpr(vZero + i), src=0,
                                   comment="fused-A2A: zero pattern and offset for the cursor region"))
            for off in range(0, regionBytes, 16):
                module.add(GlobalStoreB128(vaddr=vgpr(vZero + 4), src=vgpr(vZero, 4),
                                           saddr=sgpr(cursorBaseS, 2),
                                           modifier=GLOBALModifiers(offset=off, scope=CacheScope.SCOPE_DEV),
                                           comment="fused-A2A: clear SDMA cursors [%d:%d)" % (off, off + 16)))
            w.vgprPool.checkIn(vZero)
            return
        zeroS = w.sgprPool.checkOutAligned(4, 4, tag="fusedA2A_cursorZero", preventOverflow=False)
        for i in range(4):
            module.add(SMovB32(dst=sgpr(zeroS + i), src=0,
                               comment="fused-A2A: zero pattern for the cursor region"))
        for off in range(0, regionBytes, 16):
            module.add(SStoreB128(src=sgpr(zeroS, 4), base=sgpr(cursorBaseS, 2), soffset=hex(off),
                                  smem=SMEMModifiers(glc=True),
                                  comment="fused-A2A: clear SDMA cursors [%d:%d)" % (off, off + 16)))
        w.sgprPool.checkIn(zeroS)

    # ---- ReserveQueueSpace (CAS, NOT fetch_add) ----------------------------

    def emitReserveQueueSpace(self, module, w, peerGroupS, cursorBaseS, cursorOffS,
                              cachedHwReadIdxS, sizeInBytes, outCurS, outOffsetS):
        """Reserve `sizeInBytes` in the ring via a compare-exchange loop and
        compute the wrap-padding. outCurS (2 SGPRs) = reserved base index,
        outOffsetS (1 SGPR) = pad bytes, sizeInBytes an immediate or an SGPR.

        MUST be CAS, not fetch_add: the wrap padding depends on the CURRENT
        cur_index, so computing the new index and claiming the slot have to be
        one atomic step, or two producers pad differently and both believe they
        won.

        The seeded compare value is a hint. A stale one loses the first race
        and comes back with the truth, and it cannot wedge the loop either:
        cachedWptr only increases, so a stale seed is smaller, which makes the
        room check more likely to pass rather than less.
        """
        loopLabel  = Label(w.labels.getNameInc("sdma_reserve_loop"), "ReserveQueueSpace: CAS retry loop")
        noPadLabel = Label(w.labels.getNameInc("sdma_reserve_nopad"), "ReserveQueueSpace: no wrap padding")
        doneLabel  = Label(w.labels.getNameInc("sdma_reserve_done"),  "ReserveQueueSpace: reserved")

        wrapS   = w.sgprPool.checkOut(1, tag="sdma_rsv_wrap", preventOverflow=False)
        tmpPair = w.sgprPool.checkOutAligned(2, 2, tag="sdma_rsv_tmp", preventOverflow=False)

        # CAS data block: [0:1]=swap and the pre-op return, [2:3]=compare(cur).
        # 4-ALIGNED for the 4-dword SDATA (see _packetStoreWidths).
        casDataS = w.sgprPool.checkOutAligned(4, 4, tag="sdma_rsv_casData", preventOverflow=False)
        # The new index is accumulated straight into the swap half rather than
        # into its own pair: [0:1] is dead on entry to the loop body, because
        # the retry path copies the pre-op into the compare half before
        # branching back, and the swap value is what the CAS wants there anyway.
        newIdxS = casDataS

        # Seed the compare slot with the current value (see the docstring on why
        # a possibly-stale seed is safe here).
        module.add(SLoadB64(dst=sgpr(casDataS + 2, 2), base=sgpr(cursorBaseS, 2),
                            soffset=sgpr(cursorOffS),
                            smem=self._pollSmem(CacheScope.SCOPE_DEV, CUR_cachedWptr),
                            comment="seed cur = cachedWptr (hint; the CAS self-corrects)"))
        module.add(SWaitCnt(kmcnt=0, comment="wait cachedWptr seed"))

        module.add(loopLabel)
        module.add(SMovB64(dst=sgpr(outCurS, 2), src=sgpr(casDataS + 2, 2),
                           comment="cur = compare slot"))

        # off = 0 by default; if WrapIntoRing(cur)+size > queueSize -> pad tail.
        module.add(SMovB32(dst=sgpr(outOffsetS), src=0, comment="offset = 0 (no pad)"))
        module.add(SAndB32(dst=sgpr(wrapS), src0=sgpr(outCurS + 0), src1=self.ringMask,
                           comment="WrapIntoRing(cur)"))
        module.add(SAddU32(dst=sgpr(tmpPair), src0=sgpr(wrapS), src1=sizeInBytes,
                           comment="WrapIntoRing(cur) + size"))
        module.add(SCmpLeU32(src0=sgpr(tmpPair), src1=self.queueSize,
                             comment="wrap+size <= queueSize? (fits without wrap)"))
        module.add(SCBranchSCC1(labelName=noPadLabel.getLabelName(), comment="fits -> no padding"))
        module.add(SSubU32(dst=sgpr(outOffsetS), src0=self.queueSize, src1=sgpr(wrapS),
                           comment="offset = queueSize - WrapIntoRing(cur) (pad ring tail)"))
        module.add(noPadLabel)

        # new = cur + size + offset (64-bit).
        module.add(SAddU32(dst=sgpr(newIdxS + 0), src0=sgpr(outCurS + 0), src1=sizeInBytes,
                           comment="new lo = cur + size"))
        module.add(SAddCU32(dst=sgpr(newIdxS + 1), src0=sgpr(outCurS + 1), src1=0, comment="new hi (carry)"))
        module.add(SAddU32(dst=sgpr(newIdxS + 0), src0=sgpr(newIdxS + 0), src1=sgpr(outOffsetS),
                           comment="new lo += offset"))
        module.add(SAddCU32(dst=sgpr(newIdxS + 1), src0=sgpr(newIdxS + 1), src1=0, comment="new hi (carry)"))

        # Room for `new`? Check the private cache first; if that says full,
        # re-read the hardware rptr and retest before giving up -- a concurrent
        # consumer may have freed space. Each check leaves its answer in SCC,
        # and nothing between a check and its branch writes SCC.
        haveRoomLabel = Label(w.labels.getNameInc("sdma_rsv_haveroom"),
                              "ReserveQueueSpace: room, go claim the slot")
        self._emitRoomCheck(module, w, cachedHwReadIdxS, newIdxS, tmpPair,
                            "new - cachedHwReadIndex")
        module.add(SCBranchSCC1(labelName=haveRoomLabel.getLabelName(), comment="room via cached index"))
        # ⚠ Reached only when the engine is genuinely a ring behind, so a
        # passing validation run is NOT evidence about these instructions.
        self.emitRefreshCache(module, w, peerGroupS, cachedHwReadIdxS)
        self._emitRoomCheck(module, w, cachedHwReadIdxS, newIdxS, tmpPair,
                            "new - refreshed rptr")
        module.add(SCBranchSCC0(labelName=loopLabel.getLabelName(), comment="still full -> retry"))
        module.add(haveRoomLabel)

        # CAS(cachedWptr, cur -> new): [0:1] already holds new, [2:3] holds cur.
        # casDataS is 4-ALIGNED: [0:1] is the swap value and the pre-op comes
        # back over it, [2:3] is the compare value. glc on an atomic selects
        # return-of-pre-op.
        #
        # An atomic must sit in a single-instruction clause (ISA 8.2); the
        # branch before and the s_waitcnt after keep it alone, so do not let
        # another SMEM op become adjacent. The retry path below rewrites this
        # instruction's own source registers, which that section explicitly
        # permits for an atomic returning its pre-op value.
        if self.gfx1250:
            self._emitAtomicU64(module, w, GlobalAtomicCmpswapB64Saddr, casDataS, cursorBaseS,
                                cursorOffS, CUR_cachedWptr, casDataS, 4,
                                "CAS cachedWptr cur->new, return pre-op")
        else:
            module.add(SAtomicCmpswapX2(
                dst=sgpr(casDataS, 4), base=sgpr(cursorBaseS, 2), soffset=sgpr(cursorOffS),
                smem=SMEMModifiers(glc=True, offset=CUR_cachedWptr),
                comment="CAS cachedWptr cur->new (glc = return pre-op)"))
            module.add(SWaitCnt(kmcnt=0, comment="wait CAS return"))
        # The pre-op memory value comes back in casDataS[0:1]; we won iff it == cur.
        module.add(SCmpEQU64(src0=sgpr(casDataS, 2), src1=sgpr(outCurS, 2),
                             comment="CAS pre-op == cur? (won the slot)"))
        module.add(SCBranchSCC1(labelName=doneLabel.getLabelName(), comment="won -> reserved"))

        # Fell through, so we lost the race. The pre-op value IS the current
        # cur, so move it into the compare slot and go round again. This is the
        # only path that updates cur, which is why the loop body never reloads
        # it.
        module.add(SMovB64(dst=sgpr(casDataS + 2, 2), src=sgpr(casDataS, 2),
                           comment="cur = CAS pre-op (refresh from the failed swap)"))
        module.add(SBranch(labelName=loopLabel.getLabelName(), comment="retry with the refreshed cur"))
        module.add(doneLabel)

        w.sgprPool.checkIn(casDataS)
        w.sgprPool.checkIn(wrapS)
        w.sgprPool.checkIn(tmpPair)

    # ---- placePacket -------------------------------------------------------

    def emitPlacePacket(self, module, w, peerGroupS, packetDwordsS, numDwords,
                        pendingWptrS, offsetS):
        """Write `offsetS` bytes of zero-padding (NOPs) then `numDwords` packet
        dwords into the ring, all with s_store...glc. Advances pendingWptrS
        (2 SGPRs) by offset then by the packet size. `packetDwordsS` is the base
        SGPR of the already-built packet (SdmaPacketEmitter fills it);
        `numDwords` is compile-time. With `offsetS` None there is no padding
        and no label.

        On gfx1250 `packetDwordsS` is a 4-aligned VGPR block, and every active
        lane stores its copy of it at the same ring address.

        BLOCK REUSE. The caller may pass the SAME packetDwordsS block for a
        later packet, but only AFTER this call has emitted the first one's
        stores -- rebuilding it earlier overwrites dwords not yet stored, and
        nothing here would notice.

        What that needs is a CLAUSE BOUNDARY, not an s_waitcnt: a scalar
        store's sources have to survive its clause, not its completion, and the
        rebuild starts with an s_mov, which breaks the clause. A wait here would
        only serialize the submit.
        """
        queueBufPtrS = w.sgprPool.checkOutAligned(2, 2, tag="sdma_pp_qbuf", preventOverflow=False)
        module.add(self._peerLoad(SLoadB64, sgpr(queueBufPtrS, 2), peerGroupS, OFF_queueBuf,
                                  "load queueBuf pointer"))
        module.add(SWaitCnt(kmcnt=0, comment="wait queueBuf pointer load"))

        if self.gfx1250:
            cntS  = w.sgprPool.checkOut(1, tag="sdma_pp_cnt", preventOverflow=False)
            vQBuf = w.vgprPool.checkOutAligned(2, 2, tag="sdma_pp_qbuf")
            vAddr = w.vgprPool.checkOutAligned(2, 2, tag="sdma_pp_addr")
            vZero = w.vgprPool.checkOut(1, tag="sdma_pp_zero")
            module.add(VMovB32(dst=vgpr(vZero), src=0, comment="padding NOP value = 0, lane offset 0"))
            module.add(VMovB32(dst=vgpr(vQBuf), src=sgpr(queueBufPtrS), comment="queueBuf lo"))
            module.add(VMovB32(dst=vgpr(vQBuf + 1), src=sgpr(queueBufPtrS + 1), comment="queueBuf hi"))
        else:
            wrapS   = w.sgprPool.checkOut(1, tag="sdma_pp_wrap", preventOverflow=False)
            cntS    = w.sgprPool.checkOut(1, tag="sdma_pp_cnt", preventOverflow=False)
            # 2-ALIGNED: this pair is the SBASE of every store below (see
            # _emitRingByteAddr).
            addrS   = w.sgprPool.checkOutAligned(2, 2, tag="sdma_pp_addr", preventOverflow=False)
            zeroS   = w.sgprPool.checkOut(1, tag="sdma_pp_zero", preventOverflow=False)
            module.add(SMovB32(dst=sgpr(zeroS), src=0, comment="padding NOP value = 0"))

        # ---- padding: store `offset` bytes of zero at WrapIntoRing(pending). ----
        if offsetS is not None:
            padLoop = Label(w.labels.getNameInc("sdma_pp_padloop"), "placePacket: zero-pad ring tail")
            padDone = Label(w.labels.getNameInc("sdma_pp_paddone"), "placePacket: padding done")
            module.add(SLShiftRightB32(dst=sgpr(cntS), src=sgpr(offsetS), shiftHex=2,
                                       comment="numOffsetDwords = offset / 4"))
            module.add(SCmpEQU32(src0=sgpr(cntS), src1=0, comment="no padding?"))
            module.add(SCBranchSCC1(labelName=padDone.getLabelName(), comment="offset==0 -> skip pad"))
            module.add(padLoop)
            if self.gfx1250:
                self.emitLaneRingAddrV(module, w, vAddr, vQBuf, pendingWptrS, vZero)
                module.add(GlobalStoreB32(vaddr=vgpr(vAddr, 2), src=vgpr(vZero),
                                          saddr=vgpr("off", 1, False, False, True),
                                          modifier=self.sysModifier(self.gfx1250),
                                          comment="ring[wrap] = 0 padding NOP"))
            else:
                module.add(SAndB32(dst=sgpr(wrapS), src0=sgpr(pendingWptrS + 0), src1=self.ringMask,
                                   comment="WrapIntoRing(pending) (pad)"))
                self._emitRingByteAddr(module, addrS, queueBufPtrS, wrapS)
                # glc on every ring store: past the scalar data cache and L2.
                module.add(SStoreB32(
                    src=sgpr(zeroS), base=sgpr(addrS, 2), soffset=hex(0),
                    smem=SMEMModifiers(glc=True, isStore=True),
                    comment="ring[wrap] = 0 padding NOP"))
            module.add(SAddU32(dst=sgpr(pendingWptrS + 0), src0=sgpr(pendingWptrS + 0), src1=4,
                               comment="pending += 4 (one padded dword)"))
            module.add(SAddCU32(dst=sgpr(pendingWptrS + 1), src0=sgpr(pendingWptrS + 1), src1=0, comment="pending hi carry"))
            module.add(SSubU32(dst=sgpr(cntS), src0=sgpr(cntS), src1=1, comment="numOffsetDwords -= 1"))
            module.add(SCmpEQU32(src0=sgpr(cntS), src1=0, comment="pad done?"))
            module.add(SCBranchSCC0(labelName=padLoop.getLabelName(), comment="more padding"))
            module.add(padDone)

        # ---- packet: store numDwords packet dwords at WrapIntoRing(pending). ----
        if self.gfx1250:
            self.emitLaneRingAddrV(module, w, vAddr, vQBuf, pendingWptrS, vZero)
            self.emitStorePacketV(module, vAddr, packetDwordsS, numDwords)
        else:
            # Recompute base after padding advanced pending. numDwords is compile-time,
            # so unroll (one warp writes <=64).
            module.add(SAndB32(dst=sgpr(wrapS), src0=sgpr(pendingWptrS + 0), src1=self.ringMask,
                               comment="WrapIntoRing(pending) (packet base)"))
            self._emitRingByteAddr(module, addrS, queueBufPtrS, wrapS)
            for i, width in self._packetStoreWidths(packetDwordsS, numDwords):
                op = {1: SStoreB32, 2: SStoreB64, 4: SStoreB128}[width]
                src = sgpr(packetDwordsS + i) if width == 1 else sgpr(packetDwordsS + i, width)
                module.add(op(
                    src=src, base=sgpr(addrS, 2), soffset=hex(i * 4),
                    smem=SMEMModifiers(glc=True, isStore=True),
                    comment="ring[base + %d] = packet dword%s"
                            % (i, "" if width == 1 else "s %d..%d" % (i, i + width - 1))))
        # pending += numDwords*4 (packet size).
        module.add(SAddU32(dst=sgpr(pendingWptrS + 0), src0=sgpr(pendingWptrS + 0), src1=numDwords * 4,
                           comment="pending += packet size"))
        module.add(SAddCU32(dst=sgpr(pendingWptrS + 1), src0=sgpr(pendingWptrS + 1), src1=0, comment="pending hi carry"))

        if self.gfx1250:
            for v in (vZero, vAddr, vQBuf):
                w.vgprPool.checkIn(v)
        else:
            w.sgprPool.checkIn(addrS)
            w.sgprPool.checkIn(zeroS)
            w.sgprPool.checkIn(wrapS)
        w.sgprPool.checkIn(cntS)
        w.sgprPool.checkIn(queueBufPtrS)

    @staticmethod
    def _packetStoreWidths(baseS, numDwords):
        """Split a run of `numDwords` consecutive SGPRs starting at `baseS` into
        the widest scalar stores gfx950 will take. Returns [(dwordIndex, width)].

        x4 is the ceiling: SMEM stores write 1-4 Dwords and there is no
        s_store_dwordx8. rocisa exposes SStoreB256 / SStoreB512 anyway -- those
        are load-shaped leftovers and must not be reached for here.

        The ring address needs only Dword alignment; SMEM ignores the two LSBs
        of the byte address and OFFSET has no alignment restriction. That an x4
        store may cross a 16-byte boundary is the ISA answering by omission,
        so the end-to-end run is what actually confirms it -- the 84-byte
        reservation stride puts packets at every 4-byte phase.
        """
        out, i = [], 0
        while i < numDwords:
            reg, left = baseS + i, numDwords - i
            if reg % 4 == 0 and left >= 4:
                width = 4
            elif reg % 2 == 0 and left >= 2:
                width = 2
            else:
                width = 1
            out.append((i, width)); i += width
        return out

    def _emitRingByteAddr(self, module, dstPairS, queueBufPtrS, wrapS):
        """Compute the 64-bit byte address queueBuf + WrapIntoRing(pending) into
        the 2-ALIGNED SGPR pair dstPairS. dstPairS becomes the SBASE of every
        store in the placement, and SMEM requires an even SBASE (measured at the
        assembler: s_store with s[3:4] is rejected for register alignment).

        Folding the wrap into the base here, once per placement, is what lets
        the stores address their dwords with plain IMMEDIATE offsets. The
        alternative -- leaving the base at queueBuf and passing the wrap as
        SOFFSET -- reads better but is a trap: rocisa's SMEMModifiers omits the
        `offset:` text entirely when the offset is 0, so the FIRST store of each
        packet would silently drop from the IMM=1/SOE=1 encoding to IMM=0/SOE=0
        and put the runtime SGPR in the OFFSET field, which Table 39 documents
        as immediate-or-M0 only for stores. One store per packet encoded
        differently from its neighbours is not a bug anyone finds by reading."""
        module.add(SAddU32(dst=sgpr(dstPairS + 0), src0=sgpr(queueBufPtrS + 0), src1=sgpr(wrapS),
                           comment="addr lo = queueBuf + WrapIntoRing(pending)"))
        module.add(SAddCU32(dst=sgpr(dstPairS + 1), src0=sgpr(queueBufPtrS + 1), src1=0,
                            comment="addr hi (carry)"))

    # ---- vector placement ---------------------------------------------------

    def emitLaneRingAddrV(self, module, w, dstV, queueBufV, pendingWptrS, laneOffV):
        """dstV (2 VGPRs) = queueBuf + WrapIntoRing(pending) + laneOffV."""
        wrapS = w.sgprPool.checkOut(1, tag="sdma_lane_wrap", preventOverflow=False)
        module.add(SAndB32(dst=sgpr(wrapS), src0=sgpr(pendingWptrS + 0), src1=self.ringMask,
                           comment="WrapIntoRing(pending)"))
        module.add(VAddU32(dst=vgpr(dstV), src0=sgpr(wrapS), src1=vgpr(laneOffV),
                           comment="+ WrapIntoRing(pending)"))
        w.sgprPool.checkIn(wrapS)
        module.add(VAddCOU32(dst=vgpr(dstV), dst1=VCC(), src0=vgpr(queueBufV), src1=vgpr(dstV),
                             comment="ring address lo"))
        module.add(VAddCCOU32(dst=vgpr(dstV + 1), dst1=VCC(), src0=0, src1=vgpr(queueBufV + 1),
                              src2=VCC(), comment="ring address hi"))

    def emitStorePacketV(self, module, addrV, packetV, numDwords, firstDword=0):
        """Store packet dwords [firstDword, numDwords) from packetV (4-aligned)
        at addrV, per active lane. The caller separates the last store from any
        VALU write of packetV by SNop(1)."""
        i = firstDword
        while i < numDwords:
            width = 4 if numDwords - i >= 4 else 1
            op = GlobalStoreB128 if width == 4 else GlobalStoreB32
            module.add(op(vaddr=vgpr(addrV, 2), src=vgpr(packetV + i, width),
                          saddr=vgpr("off", 1, False, False, True),
                          modifier=self.sysModifier(self.gfx1250, i * 4),
                          comment="ring[addr + %d] = packet dword%s"
                                  % (i, "" if width == 1 else "s %d..%d" % (i, i + width - 1))))
            i += width

    def emitPadV(self, module, w, queueBufV, pendingWptrS, offsetS, laneV, zeroV, waveSize):
        """Write `offsetS` bytes of zero (NOPs) at WrapIntoRing(pending), one
        dword per lane, and advance pending past them. Consumes offsetS."""
        padLoop = Label(w.labels.getNameInc("sdma_pad_loop"), "zero-pad ring tail")
        padDone = Label(w.labels.getNameInc("sdma_pad_done"), "padding done")
        laneOffV = w.vgprPool.checkOut(1, tag="sdma_pad_laneOff")
        addrV    = w.vgprPool.checkOutAligned(2, 2, tag="sdma_pad_addr")
        stepS    = w.sgprPool.checkOut(1, tag="sdma_pad_step", preventOverflow=False)
        module.add(SCmpEQU32(src0=sgpr(offsetS), src1=0, comment="no padding?"))
        module.add(SCBranchSCC1(labelName=padDone.getLabelName(), comment="offset==0 -> skip pad"))
        module.add(VLShiftLeftB32(dst=vgpr(laneOffV), shiftHex=2, src=vgpr(laneV),
                                  comment="lane's dword"))
        module.add(padLoop)
        module.add(VCmpGtU32(dst=VCC(), src0=sgpr(offsetS), src1=vgpr(laneOffV),
                             comment="lane's dword inside the padding?"))
        execMov = SMovB32 if waveSize == 32 else SMovB64
        module.add(execMov(dst=EXEC(), src=VCC(), comment="padding lanes"))
        self.emitLaneRingAddrV(module, w, addrV, queueBufV, pendingWptrS, laneOffV)
        module.add(GlobalStoreB32(vaddr=vgpr(addrV, 2), src=vgpr(zeroV),
                                  saddr=vgpr("off", 1, False, False, True),
                                  modifier=self.sysModifier(self.gfx1250),
                                  comment="ring[wrap] = 0 padding NOP"))
        module.add(execMov(dst=EXEC(), src=-1, comment="restore EXEC = full"))
        module.add(SMinU32(dst=sgpr(stepS), src0=sgpr(offsetS), src1=waveSize * 4,
                           comment="padded bytes this pass"))
        module.add(SAddU32(dst=sgpr(pendingWptrS + 0), src0=sgpr(pendingWptrS + 0), src1=sgpr(stepS),
                           comment="pending += padded bytes"))
        module.add(SAddCU32(dst=sgpr(pendingWptrS + 1), src0=sgpr(pendingWptrS + 1), src1=0,
                            comment="pending hi carry"))
        module.add(SSubU32(dst=sgpr(offsetS), src0=sgpr(offsetS), src1=sgpr(stepS),
                           comment="padding left"))
        module.add(SCmpLgU32(src0=sgpr(offsetS), src1=0, comment="more padding?"))
        module.add(SCBranchSCC1(labelName=padLoop.getLabelName(), comment="next pass"))
        module.add(padDone)
        w.sgprPool.checkIn(stepS)
        w.vgprPool.checkIn(addrV)
        w.vgprPool.checkIn(laneOffV)

    # ---- submitPacket ------------------------------------------------------

    def emitSubmitPacket(self, module, w, peerGroupS, cursorBaseS, cursorOffS, baseS, pendingWptrS,
                         turnAtOrPast=False):
        """Serialize this producer's commit behind earlier reservations, then
        publish the packet.

        (1) spin until committedWptr == base (this producer's turn; earlier
            reservations commit in order), polling with s_load...glc.
            With turnAtOrPast, until committedWptr >= base (required after
            emitEarlyDoorbell).
        (2) Publish sequence (any bit wrong => timing hang):
              store wptr = pending        s_store_dwordx2 glc
              s_waitcnt lgkmcnt(0)
              store doorbell = pending    s_store_dwordx2 glc   <-- rings the engine
              store committedWptr = pend  s_store_dwordx2 glc   <-- unblocks next producer
            The value written to wptr/doorbell/committedWptr is the new absolute
            byte wptr (pending), NOT an increment. A wait precedes the doorbell
            so the wptr store is globally ordered before the engine is told to
            read up to it. All three are scalar, so the ordering waits are
            lgkmcnt rather than vmcnt, and pending is written straight from its
            SGPR pair (2-ALIGNED for the x2 SDATA; the caller allocates it so).

        baseS / pendingWptrS are 2-SGPR byte indices from the reserve+place pair.
        Emitted by a single elected lane, so NO s_barrier here: in single-lane
        assembly the s_waitcnt already orders memory and an s_barrier would
        deadlock.

        The election must yield exactly ONE submitting wave -- two would publish
        two packets against one reservation. That is a caller obligation;
        nothing here detects it.
        """
        # wptr and doorbell are adjacent, so one x4 gets both. 4-ALIGNED for
        # the x4 SDATA. Fetched here, not in the publish sequence below, where
        # a load would sit between the wptr store and the doorbell.
        ptrsS = w.sgprPool.checkOutAligned(4, 4, tag="sdma_sp_ptrs", preventOverflow=False)
        module.add(self._peerLoad(SLoadB128, sgpr(ptrsS, 4), peerGroupS, OFF_wptr,
                                  "load wptr / doorbell pointers"))
        module.add(SWaitCnt(kmcnt=0, comment="wait handle pointer load"))

        # --- (1) spin: committedWptr == base ---
        # 2-ALIGNED: this pair is the x2 destination of the poll below.
        pollS = w.sgprPool.checkOutAligned(2, 2, tag="sdma_sp_poll", preventOverflow=False)

        spinLabel = Label(w.labels.getNameInc("sdma_submit_spin"), "submitPacket: wait committedWptr == base")
        module.add(spinLabel)
        module.add(SSleep(simm16=1, comment="submitPacket: backoff between polls (must stay INSIDE the spin body)"))
        # glc, so this is a poll and not one value read many times.
        module.add(SLoadB64(dst=sgpr(pollS, 2), base=sgpr(cursorBaseS, 2),
                            soffset=sgpr(cursorOffS),
                            smem=self._pollSmem(CacheScope.SCOPE_DEV, CUR_committedWptr),
                            comment="poll committedWptr"))
        module.add(SWaitCnt(kmcnt=0, comment="wait committedWptr load"))
        if turnAtOrPast:
            self._emitBelowBase(module, pollS, baseS)
            module.add(SCBranchSCC1(labelName=spinLabel.getLabelName(), comment="not our turn -> spin"))
        else:
            module.add(SCmpEQU64(src0=sgpr(pollS, 2), src1=sgpr(baseS, 2),
                                 comment="committedWptr == base?"))
            module.add(SCBranchSCC0(labelName=spinLabel.getLabelName(), comment="not our turn -> spin"))
        if self.gfx1250:
            module.add(SWaitCnt(vscnt=0, comment="ensure our packet stores are globally visible before wptr"))
            self._emitPublishWptrDoorbell(module, w, ptrsS, pendingWptrS)
            module.add(SWaitCnt(vscnt=0, comment="wait doorbell store issued"))
            self._emitStoreU64(module, w, pendingWptrS, cursorBaseS, cursorOffS, CUR_committedWptr,
                               "store committedWptr = pending")
            module.add(SWaitCnt(vscnt=0, comment="wait committedWptr store issued"))
            w.sgprPool.checkIn(pollS)
            w.sgprPool.checkIn(ptrsS)
            return
        # The packet stores are scalar, so what has to drain here is lgkmcnt,
        # not vmcnt. Getting this counter wrong is a timing-only failure: the
        # doorbell would reach the engine ahead of the packet it announces.
        module.add(SWaitCnt(kmcnt=0, comment="ensure our packet stores are globally visible before wptr"))

        # --- (2a) store wptr = pending, (2b) ring the engine ---
        self._emitPublishWptrDoorbell(module, w, ptrsS, pendingWptrS)
        module.add(SWaitCnt(kmcnt=0, comment="wait doorbell store issued"))

        # --- (2c) store committedWptr = pending -> unblocks next producer ---
        module.add(SStoreB64(
            src=sgpr(pendingWptrS, 2), base=sgpr(cursorBaseS, 2),
            soffset=sgpr(cursorOffS),
            smem=SMEMModifiers(glc=True, isStore=True, offset=CUR_committedWptr),
            comment="store committedWptr = pending"))
        module.add(SWaitCnt(kmcnt=0, comment="wait committedWptr store issued"))

        w.sgprPool.checkIn(pollS)
        w.sgprPool.checkIn(ptrsS)

    def _emitPublishWptrDoorbell(self, module, w, ptrsS, pendingWptrS):
        """Store wptr = pending, order it, then ring the doorbell at pending.

        ptrsS is the x4 block holding wptr then doorbell, as loaded at OFF_wptr.
        """
        if self.gfx1250:
            self._emitStoreU64(module, w, pendingWptrS, ptrsS, None, 0, "store wptr = pending")
            module.add(SWaitCnt(vscnt=0, comment="wptr store visible before doorbell"))
            self._emitStoreU64(module, w, pendingWptrS, ptrsS + (OFF_doorbell - OFF_wptr) // 4,
                               None, 0, "ring doorbell = pending")
            return
        module.add(SStoreB64(
            src=sgpr(pendingWptrS, 2), base=sgpr(ptrsS, 2), soffset=hex(0),
            smem=SMEMModifiers(glc=True, isStore=True),
            comment="store wptr = pending"))
        module.add(SWaitCnt(kmcnt=0, comment="wptr store visible before doorbell"))
        # An MMIO/BAR write, but no wider modifier than the other stores.
        module.add(SStoreB64(
            src=sgpr(pendingWptrS, 2), base=sgpr(ptrsS + (OFF_doorbell - OFF_wptr) // 4, 2),
            soffset=hex(0), smem=SMEMModifiers(glc=True, isStore=True),
            comment="ring doorbell = pending"))

    @staticmethod
    def _emitBelowBase(module, pollS, baseS):
        """SCC = (poll < base), 64-bit unsigned; overwrites pollS."""
        module.add(SSubU32(dst=sgpr(pollS), src0=sgpr(pollS), src1=sgpr(baseS),
                           comment="committedWptr - base (lo)"))
        module.add(SSubBU32(dst=sgpr(pollS + 1), src0=sgpr(pollS + 1), src1=sgpr(baseS + 1),
                            comment="committedWptr - base (hi); SCC = committedWptr < base"))

    def emitEarlyDoorbell(self, module, w, peerGroupS, cursorBaseS, cursorOffS, baseS, pendingWptrS,
                          scratchS):
        """Publish the packets placed so far without committing: store wptr and
        ring the doorbell at pending, if committedWptr >= base; otherwise skip
        both stores. The final emitSubmitPacket must pass turnAtOrPast.

        scratchS: 6 dead SGPRs, 4-ALIGNED.
        """
        skipLabel = Label(w.labels.getNameInc("sdma_early_doorbell_skip"),
                          "earlyDoorbell: an earlier reservation is unpublished")
        assert scratchS % 4 == 0, "scratchS must be 4-aligned"
        ptrsS = scratchS
        pollS = scratchS + 4
        module.add(self._peerLoad(SLoadB128, sgpr(ptrsS, 4), peerGroupS, OFF_wptr,
                                  "load wptr / doorbell pointers (early)"))
        module.add(SLoadB64(dst=sgpr(pollS, 2), base=sgpr(cursorBaseS, 2),
                            soffset=sgpr(cursorOffS),
                            smem=self._pollSmem(CacheScope.SCOPE_DEV, CUR_committedWptr),
                            comment="read committedWptr"))
        module.add(SWaitCnt(kmcnt=0, comment="pointers, committedWptr and the placed packets"))
        self._emitBelowBase(module, pollS, baseS)
        module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment="not our turn -> skip"))
        self._emitPublishWptrDoorbell(module, w, ptrsS, pendingWptrS)
        module.add(skipLabel)
