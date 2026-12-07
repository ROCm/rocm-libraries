# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Passes that rewrite a body or a kernel after instruction scheduling placed it."""

import copy
from rocisa.code import Label, TextBlock
from rocisa.instruction import (
    SWaitCnt, SBarrier, MFMAInstruction, MXMFMAInstruction, LocalReadInstruction,
    LocalWriteInstruction, GlobalReadInstruction, CommonInstruction, SMemLoadInstruction, VXorB32,
)
from .InstructionPredicates import (
    _MAX_LGKM_COUNT, _MAX_LGKM_WAIT, _bodyLeaves, _dsReadDstAddr, _incrementsLgkm,
    _instructionRegisterSpans, _instructionVgprs, _isBarrier, _isBufferLoad, _isBufferStore,
    _isCodeModule, _isComment, _isControlFlow, _isDsRead, _isFullLgkmDrain, _isM0Update, _isMfma,
    _isScalarAlu, _isVALU, _isWaitCnt, _isWaitGr, _issuedCounts, _lgkmCount, _mayIncrementLgkm,
    _mayReorder, _operandsVisible, _readsScc, _registerIndex, _spansOverlap, _vgprIndices,
    _vmCount, _writesScc,
)
from .InstructionScheduler import (
    _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT, _MXFP8_DATA_DS_READS, _issueExcess,
    placeScaleShadowReads,
)


def dropEntryScaleReads(emitted3d, entryRegisters):
    """Remove preloop-seeded scale reads before C0 placement.

    Those VGPRs are already live from the preloop seed and are refreshed in
    the C1 tail.  Leaving the reread in the LR payload occupies an early
    shadow a data read can use, and the placer would overwrite a value C0
    still consumes.  A later copy of a scale VGPR that is already being
    read in this C0 body is the same dword and is dropped too.
    """
    if not entryRegisters:
        return
    seen = set()
    for partition in emitted3d:
        for cell in partition:
            for emitted in cell:
                instructions = emitted.instructions
                metadata = emitted.instructionMetadata
                aligned = len(metadata) == len(instructions)
                scaleModule = (
                    emitted.opType == "lr"
                    and emitted.source.tensor in ("SA", "SB"))
                kept = []
                keptMeta = []
                for index, inst in enumerate(instructions):
                    destination = _registerIndex(getattr(inst, "dst", None))
                    scaleRead = (
                        scaleModule
                        and isinstance(inst, LocalReadInstruction)
                        and destination is not None
                    )
                    if scaleRead and (
                            destination in entryRegisters
                            or destination in seen):
                        continue
                    if scaleRead:
                        seen.add(destination)
                    kept.append(inst)
                    if aligned:
                        keptMeta.append(metadata[index])
                if len(kept) != len(instructions):
                    emitted.instructions = kept
                    if aligned:
                        emitted.instructionMetadata = keptMeta


def appendC1ScaleShadowReads(schedule, plan, finalPartitionMfmas, followerSlots):
    """Refresh C0-entry scales in dependency-safe C1 tail MFMA shadows.

    The tail is the last ``finalPartitionMfmas`` MFMAs, from their last
    barrier on.  placeScaleShadowReads puts each read in the gap after its
    last C1 reader or the first gap after it that keeps the two-read cap, holds no load,
    barrier or VMEM wait, is not the back-edge gap and leaves the next
    local-read wait a few MFMAs away.  Only when no such gap is left does
    it give up the wait distance, then the load, the back-edge gap, the
    barrier or VMEM wait, and the two-read cap, in that order.

    Returns ``None`` when the final partition has no barrier to hang the
    reads on.  Otherwise returns the entries no tail gap had room
    for; the caller spills those into the next C0.
    """
    if not plan:
        return None

    prefix = []
    mfmas = []
    followers = []
    for inst in schedule.flatitems():
        if isinstance(inst, (MFMAInstruction, MXMFMAInstruction)):
            mfmas.append(inst)
            followers.append([])
        elif not mfmas:
            prefix.append(inst)
        else:
            followers[-1].append(inst)

    if len(mfmas) < finalPartitionMfmas or finalPartitionMfmas <= 0:
        return None
    finalStart = len(mfmas) - finalPartitionMfmas
    barrierShadows = [
        index for index in range(finalStart, len(followers))
        if any(isinstance(inst, SBarrier) for inst in followers[index])
    ]
    if not barrierShadows:
        return None
    placements, leftovers = placeScaleShadowReads(
        plan, followers, barrierShadows[-1], backEdge=len(followers) - 1,
        followerSlots=followerSlots)
    lastReader = _lastScaleReaders(mfmas)
    for target, entry in placements:
        # Checked against the scheduled MFMA order, not the plan's last use.
        if target < lastReader.get(entry["canonicalVgpr"], -1):
            raise RuntimeError(
                f"scale refresh of v{entry['canonicalVgpr']} in gap {target} "
                f"precedes its reader M{lastReader[entry['canonicalVgpr']]}")
        read = copy.deepcopy(entry["readTemplate"])
        read.comment = (
            f"{getattr(read, 'comment', '')}; "
            "refresh next C0 entry scale in prior C1 shadow; "
            f"{entry['tensor']} canonical=v{entry['canonicalVgpr']} "
            f"last-use=M{entry['lastC1Mfma']}"
        )
        followers[target].append(read)
    items = list(prefix)
    for mfma, group in zip(mfmas, followers):
        items.append(mfma)
        items.extend(group)
    schedule.setItems(items)
    return leftovers


def _lastScaleReaders(mfmas):
    """Scale VGPR index -> rank of the last MFMA in ``mfmas`` that reads it."""
    last = {}
    for rank, mfma in enumerate(mfmas):
        for register in (getattr(mfma, "mxsa", None), getattr(mfma, "mxsb", None)):
            index = _registerIndex(register)
            if index is not None:
                last[index] = rank
    return last


def spillC0ScaleRefreshes(schedule, entries):
    """Place C1-tail overflows in the next C0 prologue.

    A prologue write sits before the C0 entry wait, so that wait retires
    it ahead of the first MFMA.  Every C1 MFMA has issued by then and no
    C0 MFMA has, so the write cannot precede a reader of the value it
    replaces.  Returns False when the body has no entry wait, when the
    scale-pointer swap of a read's address VGPR comes ahead of that wait,
    or when no C0 MFMA reads the refreshed scale.
    """
    if not entries:
        return True
    items = list(schedule.flatitems())
    first = next(
        (index for index, inst in enumerate(items)
         if isinstance(inst, (MFMAInstruction, MXMFMAInstruction))),
        None)
    if first is None:
        return False

    def drainsLocalReads(inst):
        # ds_read retires on the LDS counter.  The C0 entry wait is a
        # dscnt drain; older paths spell the same drain as kmcnt.
        return isinstance(inst, SWaitCnt) and (
            getattr(inst, "waitAll", False)
            or getattr(inst, "dscnt", -1) == 0
            or getattr(inst, "kmcnt", -1) == 0
        )

    waitAt = next(
        (index for index in range(first - 1, -1, -1)
         if drainsLocalReads(items[index])),
        None)
    if waitAt is None:
        return False

    reads = []
    for entry in sorted(
            entries,
            key=lambda item: (item["firstC0Mfma"], item["lastC1Mfma"])):
        # The LR swap xors the read's address VGPR to the other buffer half.
        address = _registerIndex(_dsReadDstAddr(entry["readTemplate"])[1])
        if address is not None and any(
                isinstance(inst, VXorB32) and _registerIndex(inst.dst) == address
                for inst in items[:waitAt]):
            return False
        scale = entry["canonicalVgpr"]
        if not any(
                isinstance(inst, MXMFMAInstruction)
                and scale in (_registerIndex(inst.mxsa), _registerIndex(inst.mxsb))
                for inst in items[first:]):
            return False
        read = copy.deepcopy(entry["readTemplate"])
        read.comment = (
            f"{getattr(read, 'comment', '')}; "
            "refresh next C0 entry scale in next C0 prologue; "
            f"{entry['tensor']} canonical=v{scale} "
            f"last-use=M{entry['lastC1Mfma']}"
        )
        reads.append(read)
    schedule.setItems(items[:waitAt] + reads + items[waitAt:])
    return True


_SCALE_SRDS = ("SrdMXSA", "SrdMXSB")


def _isScaleLoad(inst) -> bool:
    """A buffer load through the MXSA or MXSB SRD."""
    return _isBufferLoad(inst) and any(
        getattr(getattr(param, "regName", None), "name", None) in _SCALE_SRDS
        for param in inst.getParams())


def _readsSpans(inst, spans) -> bool:
    if not spans:
        return False
    for role, span in _instructionRegisterSpans(inst):
        if role == "src" and any(
                _spansOverlap(span, wanted) for wanted in spans):
            return True
    return False


def dropDominatedLgkmWaits(module):
    """Remove an lgkmcnt(0) that follows another with no new LDS or scalar load.

    A count of 0 drains every outstanding ds_read and s_load. The next
    full drain is redundant until one of those issues again. A wait that
    also carries vmcnt keeps that half. Nothing is known at the start of
    module, at a label (another path may join there) or after a branch.
    """
    state = {"zero": False}

    def walk(container) -> None:
        kept = []
        for inst in list(container.items()):
            if _isCodeModule(inst):
                walk(inst)
                kept.append(inst)
                continue
            if _isFullLgkmDrain(inst):
                if getattr(inst, "waitAll", False):
                    state["zero"] = True
                    kept.append(inst)
                    continue
                if state["zero"]:
                    if inst.vlcnt >= 0 or inst.vscnt >= 0:
                        inst.dscnt = -1
                        inst.kmcnt = -1
                        kept.append(inst)
                    continue
                state["zero"] = True
                kept.append(inst)
                continue
            if _isWaitCnt(inst) and (inst.dscnt > 0 or inst.kmcnt > 0):
                state["zero"] = False
            elif _mayIncrementLgkm(inst) or _isControlFlow(inst):
                state["zero"] = False
            kept.append(inst)
        container.setItems(kept)

    walk(module)
    return module


_MAX_VM_COUNT = 63


def _writesLds(inst) -> bool:
    return isinstance(inst, LocalWriteInstruction) or _isDirectToLdsLoad(inst)


class _ExitSyncState:
    """Upper bounds on the lgkm and VMEM ops in flight (None when unknown), and
    whether the last barrier passed with no VMEM op in flight and no LDS write
    issued since (settled)."""

    __slots__ = ("lgkm", "vm", "settled")

    def __init__(self, lgkm=None, vm=None, settled=False):
        self.lgkm, self.vm, self.settled = lgkm, vm, settled

    def join(self, other):
        top = lambda a, b: None if a is None or b is None else max(a, b)
        return _ExitSyncState(top(self.lgkm, other.lgkm), top(self.vm, other.vm),
                              self.settled and other.settled)


def _ldsQuietToNextBarrier(leaves, start) -> bool:
    """Whether straight-line code after leaves[start] reaches a barrier with no LDS write."""
    for _container, inst in leaves[start + 1:]:
        if _isBarrier(inst):
            return True
        if (_isControlFlow(inst) or _writesLds(inst)
                or (isinstance(inst, TextBlock) and not _isComment(inst))):
            return False
    return False


def dropRedundantExitSyncs(module, firstExit, drainedJoins=()):
    """Remove the waits and barriers of the exit code that retire nothing.

    Edits module.items()[firstExit:], the NGLL/NLL exits after the main loop;
    the items ahead are only read. Each counter carries an upper bound on its
    ops in flight: a wait for N leaves at most N and each op issued adds what
    it can. A wait for 15 lgkm or 63 VMEM ops, the counters' maximum, never
    stalls. The half of a wait whose count reaches the bound
    goes, and the wait with it when nothing is left. A wait for all and one
    that counts stores (vscnt) stay.

    A barrier orders every wave's LDS accesses before it against the others'
    after it, which matters only when one side writes. One goes when the
    previous barrier passed with no VMEM op in flight (an LDS-DMA load writes
    when it retires) and straight-line code with no LDS write runs from there
    to the next barrier. The last barrier before a label, a branch, raw text
    or the end stays.

    State is unknown after raw text and at a label, except a label in
    drainedJoins: the caller vouches that each branch to it is taken with no
    VMEM op in flight at the last barrier, and every such branch must be a
    short branch with nothing issued between that barrier and it. Code after
    an unconditional branch is reached only through its label.
    """
    leaves, firstExitLeaf = [], None
    for index, item in enumerate(module.items()):
        if index == firstExit:
            firstExitLeaf = len(leaves)
        if _isCodeModule(item):
            leaves.extend(_bodyLeaves(item))
        else:
            leaves.append((module, item))
    if firstExitLeaf is None:
        return
    branchesIn = {name: 0 for name in drainedJoins}
    for _container, inst in leaves:
        target = getattr(inst, "labelName", None)
        if target in branchesIn:
            branchesIn[target] += 1
    vouched = {name: 0 for name in drainedJoins}

    state = _ExitSyncState()
    quiet = False
    removed = []
    for index, (container, inst) in enumerate(leaves):
        mutable = index >= firstExitLeaf
        if isinstance(inst, Label):
            name = inst.getLabelName()
            if name in vouched and 0 < branchesIn[name] == vouched[name]:
                joined = _ExitSyncState(None, 0, True)
                state = joined if state is None else state.join(joined)
            else:
                state = _ExitSyncState()
            quiet = False
            continue
        if state is None:
            state = _ExitSyncState()
        if _isControlFlow(inst):
            name = type(inst).__name__
            target = getattr(inst, "labelName", None)
            if target in vouched and name.startswith("SCBranch") and quiet:
                vouched[target] += 1
            if name == "SBranch" or name.startswith("SSetPC"):
                state = None
            elif not name.startswith("SCBranch"):
                state = _ExitSyncState()
            continue
        if isinstance(inst, TextBlock):
            if not _isComment(inst):
                state, quiet = _ExitSyncState(), False
            continue
        if _isWaitCnt(inst):
            if mutable and not getattr(inst, "waitAll", False) and inst.vscnt < 0:
                lgkm, vm = _lgkmCount(inst), _vmCount(inst)
                if lgkm is not None and (lgkm >= _MAX_LGKM_COUNT or (
                        state.lgkm is not None and lgkm >= state.lgkm)):
                    inst.dscnt = inst.kmcnt = -1
                if vm is not None and (vm >= _MAX_VM_COUNT or (
                        state.vm is not None and vm >= state.vm)):
                    inst.vlcnt = -1
                if _lgkmCount(inst) is None and _vmCount(inst) is None:
                    removed.append((container, inst))
                    continue
            lgkm, vm = _lgkmCount(inst), _vmCount(inst)
            if lgkm is not None:
                state.lgkm = lgkm if state.lgkm is None else min(state.lgkm, lgkm)
            if vm is not None:
                state.vm = vm if state.vm is None else min(state.vm, vm)
            continue
        if _isBarrier(inst):
            if mutable and state.settled and _ldsQuietToNextBarrier(leaves, index):
                removed.append((container, inst))
                continue
            state.settled = state.vm == 0
            quiet = True
            continue
        lgkm, vm = _issuedCounts(inst)
        if lgkm and state.lgkm is not None:
            state.lgkm += lgkm
        if vm:
            quiet = False
            if state.vm is not None:
                state.vm += vm
        if _writesLds(inst):
            state.settled, quiet = False, False
    for container, inst in removed:
        container.removeItem(inst)


def _isOrderFence(inst) -> bool:
    """Nothing moves across a wait, a barrier, a branch, a label, or an
    instruction that only spaces hazards or priorities."""
    if isinstance(inst, TextBlock):
        return False
    return (_isWaitCnt(inst) or _isBarrier(inst)
            or not isinstance(inst, (CommonInstruction, LocalReadInstruction,
                                     GlobalReadInstruction, MFMAInstruction,
                                     MXMFMAInstruction))
            or type(inst).__name__.startswith(
                ("SCBranch", "SBranch", "SNop", "SSetPrio", "SSleep")))


def _mfmaGaps(leaves):
    """Leaf indices of each gap after an MFMA, in body order."""
    gaps = []
    for index, (_container, inst) in enumerate(leaves):
        if _isMfma(inst):
            gaps.append([])
        elif gaps:
            gaps[-1].append(index)
    return gaps


def _code(leaves, gap):
    return [i for i in gap if not isinstance(leaves[i][1], TextBlock)]


def _moveLeaves(leaves, indices, anchor, before):
    """Move leaves next to the leaf at anchor, in their current order."""
    for index in indices:
        container, inst = leaves[index]
        container.removeItem(inst)
    container, target = leaves[anchor]
    items = list(container.items())
    at = next(i for i, item in enumerate(items) if item is target)
    at = at if before else at + 1
    container.setItems(
        items[:at] + [leaves[i][1] for i in indices] + items[at:])


def _withComments(leaves, gap, index):
    """index and the comment lines directly ahead of it in its gap."""
    start = index
    while (start - 1 in gap
           and isinstance(leaves[start - 1][1], TextBlock)):
        start -= 1
    return list(range(start, index + 1))


def _leadWithinGap(leaves, gap) -> bool:
    """Move the gap's first independent non-VALU ahead of its VALUs.

    An SCC producer takes its consumer along.
    """
    code = _code(leaves, gap)
    for position, index in enumerate(code[1:], 1):
        inst = leaves[index][1]
        if _isOrderFence(inst):
            return False
        if _isVALU(inst) or _isM0Update(inst) or _isBufferLoad(inst):
            continue
        group = [index]
        for follower in code[position + 1:]:
            if not _readsScc(leaves[follower][1]):
                break
            group.append(follower)
        ahead = code[:position]
        if all(_mayReorder(leaves[k][1], leaves[g][1])
               for k in ahead for g in group):
            moved = [i for g in group for i in _withComments(leaves, gap, g)]
            _moveLeaves(leaves, moved, _withComments(leaves, gap, code[0])[0],
                        before=True)
            return True
    return False


def _isDtlRequest(inst) -> bool:
    return _isM0Update(inst) or _isBufferLoad(inst)


def _onlyDirectToLdsVmem(leaves) -> bool:
    """Whether every VMEM op of the body is a load into LDS.

    Then a vmcnt retires nothing a VALU reads or writes.
    """
    return not any(
        _isBufferStore(inst) or (_isBufferLoad(inst)
                                 and list(inst.getParams())[0] is not None)
        for _container, inst in leaves)


def _isVmemOnlyWait(inst) -> bool:
    return (_isWaitCnt(inst) and not getattr(inst, "waitAll", False)
            and inst.vlcnt >= 0 and inst.dscnt < 0 and inst.kmcnt < 0
            and inst.vscnt < 0)


def _isLgkmOnlyWait(inst) -> bool:
    return (_isWaitCnt(inst) and not getattr(inst, "waitAll", False)
            and inst.vlcnt < 0 and inst.vscnt < 0
            and (inst.dscnt >= 0 or inst.kmcnt >= 0))


def _swapsCrossLocalReadWaits(leaves, run) -> bool:
    """Whether the VALUs of run may issue ahead of a local-read wait.

    A ds_read takes its address VGPR when it issues; the gfx950 wait-state
    tables list no hazard on a DS address. So a read-pointer swap needs
    no wait for the reads ahead of it, only that it touch nothing they
    return. That holds for a VALU writing only ds_read address VGPRs that
    no ds_read of the body returns into, in a body without LDS writes or
    scalar loads, whatever copy of the loop issued the reads.
    """
    addresses, returned = set(), set()
    for _container, inst in leaves:
        if isinstance(inst, (LocalWriteInstruction, SMemLoadInstruction)):
            return False
        if _isDsRead(inst):
            dst, addr = _dsReadDstAddr(inst)
            returned.update(_vgprIndices(dst))
            addresses.update(_vgprIndices(addr))
    for index in run:
        inst = leaves[index][1]
        written = set(_vgprIndices(getattr(inst, "dst", None)))
        if not written or not written <= addresses or _instructionVgprs(inst) & returned:
            return False
    return True


def _pullBackValus(leaves, gaps, mfmaAt, gapIndex, run, maxInstructions,
                   mayOpen=False) -> bool:
    """Move VALUs to the end of the earlier gap where they cost least.

    A target gap has room and holds no direct-to-LDS request, barrier or
    branch. It is the gap where the VALUs add the least issue past the
    gap budget, then one that starts with another instruction, then the
    nearest. With mayOpen the VALUs may also open a gap the budget still
    covers; otherwise they need a leader. A gap with a wait, where they
    would issue only once it clears, is taken only when no other gap is
    in reach and the move still lowers the estimated issue.

    A barrier orders LDS only. A VALU crosses it, crosses a vmcnt when
    every VMEM op of the body loads into LDS, and crosses a local-read
    wait when _swapsCrossLocalReadWaits allows.
    """
    if not all(_operandsVisible(leaves[i][1]) for i in run):
        return False
    gap = gaps[gapIndex]
    ldsOnly = _onlyDirectToLdsVmem(leaves)
    swaps = _swapsCrossLocalReadWaits(leaves, run)
    moving = [leaves[i][1] for i in run]

    def crossable(index):
        inst = leaves[index][1]
        if _isBarrier(inst) or (ldsOnly and _isVmemOnlyWait(inst)) or (
                swaps and _isLgkmOnlyWait(inst)):
            return True
        return not _isOrderFence(inst) and all(
            _mayReorder(inst, leaves[i][1]) for i in run)

    if not all(crossable(i) for i in _code(leaves, gap) if i < run[0]):
        return False
    source = [leaves[i][1] for i in _code(leaves, gap)]
    saved = _issueExcess([source]) - _issueExcess(
        [[x for x in source if not any(x is m for m in moving)]])
    best = None
    for target in range(gapIndex - 1, -1, -1):
        if not crossable(mfmaAt[target + 1]):
            break
        earlier = _code(leaves, gaps[target])
        insts = [leaves[i][1] for i in earlier]
        led = bool(insts) and not _isVALU(insts[0])
        behindWait = any(_isWaitCnt(x) for x in insts)
        if ((led or mayOpen) and len(insts) + len(run) <= maxInstructions
                and not any(_isDtlRequest(x) or (
                    _isOrderFence(x) and not _isWaitCnt(x)) for x in insts)):
            added = _issueExcess([insts + moving]) - _issueExcess([insts])
            # Behind a wait only when nothing else is in reach and it pays.
            if (led or added == 0) and (not behindWait or added < saved):
                key = (behindWait, added, not led, gapIndex - target)
                if best is None or key < best[0]:
                    best = (key, target)
        if not all(crossable(i) for i in earlier):
            break
    if best is None:
        return False
    target = best[1]
    moved = [i for r in run for i in _withComments(leaves, gap, r)]
    anchor = gaps[target][-1] if gaps[target] else mfmaAt[target]
    _moveLeaves(leaves, moved, anchor, before=False)
    return True


def keepValuBehindLeader(module, maxInstructions):
    """Keep every VALU of a half-disjoint body inside its MFMA interval:
    behind another instruction, out of direct-to-LDS gaps, and not behind
    a wait or a barrier unless a body too dense for anything else runs
    faster that way.

    A VALU first after an MFMA waits out the MFMA's issue, and one behind
    a wait or barrier issues only once that clears. The cells prefer a
    slot behind a leader, but a cell cannot see its neighbours, a path
    placed early often finds none, a request that finds no legal interval
    falls back to one with a VALU, and a later half's read-pointer swaps
    follow its barrier. Once the body is complete, a later independent
    instruction of the same gap moves ahead of a leading VALU; otherwise
    the VALUs move back to the earlier gap where they cost least
    (_pullBackValus), together or, when no gap takes them all, one at a
    time. They never cross an instruction they depend on or a branch.
    What cannot move stays.
    """
    unmovable = set()
    while True:
        leaves = _bodyLeaves(module)
        gaps = _mfmaGaps(leaves)
        mfmaAt = [i for i, (_c, inst) in enumerate(leaves) if _isMfma(inst)]
        for gapIndex, gap in enumerate(gaps):
            code = _code(leaves, gap)
            valus = [i for i in code if _isVALU(leaves[i][1])
                     and id(leaves[i][1]) not in unmovable]
            if not valus:
                continue
            fence = next((p for p, i in enumerate(code)
                          if _isWaitCnt(leaves[i][1]) or _isBarrier(leaves[i][1])), None)
            behind = [i for i in valus if fence is not None and code.index(i) > fence]
            if behind:
                run = []
                for index in code[code.index(behind[0]):]:
                    if not _isVALU(leaves[index][1]) or id(leaves[index][1]) in unmovable:
                        break
                    run.append(index)
            elif valus[0] == code[0] and _leadWithinGap(leaves, gap):
                break
            elif any(_isDtlRequest(leaves[i][1]) for i in code):
                run = valus[:1]
            elif valus[0] == code[0]:
                run = []
                for index in code:
                    if not _isVALU(leaves[index][1]):
                        break
                    run.append(index)
            else:
                continue
            mayOpen = bool(behind) or any(_isDtlRequest(leaves[i][1]) for i in code)
            if any(_pullBackValus(leaves, gaps, mfmaAt, gapIndex, part, maxInstructions,
                                  mayOpen)
                   for part in ([run, run[:1]] if len(run) > 1 else [run])):
                break
            unmovable.update(id(leaves[i][1]) for i in run)
        else:
            return module


def _isDirectToLdsLoad(inst) -> bool:
    return _isBufferLoad(inst) and list(inst.getParams())[0] is None


def _saluFirstRank(inst):
    """Issue class in a SALU-first gap, or None for an instruction that
    keeps its place."""
    if _isM0Update(inst) or _isBufferLoad(inst):
        return 1
    if _isScalarAlu(inst):
        return 0
    if _isDsRead(inst):
        return 2
    if _isVALU(inst):
        return 3
    return None


def _saluFirstSegments(leaves, start, end):
    """Runs of leaves[start:end] in one container with no fence inside."""
    segments, current = [], []
    for index in range(start, end):
        container, inst = leaves[index]
        if current and leaves[current[-1]][0] is not container:
            segments.append(current)
            current = []
        if isinstance(inst, TextBlock) or (
                not _isOrderFence(inst) and _saluFirstRank(inst) is not None):
            current.append(index)
        else:
            segments.append(current)
            current = []
    segments.append(current)
    return [s for s in segments if s]


def _joinAt(leaves, code, position, isHead, unitOf):
    """Append code[position] to the unit of the nearest earlier code item
    isHead accepts. A unit holds at most one load."""
    member = code[position]
    for back in range(position - 1, -1, -1):
        head = code[back]
        if not isHead(leaves[head][1]):
            continue
        if any(_isBufferLoad(leaves[i][1]) for i in unitOf[head]):
            return False
        unitOf[head].append(member)
        unitOf[member] = unitOf[head]
        return True
    return False


def _orderSaluFirst(leaves, segment, sccLiveOut, branchFollows):
    """Units of one segment in SALU-first order, or None to keep it.

    An m0 write and its buffer_load form one unit, as do an SCC producer
    and its consumers. Units keep every order their members need, and a
    segment whose units cannot be ordered stays as it is.
    """
    code = [i for i in segment if not isinstance(leaves[i][1], TextBlock)]
    if len(code) < 2:
        return None
    units, unitOf = [], {}
    sccStrict = False
    for position, index in enumerate(code):
        inst = leaves[index][1]
        joined = False
        if _readsScc(inst):
            joined = _joinAt(leaves, code, position, _writesScc, unitOf)
            sccStrict |= not joined
        elif _isBufferLoad(inst):
            joined = _joinAt(leaves, code, position, _isM0Update, unitOf)
        if not joined:
            unitOf[index] = [index]
            units.append(unitOf[index])
    order = {index: n for n, index in enumerate(code)}
    after = {id(u): set() for u in units}
    for a in units:
        for b in units:
            if a is b:
                continue
            if any(order[x] < order[y] and not _mayReorder(
                       leaves[x][1], leaves[y][1], scc=sccStrict)
                   for x in a for y in b):
                after[id(b)].add(id(a))
    sccUnits = [u for u in units if any(_writesScc(leaves[i][1]) for i in u)]
    if sccLiveOut and sccUnits:
        last = max(sccUnits, key=lambda u: max(order[i] for i in u))
        pinned = units if (branchFollows and last is units[-1]) else sccUnits
        for u in pinned:
            if u is not last:
                after[id(last)].add(id(u))
    placed, result = set(), []
    while len(result) < len(units):
        ready = [u for u in units
                 if id(u) not in placed and after[id(u)] <= placed]
        if not ready:
            return None
        pick = min(ready, key=lambda u: (_saluFirstRank(leaves[u[0]][1]),
                                         order[u[0]]))
        placed.add(id(pick))
        result.append(pick)
    if result == units and all(len(u) == 1 for u in units):
        return None
    return result


def issueSaluFirst(module):
    """Order each MFMA gap of a half-disjoint body SALU first.

    After the MFMA come the SALU, then each m0 write with its
    direct-to-LDS load, then the ds_reads, then the VALU. Only the order
    inside a gap changes. Waits, barriers, branches and labels stay in
    place and nothing crosses them, so a wait stays before what it
    guards and a barrier stays alone. An SCC producer keeps its consumer
    right behind it, the last SCC write of a run stays last when a later
    instruction reads it, and an s_cmp stays right before its branch.
    A direct-to-LDS load and a ds_read issued between the same two
    barriers touch different LDS buffers, so registers alone order them.
    """
    leaves = _bodyLeaves(module)
    bounds = [i for i, (_c, inst) in enumerate(leaves) if _isMfma(inst)]
    starts = [0] + [b + 1 for b in bounds]
    ends = bounds + [len(leaves)]
    for start, end in zip(starts, ends):
        for segment in _saluFirstSegments(leaves, start, end):
            following = next(
                (inst for _c, inst in leaves[segment[-1] + 1:]
                 if _writesScc(inst) or _readsScc(inst)), None)
            nextCode = next(
                (inst for _c, inst in leaves[segment[-1] + 1:]
                 if not isinstance(inst, TextBlock)), None)
            units = _orderSaluFirst(
                leaves, segment,
                sccLiveOut=following is not None and _readsScc(following),
                branchFollows=nextCode is not None and _readsScc(nextCode))
            if units is None:
                continue
            comments, pending = {}, []
            for index in segment:
                if isinstance(leaves[index][1], TextBlock):
                    pending.append(index)
                else:
                    comments[index] = pending
                    pending = []
            ordered = [leaves[i][1] for u in units for m in u
                       for i in comments[m] + [m]]
            ordered += [leaves[i][1] for i in pending]
            container = leaves[segment[0]][0]
            items = list(container.items())
            at = next(i for i, item in enumerate(items)
                      if item is leaves[segment[0]][1])
            if any(a is not leaves[i][1] for a, i in
                   zip(items[at:at + len(segment)], segment)):
                continue
            container.setItems(items[:at] + ordered + items[at + len(segment):])
    return module


def readInOpeningBarrierGap(module, dataReads):
    """Give the gap behind a body's first barrier one local read.

    Every wave then issues an LDS op as the barrier releases. When the gap
    holds no LDS op, the body's first ds_read after it moves to the end
    of the gap, ahead of the next MFMA. It crosses no wait, barrier,
    branch, LDS op or scalar load, so every lgkm count stays exact, and
    no instruction it crosses and no earlier MFMA of the body touches its
    registers. Only one read moves: a second one in the gap costs issue.
    It must be one of dataReads, the body's A/B reads, matched by identity:
    a scale read is floored against the other body's MFMAs across the loop
    edge, which this check does not see. Otherwise the body stays as it is.
    """
    leaves = _bodyLeaves(module)
    barrier = next((i for i, (_c, inst) in enumerate(leaves) if _isBarrier(inst)), None)
    if barrier is None:
        return module
    mfma = next((i for i in range(barrier + 1, len(leaves))
                 if _isMfma(leaves[i][1])), None)
    if mfma is None or any(
            isinstance(leaves[i][1], (LocalReadInstruction, LocalWriteInstruction))
            for i in range(barrier + 1, mfma)):
        return module
    read = next((i for i in range(mfma + 1, len(leaves))
                 if _incrementsLgkm(leaves[i][1]) or _isOrderFence(leaves[i][1])), None)
    if read is None or not any(leaves[read][1] is inst for inst in dataReads):
        return module
    checked = [i for i in range(read) if _isMfma(leaves[i][1]) or (
        i > mfma and not isinstance(leaves[i][1], TextBlock))]
    if not all(_mayReorder(leaves[i][1], leaves[read][1]) for i in checked):
        return module
    last = max(i for i in range(read) if _isMfma(leaves[i][1]))
    _moveLeaves(leaves, _withComments(leaves, range(last + 1, read), read), mfma,
                before=True)
    return module


def dropRelaxedFencesThatRetireNothing(bodies, relaxedFences):
    """Remove a relaxed fence lgkmcnt(N) when N covers every op in flight.

    In flight is bounded only after a full drain in the same body: at
    most the lgkm ops issued since, or N' after a later lgkmcnt(N').
    Body entry, a label, a branch or raw text leaves it unbounded. A
    wait that also carries vmcnt keeps that half. relaxedFences holds the
    waits the half schedulers relaxed (instructionScheduleHalf).
    """
    marked = {id(inst) for inst in relaxedFences}
    for body in bodies:
        bound = None
        for container, inst in _bodyLeaves(body):
            if id(inst) in marked and _isWaitCnt(inst) and (
                    bound is not None and inst.kmcnt < 0
                    and 0 < inst.dscnt and bound <= inst.dscnt):
                if inst.vlcnt >= 0 or inst.vscnt >= 0:
                    inst.dscnt = -1
                else:
                    container.removeItem(inst)
                continue
            if _isFullLgkmDrain(inst):
                bound = 0
            elif _isWaitCnt(inst) and _lgkmCount(inst) is not None:
                if bound is not None:
                    bound = min(bound, _lgkmCount(inst))
            elif _isControlFlow(inst) or (
                    isinstance(inst, TextBlock) and not _isComment(inst)):
                bound = None
            elif _mayIncrementLgkm(inst) and bound is not None:
                bound += _issuedCounts(inst)[0]


def retireScaleLoadsBeforeShadowReads(c0Schedule, c1Module, entryRegisters):
    """Make the wait ahead of the C1 scale refreshes retire the scale loads.

    Under a dual period the preloop seeds one scale epoch, so the load C0
    issues is the epoch the C0-entry refreshes read: in the C1 tail, or in
    the next C0 prologue ahead of the entry wait.  vmcnt is one in-order
    counter, so the last VMEM wait before the first of those reads covers
    the scale loads only if its count is at most the number of VMEM ops
    issued after the last scale load.  Cap it there.  The refreshes are
    the ds_reads into entryRegisters, the C0-entry scale VGPRs.

    Returns the (old, new) count when a wait was tightened, else None.
    """
    c0 = list(c0Schedule.flatitems())
    scaleLoads = [i for i, inst in enumerate(c0) if _isScaleLoad(inst)]
    if not scaleLoads:
        raise RuntimeError("C0 issues no scale load for the C0-entry scale refreshes")
    issued = sum(
        1 for inst in c0[scaleLoads[-1] + 1:]
        if _isBufferLoad(inst) or _isBufferStore(inst))
    wait, synced = None, False
    for inst in c1Module.flatitems():
        if _isDsRead(inst) and _registerIndex(
                _dsReadDstAddr(inst)[0]) in entryRegisters:
            break
        if _isBufferLoad(inst) or _isBufferStore(inst):
            issued += 1
        elif _isWaitCnt(inst) and getattr(inst, "vlcnt", -1) >= 0:
            wait, synced = (inst, issued), False
        elif _isBarrier(inst):
            synced = True
    assert wait is not None, "no VMEM wait ahead of the C1 scale refreshes"
    # The scale loads write LDS directly; other waves' bytes need the barrier too.
    assert synced, "no barrier between the last VMEM wait and the C1 scale refreshes"
    inst, limit = wait
    if inst.vlcnt <= limit:
        return None
    old = inst.vlcnt
    inst.vlcnt = limit
    inst.comment = (
        f"{getattr(inst, 'comment', '') or ''}; capped {old}->{limit}: "
        "retire the scale loads before the C0-entry scale refreshes")
    return old, limit


def relaxWaitGrForOutstandingStores(module):
    """Stop the wait_gr waits from draining the fused epilogue's D stores.

    vmcnt is a single in-order counter over every VMEM op, loads and stores
    alike, so a count sized for the global reads also forces every store issued
    after them to retire. A wait_gr exists to order the global reads against
    the local reads that follow the barrier; it has no reason to wait on a
    store, and waiting on one costs the full trip to memory.

    The post-pass in instructionSchedule cannot see this. It runs per subIterK,
    while the staged drain is woven into the partition afterwards, so at that
    point the stores do not exist yet. Hence a second pass here, against the
    final order.

    Only the trailing stores can be spared. The counter retires in order, so a
    store issued before the last outstanding load is drained either way and
    nothing can be done about it; the stores after it are pure cost. Loads are
    still fully drained, which is the whole point of the wait.

    Left the split NGLL/NLL schedule alone in practice, since there the global
    reads in flight at each seam already pushed the count past the stores --
    protection that was accidental, and that disappeared once the four-deep
    tail stopped issuing global reads of its own.
    """
    outstanding = []                      # 'l' / 's', oldest first
    for inst in module.flatitems():
        if _isBufferLoad(inst):
            outstanding.append('l')
        elif _isBufferStore(inst):
            outstanding.append('s')
        elif _isWaitCnt(inst) and inst.vlcnt >= 0:
            if _isWaitGr(inst):
                trailing = 0
                for kind in reversed(outstanding):
                    if kind != 's':
                        break
                    trailing += 1
                inst.vlcnt += trailing
            keep = min(inst.vlcnt, len(outstanding))
            del outstanding[:len(outstanding) - keep]
    return module


def _lgkmCovers(wait, issuedAfter) -> bool:
    """Whether wait retires an LDS op with issuedAfter LDS/scalar ops behind it."""
    count = _lgkmCount(wait)
    return count is not None and count <= _MAX_LGKM_WAIT and issuedAfter >= count


def _blocksBalancedRead(inst, read) -> bool:
    """Whether a balanced current-cell read may not issue after inst."""
    if _isBarrier(inst) or isinstance(inst, LocalWriteInstruction):
        return True
    readSpans = list(_instructionRegisterSpans(read))
    sources = [span for role, span in readSpans if role == "src"]
    dests = [span for role, span in readSpans if role == "dst"]
    for role, span in _instructionRegisterSpans(inst):
        if role == "dst" and any(_spansOverlap(span, x) for x in sources + dests):
            return True
        if role == "src" and any(_spansOverlap(span, x) for x in dests):
            return True
    return False


def _gapOpenForRead(gap, followerSlots) -> bool:
    """Whether a gap may take one more ds_read: it holds no load, barrier or wait, and
    with the read it stays within the per-gap ds_read budget and keeps one of its
    follower slots free."""
    work = [x for x in gap if not isinstance(x, TextBlock)]
    if any(_isBufferLoad(x) or _isBarrier(x) or _isWaitCnt(x) for x in work):
        return False
    reads = sum(1 for x in work if _isDsRead(x))
    return (reads + 1 <= _MXFP8_DATA_DS_READS
            and len(work) + 1 <= followerSlots - 1)


def deferBalancedCurrentCellWait(
        module, balancedReads,
        minGapDsReadToWait=_MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT, *, followerSlots) -> bool:
    """Spread balanced current-cell reads behind the first MFMA and drain them at their consumer.

    balancedReads are the ds_reads emitted for LRPlacements with balancedCurrentCell set,
    matched by identity. Main-loop, NGLL and NLL bodies are deferred.

    The cell scheduler issues partition 0's current-cell reads ahead of its first MFMA,
    followed by an lgkmcnt(0). The balanced reads (planHalfDisjointBalance) feed a later
    MFMA of partition 0, so they leave that prefix. When nothing else needs the
    drain, it goes, and the top vmcnt wait and barrier return behind the first MFMA. Each
    read then takes the earliest gap past the barrier gap and the gap after it that is open
    for a read (_gapOpenForRead), while staying ahead of any write to its registers, of the
    next barrier, and minGapDsReadToWait MFMAs ahead of its consumer (else the first slot
    behind the barrier). One lgkm wait goes
    right before the first instruction touching their destinations, unless an earlier wait
    retires them. Returns False, leaving the module alone, when the body does not have that shape,
    or when the barrier would move behind a buffer_load or m0 write that then issues
    ahead of it.
    """
    items = list(module.flatitems())
    first = next((k for k, inst in enumerate(items) if _isMfma(inst)), None)
    balanced = {id(inst) for inst in balancedReads}
    reads = [k for k, inst in enumerate(items) if _isDsRead(inst) and id(inst) in balanced]
    if first is None or not reads or reads[-1] > first:
        return False
    readInsts = [items[k] for k in reads]
    if any(_blocksBalancedRead(items[k], read)
           for read in readInsts for k in range(reads[0] + 1, first)
           if k not in reads):
        return False
    barrier = max((k for k in range(reads[0]) if _isBarrier(items[k])), default=None)
    if barrier is None:
        return False
    rest = [inst for k, inst in enumerate(items) if k not in reads]
    first = rest.index(items[first])
    barrier = rest.index(items[barrier])
    waits = [k for k in range(barrier + 1, first) if _isWaitCnt(rest[k])]
    pending = any(_incrementsLgkm(rest[k]) for k in range(barrier + 1, first))
    start = barrier
    while start > 0 and _isWaitCnt(rest[start - 1]):
        start -= 1
    syncs = [k for k in range(start, barrier + 1)
             if _isBarrier(rest[k]) or rest[k].vlcnt >= 0]
    drained = any(_isWaitCnt(rest[k]) and _isFullLgkmDrain(rest[k]) for k in range(start, barrier))
    if (not pending and drained and len(waits) == 1 and _isFullLgkmDrain(rest[waits[0]])
            and rest[waits[0]].vlcnt < 0 and rest[waits[0]].vscnt < 0
            and not any(rest[k].dscnt >= 0 or rest[k].kmcnt >= 0
                        for k in syncs if _isWaitCnt(rest[k]))):
        # What stays between them would issue ahead of the half's WAR barrier.
        if any(_isBufferLoad(rest[k]) or _isM0Update(rest[k]) for k in range(barrier + 1, first)):
            return False
        moved = set(syncs) | set(waits)
        head = [inst for k, inst in enumerate(rest[:first]) if k not in moved]
        rest = head + [rest[first]] + [rest[k] for k in syncs] + rest[first + 1:]
        first = len(head)
    bodyStart = first + 1
    while bodyStart < len(rest) and (_isBarrier(rest[bodyStart]) or (
            _isWaitCnt(rest[bodyStart]) and rest[bodyStart].vlcnt >= 0)):
        bodyStart += 1
    mfmas = [k for k in range(first, len(rest)) if _isMfma(rest[k])]
    dests = [span for inst in readInsts
             for role, span in _instructionRegisterSpans(inst) if role == "dst"]
    consumer = next((n for n, k in enumerate(mfmas) if _readsSpans(rest[k], dests)), None)
    if consumer is None:
        return False
    limit = mfmas[consumer]
    for read in readInsts:
        limit = min(limit, next((k for k in range(bodyStart, limit)
                                 if _blocksBalancedRead(rest[k], read)), limit))
    if bodyStart > limit:
        return False
    firstGap = 2 if bodyStart > first + 1 else 1
    slots = {}
    for read in readInsts:
        at = bodyStart
        for n in range(firstGap + 1, consumer - minGapDsReadToWait + 1):
            lo = max(mfmas[n - 1] + 1, bodyStart)
            if lo > limit:
                break
            if _gapOpenForRead(rest[lo:mfmas[n]] + slots.get(lo, []), followerSlots):
                at = lo
                break
        slots.setdefault(at, []).append(read)
    out = []
    for k, inst in enumerate(rest):
        out.extend(slots.get(k, []))
        out.append(inst)
    last = max(out.index(read) for read in readInsts)
    issuedAfter, scalar = 0, False
    for k in range(last + 1, len(out)):
        inst = out[k]
        if _isWaitCnt(inst) and not scalar and _lgkmCovers(inst, issuedAfter):
            break
        if _isWaitCnt(inst) and _isFullLgkmDrain(inst):
            break
        if any(_spansOverlap(span, x) for _role, span in _instructionRegisterSpans(inst)
               for x in dests):
            out.insert(k, SWaitCnt(
                dscnt=0 if scalar else min(issuedAfter, _MAX_LGKM_WAIT),
                comment="Wait for balanced current-cell LR"))
            break
        scalar = scalar or isinstance(inst, SMemLoadInstruction)
        if _incrementsLgkm(inst):
            issuedAfter += 1
    module.setItems(out)
    return True
