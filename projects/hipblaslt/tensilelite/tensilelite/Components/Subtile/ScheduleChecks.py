# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks and queries over scheduled subtile code. None of them rewrites it."""

from rocisa.code import Label, TextBlock
from rocisa.instruction import LocalReadInstruction, SNop
from .InstructionPredicates import (
    _MAX_LGKM_WAIT, _bodyLeaves, _dsReadDstAddr, _isBarrier, _isBufferLoad, _isBufferStore, _isVmemLoad,
    _instructionRegisterSpans, _isComment, _isControlFlow, _isDsRead, _isMfma, _isWaitCnt,
    _issuedCounts, _lgkmCount, _lgkmInFlightAfter, _mayIncrementLgkm, _registerIndex, _registerSpan, _spansOverlap,
    _vmCount, vgprIndicesOrNone,
)

_SCALE_SRDS = ("SrdMXSA", "SrdMXSB")


def _isScaleLoad(inst) -> bool:
    """A buffer load through the MXSA or MXSB SRD."""
    return _isBufferLoad(inst) and any(
        getattr(getattr(param, "regName", None), "name", None) in _SCALE_SRDS
        for param in inst.getParams())


def checkScaleLoadsRetireBeforeEntryReads(c0Schedule, c1Module, entryRegisters):
    """Raise unless the wait ahead of the C0-entry scale reads retires the
    scale loads, and no more than them.

    Under a dual period the preloop seeds one scale epoch, so the load C0
    issues is the epoch the C0-entry reads take: in the C1 tail, or in the
    next C0 prologue ahead of the entry wait.  vmcnt is one in-order
    counter, so the last VMEM wait before the first of those reads covers
    the scale loads only if its count is at most the number of VMEM ops
    issued after the last scale load.  The logical schedule sizes that wait
    (_apply_half_disjoint_sync) from the logical load order; this holds the
    final order to it both ways: a higher count leaves a scale load in
    flight, a lower one waits for loads the reads do not need.  The reads
    are the ds_reads into entryRegisters, the C0-entry scale VGPRs.

    Returns the count.
    """
    c0 = list(c0Schedule.flatitems())
    scaleLoads = [i for i, inst in enumerate(c0) if _isScaleLoad(inst)]
    if not scaleLoads:
        raise RuntimeError("C0 issues no scale load for the C0-entry scale reads")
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
        elif _isWaitCnt(inst) and _vmCount(inst) is not None:
            wait, synced = (inst, issued), False
        elif _isBarrier(inst):
            synced = True
    if wait is None:
        raise RuntimeError("no VMEM wait ahead of the C0-entry scale reads")
    # The scale loads write LDS directly; other waves' bytes need the barrier too.
    if not synced:
        raise RuntimeError(
            "no barrier between the last VMEM wait and the C0-entry scale reads")
    inst, limit = wait
    # Loads and stores share the one VMEM counter.
    count = _vmCount(inst)
    if count > limit:
        raise RuntimeError(
            f"vmcnt({count}) ahead of the C0-entry scale reads leaves a "
            f"scale load in flight; at most {limit} VMEM ops follow the last one")
    if count < limit:
        raise RuntimeError(
            f"vmcnt({count}) ahead of the C0-entry scale reads waits for "
            f"loads behind the scale loads; {limit} VMEM ops follow the last one")
    return count


def checkEntryScaleUses(module, entries, bound):
    """Raise unless a scheduled body's MFMAs read each C0-entry scale where
    the logical schedule said they would.

    ``entries`` are the entry scales (scaleRefreshEntry). ``bound`` names the
    rank to check: "firstC0Mfma", the first MFMA of this body that reads the
    scale, or "lastC1Mfma", the last one. The refresh of each scale is placed
    between those two MFMAs, so a rank that is off moves it past a reader.
    """
    first, last = {}, {}
    mfmas = [inst for inst in module.flatitems() if _isMfma(inst)]
    for rank, mfma in enumerate(mfmas):
        for register in (getattr(mfma, "mxsa", None), getattr(mfma, "mxsb", None)):
            index = _registerIndex(register)
            if index is not None:
                first.setdefault(index, rank)
                last[index] = rank
    scheduled = first if bound == "firstC0Mfma" else last
    for entry in entries:
        register = entry["canonicalVgpr"]
        if scheduled.get(register) != entry[bound]:
            raise RuntimeError(
                f"{module.name}: {entry['tensor']} entry scale v{register} has "
                f"{bound}={entry[bound]} in the logical schedule but MFMA "
                f"{scheduled.get(register)} in the scheduled body")


def lateScaleReadsPrecedeSecondHalf(module, registers, firstHalfMfmas):
    """Whether every scale read of ``registers`` issues before the barrier
    that opens the second half.

    That barrier is the first one once ``firstHalfMfmas`` MFMAs have
    issued. The second half's scale loads overwrite the buffer these reads
    come from.
    """
    pending = set(registers)
    issued = 0
    for inst in module.flatitems():
        if _isMfma(inst):
            issued += 1
        elif _isBarrier(inst) and issued >= firstHalfMfmas:
            break
        elif _isDsRead(inst):
            pending.discard(_registerIndex(getattr(inst, "dst", None)))
    return not pending


def loadsAfterBranch(module, labelName):
    """The buffer loads between the branch to labelName and the next VMEM wait.

    -> (load count, that s_waitcnt)
    """
    items = list(module.flatitems())
    start = next((i for i, inst in enumerate(items)
                  if getattr(inst, "labelName", None) == labelName), None)
    assert start is not None, f"no branch to {labelName}"
    count = 0
    for inst in items[start + 1:]:
        if _isWaitCnt(inst) and _vmCount(inst) is not None:
            return count, inst
        assert not isinstance(inst, Label), f"no VMEM wait after the branch to {labelName}"
        count += _isBufferLoad(inst)
    raise AssertionError(f"no VMEM wait after the branch to {labelName}")


def _codeText(inst) -> str:
    return str(inst).split("//", 1)[0].strip()


def readsAfterBarrier(module, labelName):
    """The LDS reads module issues behind the first barrier after labelName.

    -> code texts, or empty when anything other than a read, a wait, a scalar
    compare or control flow follows that barrier, since it could change a
    read's address before code that repeats it.
    """
    items = list(module.flatitems())
    at = next((i for i, inst in enumerate(items)
               if isinstance(inst, Label) and inst.getLabelName() == labelName), None)
    if at is None:
        return frozenset()
    barrier = next((i for i in range(at + 1, len(items)) if _isBarrier(items[i])), None)
    if barrier is None:
        return frozenset()
    reads = set()
    for inst in items[barrier + 1:]:
        if isinstance(inst, LocalReadInstruction):
            reads.add(_codeText(inst))
        elif not (_isComment(inst) or _isWaitCnt(inst) or _isControlFlow(inst)
                  or type(inst).__name__.startswith("SCmp")):
            return frozenset()
    return frozenset(reads)


def readsBehindVmemWait(items, bound, landed=frozenset()) -> bool:
    """Does straight-line code reach a VMEM wait for at most bound and then a
    barrier before its first LDS read?

    With loads retiring in order, a wait that leaves at most the bound youngest
    in flight retires every older load, and the barrier extends that to every
    wave's LDS-DMA writes. A read in landed repeats one already made of data
    that had landed; it may come first, behind nothing but waits and s_nops.
    """
    waited = False
    leading = True
    for inst in items:
        if isinstance(inst, LocalReadInstruction):
            if leading and _codeText(inst) in landed:
                continue
            return False
        if not (_isWaitCnt(inst) or _isComment(inst) or isinstance(inst, SNop)):
            leading = False
        if isinstance(inst, TextBlock):
            if _isComment(inst):
                continue
            return False
        if _isControlFlow(inst):
            return False
        if _isWaitCnt(inst):
            vm = _vmCount(inst)
            waited = waited or (vm is not None and vm <= bound)
        elif _isBarrier(inst) and waited:
            return True
    return False


class _BodySequence:
    """Modules that run back to back, given to a check as one body.

    The checks walk a body with _bodyLeaves, which asks only for items().
    Adding the modules' instructions to a Module instead would make that
    Module their parent.
    """

    def __init__(self, name, modules):
        self.name = name
        self._modules = list(modules)

    def items(self):
        return self._modules


def _mainLoopLdsSequence(bodies, origins, repeats=2):
    """bodies run ``repeats`` times back to back, each A/B instruction tagged.

    bodies are the loop's (name, module) copies in order. origins maps an
    instruction id to (body name, 'lr' or 'gr', tensor, mtIteration,
    tiles) of the placement it was emitted for. Each entry is (inst, tag),
    tag None or (kind, tensor, absolute MT, tiles, iteration, body name):
    body b of the loop issues MT b + mtIteration. Scales get no tag.
    Raises when an instruction sits in a body other than the one it was
    emitted for, since its MT would then be unknown.
    """
    seq = []
    for rep in range(repeats):
        for b, (name, body) in enumerate(bodies):
            at = rep * len(bodies) + b
            for _c, inst in _bodyLeaves(body):
                origin = origins.get(id(inst))
                if _isComment(inst) or origin is None or origin[2] not in ("A", "B"):
                    seq.append((inst, None))
                    continue
                home, kind, tensor, mt, tiles = origin
                if home != name:
                    raise RuntimeError(
                        f"{name}: {kind} of {tensor} was emitted for {home}")
                seq.append((inst, (kind, tensor, at + mt, tiles, rep, name)))
    return seq


def _tileCells(tiles):
    """The (tile, subIterK) cells of an MFMATileRange."""
    return {(t, k) for t in range(tiles.tileId_start, tiles.tileId_end)
            for k in range(tiles.subIterK_start, tiles.subIterK_end)}


def _tilesOverlap(a, b):
    return (a.tileId_start < b.tileId_end and b.tileId_start < a.tileId_end
            and a.subIterK_start < b.subIterK_end and b.subIterK_start < a.subIterK_end)


def checkMainLoopLdsOverwrites(bodies, origins):
    """Raise unless every main-loop A/B direct-to-LDS load is ordered after
    the reads of the bytes it overwrites.

    A load of MT n+2 overwrites MT n. Over two iterations laid out back to
    back (_mainLoopLdsSequence), so the back edge counts, each load of the
    second is checked: every read of its tiles comes before it, then a
    wait that retires the read, then an s_barrier. Scale loads are not
    checked.

    Returns the number of loads checked.
    """
    seq = _mainLoopLdsSequence(bodies, origins)
    overlaps = _tilesOverlap
    checked = 0

    def guarded(read, load):
        later, scalar, retired = 0, False, False
        for inst, _o in seq[read + 1:load]:
            if not retired:
                count = _lgkmCount(inst) if _isWaitCnt(inst) else None
                if count is not None and (count == 0 or (
                        not scalar and count <= _MAX_LGKM_WAIT and later >= count)):
                    retired = True
                elif type(inst).__name__.startswith("DS"):
                    later += 1
                elif _mayIncrementLgkm(inst):
                    scalar = True
            elif _isBarrier(inst):
                return True
        return False

    reads = [(i, o) for i, (_inst, o) in enumerate(seq) if o and o[0] == "lr"]
    for at, (inst, o) in enumerate(seq):
        if not (o and o[0] == "gr" and o[4] == 1 and _isBufferLoad(inst)):
            continue
        _kind, tensor, mt, tiles, _rep, name = o
        checked += 1
        for read, r in reads:
            if r[1] != tensor or r[2] != mt - 2 or not overlaps(r[3], tiles):
                continue
            if read > at or not guarded(read, at):
                raise RuntimeError(
                    f"{name}: {tensor} load {tiles.fmt_tiles()} of MT n+2 overwrites "
                    f"LDS that a read of {r[3].fmt_tiles()} in {r[5]} "
                    + ("still reads after it" if read > at else
                       "has not retired behind an s_waitcnt and s_barrier"))
    return checked


def checkMainLoopLdsReads(bodies, origins, repeats=2, needsBarrier=True):
    """Raise unless every main-loop A/B read of LDS the loop's own
    direct-to-LDS loads fill comes after those loads have landed.

    Over ``repeats`` runs of bodies laid out back to back
    (_mainLoopLdsSequence), a read of an MT the loop loads needs loads of
    its tensor and MT that cover its tiles, and each such load comes
    before it, then a VMEM wait that retires the load, then an s_barrier,
    so every wave's copy has landed. Loads retire in order. Reads of the
    MTs the preloop loads are not checked, nor are scales. An exit path
    is checked by passing its bodies in run order with ``repeats=1``.
    A single-wave workgroup (needsBarrier False) emits no s_barrier, and its
    own wait is all that orders its read behind its load.

    Returns the number of reads checked.
    """
    seq = _mainLoopLdsSequence(bodies, origins, repeats)
    loads = [(i, o) for i, (inst, o) in enumerate(seq)
             if o and o[0] == "gr" and _isBufferLoad(inst)]
    if not loads:
        return 0
    firstLoaded = min(o[2] for _i, o in loads)
    checked = 0

    def published(load, read):
        later, retired = 0, False
        for inst, _o in seq[load + 1:read]:
            if not retired:
                count = _vmCount(inst) if _isWaitCnt(inst) else None
                if count is not None and later >= count:
                    retired = True
                elif count is None:
                    later += _issuedCounts(inst)[1] or 0
            elif _isBarrier(inst):
                return True
        return retired and not needsBarrier

    for at, (_inst, o) in enumerate(seq):
        if not (o and o[0] == "lr" and o[2] >= firstLoaded):
            continue
        _kind, tensor, mt, tiles, _rep, name = o
        fills = [(load, l) for load, l in loads
                 if l[1] == tensor and l[2] == mt and _tilesOverlap(l[3], tiles)]
        filled = {cell for _load, l in fills for cell in _tileCells(l[3])}
        if not _tileCells(tiles) <= filled:
            raise RuntimeError(
                f"{name}: {tensor} read {tiles.fmt_tiles()} of an MT the loop "
                "loads has no load of " + ("its tiles" if not fills else "some of its tiles"))
        checked += 1
        for load, l in fills:
            if load > at or not published(load, at):
                raise RuntimeError(
                    f"{name}: {tensor} read {tiles.fmt_tiles()} reads LDS that a load "
                    f"of {l[3].fmt_tiles()} in {l[5]} "
                    + ("issues after it" if load > at else
                       "fills before an s_waitcnt retires it and an s_barrier"))
    return checked


def checkLocalReadsRetireBeforeMfmas(bodies):
    """Raise unless every MFMA runs after the local reads of its operands
    have retired.

    bodies are (name, module) in run order; reads left in flight by one
    body are still in flight in the next. LDS ops return in order, so a
    wait with lgkmcnt(N) retires all but the last N issued; while a scalar
    load is in flight it may return out of order and only lgkmcnt(0)
    retires anything. An MFMA that reads a register a ds_read still in
    flight writes would take whatever the register held.

    Returns the number of MFMAs checked.
    """
    inFlight, scalar, checked = [], False, 0
    for name, body in bodies:
        for _c, inst in _bodyLeaves(body):
            if _isComment(inst):
                continue
            if _isWaitCnt(inst):
                count = _lgkmCount(inst)
                if count == 0:
                    inFlight, scalar = [], False
                elif count is not None and not scalar and count <= _MAX_LGKM_WAIT:
                    inFlight = inFlight[-count:]
            elif _isMfma(inst):
                checked += 1
                for role, span in _instructionRegisterSpans(inst):
                    if role == "dst":
                        continue
                    for read in inFlight:
                        if read is not None and _spansOverlap(span, read[0]):
                            raise RuntimeError(
                                f"{name}: an MFMA reads v{span[1]} while the ds_read "
                                f"that writes it ({read[1]}) has not retired")
            elif _isDsRead(inst):
                inFlight.append((_registerSpan(inst.dst), name))
            elif _mayIncrementLgkm(inst):
                inFlight.append(None)
                scalar = True
    return checked


def checkBarriersFollowLocalReadDrain(bodies):
    """Raise unless every s_barrier of the main loop passes with no local
    read in flight.

    A barrier lets the loads behind it overwrite LDS the reads ahead of it
    took, of any tensor. bodies are the loop's (name, module) copies; they
    are walked twice so the back edge counts, and the second pass is
    checked, with the bound of _lgkmInFlightAfter.

    Returns the number of barriers checked.
    """
    bound, checked = None, 0
    for rep in range(2):
        for name, body in bodies:
            for _c, inst in _bodyLeaves(body):
                if _isComment(inst):
                    continue
                if _isBarrier(inst) and rep:
                    checked += 1
                    if bound != 0:
                        raise RuntimeError(
                            f"{name}: an s_barrier passes with "
                            + ("an unknown number of" if bound is None else f"up to {bound}")
                            + " local reads in flight")
                bound = _lgkmInFlightAfter(bound, inst)
    return checked


def _vgprSpanIndices(span):
    """The VGPR indices of a register span, empty for anything but a concrete VGPR."""
    if span is None or span[0] != "v" or not isinstance(span[1], int):
        return frozenset()
    return frozenset(range(span[1], span[1] + span[2]))


def _concreteVgprIndices(register, inst, what):
    """The VGPR indices of one operand, empty for a non-VGPR; raise for a named VGPR, whose index is unknown."""
    indices = vgprIndicesOrNone(register)
    if indices is None:
        raise RuntimeError(f"{what}, its index is unknown: {inst}")
    return frozenset(indices)


def _vgprsTouched(inst, roles=("dst", "src")):
    """Concrete VGPR indices inst names in one of roles; an MFMA with a named A operand raises."""
    regs = set()
    if "src" in roles and _isMfma(inst):
        regs |= _concreteVgprIndices(getattr(inst, "a", None), inst, "an MFMA reads a named vgpr as A")
    for role, span in _instructionRegisterSpans(inst):
        if role in roles:
            regs |= _vgprSpanIndices(span)
    return regs


def _aLoadRegisters(inst, aRegisters):
    """The VGPRs a buffer load writes when it fills the direct-to-VGPR operand, else empty."""
    if not _isVmemLoad(inst):
        return frozenset()
    # A buffer load names its destination first; one that fills LDS has none.
    params = inst.getParams()
    written = _concreteVgprIndices(params[0] if params else None, inst, "a buffer load writes a named vgpr")
    return written if written & aRegisters else frozenset()


def checkDirectToVgprLoadsRetireBeforeUse(bodies, aRegisters):
    """Raise unless every direct-to-VGPR A load has retired before anything touches its registers.

    bodies are (name, module) in run order.  The VMEM loads in flight are kept
    oldest first: the A loads with the registers they fill, every other load as
    a placeholder.  Loads retire in order, so a wait for N keeps the last N.  A
    wait that does not count VMEM ops retires nothing.  Stores are not tracked,
    which keeps more loads in flight than there are and so only makes the check
    stricter.  An MFMA that reads a register an in-flight A load fills, and any
    other instruction that reads or writes one, including a later A load into
    it or a store that reuses the set, takes whatever the register holds.

    Returns the number of A-reading MFMAs checked.
    """
    inFlight, checked = [], 0
    for name, body in bodies:
        for _c, inst in _bodyLeaves(body):
            if _isComment(inst):
                continue
            if _isWaitCnt(inst):
                count = _vmCount(inst)
                if count is not None:
                    inFlight = inFlight[-count:] if count else []
                continue
            touched = _vgprsTouched(inst)
            for load in inFlight:
                if load is not None and load & touched:
                    raise RuntimeError(
                        f"{name}: v{sorted(load & touched)[0]} is used by "
                        f"'{_codeText(inst)}' while the A load that fills it has not retired")
            if _isMfma(inst) and touched & aRegisters:
                checked += 1
            if _isVmemLoad(inst):
                inFlight.append(_aLoadRegisters(inst, aRegisters) or None)
    return checked


def checkDirectToVgprReuseGap(bodies, aRegisters, minGap):
    """Raise unless every A load issues at least minGap MFMAs after the last MFMA reading its registers.

    bodies are (name, module) in run order.  A load whose registers no earlier
    MFMA of the walked sequence reads is not held to a gap.

    Returns the number of A loads checked.
    """
    lastRead, issued, checked = {}, 0, 0
    for name, body in bodies:
        for _c, inst in _bodyLeaves(body):
            if _isMfma(inst):
                issued += 1
                for reg in _vgprsTouched(inst, ("src",)):
                    lastRead[reg] = issued
                continue
            filled = _aLoadRegisters(inst, aRegisters)
            if not filled:
                continue
            checked += 1
            for reg in sorted(filled):
                if reg in lastRead and issued - lastRead[reg] < minGap:
                    raise RuntimeError(
                        f"{name}: an A load into v{reg} issues {issued - lastRead[reg]} MFMAs after "
                        f"the last one reading it, below {minGap}")
    return checked


def checkDirectToVgprKeepsLiveA(bodies, aRegisters):
    """Raise unless no instruction overwrites an A register that an MFMA behind it still reads.

    bodies are (name, module) in run order.  The fused store of a PostLoopStoreInNll
    kernel takes registers from operand sets it believes dead, and its MFMAs moved
    behind it still need theirs: a set lent too early is read as the store's data.
    An A load refills the register, and an instruction that reads the register it
    writes keeps its value (a K mask).

    Returns the number of A-reading MFMAs checked.
    """
    leaves = [(name, inst) for name, body in bodies for _c, inst in _bodyLeaves(body) if not _isComment(inst)]
    live, checked = set(), 0
    for name, inst in reversed(leaves):
        if _isMfma(inst):
            sources = _vgprsTouched(inst, ("src",)) & aRegisters
            checked += bool(sources)
            live |= sources
            continue
        filled = _aLoadRegisters(inst, aRegisters)
        if filled:
            live -= filled
            continue
        clobbered = (_vgprsTouched(inst, ("dst",)) & live) - _vgprsTouched(inst, ("src",))
        if clobbered:
            raise RuntimeError(
                f"{name}: '{_codeText(inst)}' overwrites v{sorted(clobbered)[0]}, an A register a later MFMA reads")
    return checked
