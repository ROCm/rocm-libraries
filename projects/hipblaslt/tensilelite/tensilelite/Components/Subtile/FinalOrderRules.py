# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The rules of the final-order check (FinalOrderCheck.checkFinalOrder).

Each is a few events over the machine state that the walk follows along
every path of the emitted code:

  ReadsRetireBeforeMfmas   an MFMA reads no register a ds_read in flight writes
  BarriersFollowReadDrain  no local read is in flight at a main-loop barrier
  ScaleFixOrder            a group-read scale register is read, waited for and
                           fixed before it is used; the VALU write to MFMA distance
  ScalePrefetchPaths       a scale register read in one region and used in another
"""

from rocisa.code import Label
from rocisa.instruction import LocalReadInstruction
from .FinalOrderCheck import FinalOrderRule, _LABEL, _MFMA, _SKIP, _WAIT, _JUMPS
from .InstructionPredicates import (
    _dsReadDstAddr, _instructionRegisterSpans, _registerIndex, _registerSpan, _spansOverlap,
)
from .WaitAluInsertion import VALU_WRITE_TO_MFMA_READ_SLOTS


class ReadsRetireBeforeMfmas(FinalOrderRule):
    """Every MFMA runs after the local reads of its operands have retired.

    An MFMA that reads a register a ds_read still in flight writes would
    take whatever the register held: data and scale operands alike.
    ``requireIn``: region name prefix in which the rule must find an MFMA
    (the main loop); a walk that found none there is an error, since a pass
    that rebuilt the bodies would otherwise leave the rule with nothing to
    look at.

    Counts: "mfmas", the MFMAs checked; "regions", how many of them per region.
    """
    name = "readsRetireBeforeMfmas"
    priority = 40

    def __init__(self, requireIn=None):
        self.requireIn = requireIn

    def begin(self, check):
        self.check, self.checked = check, set()
        return True

    def mfma(self, st, _own, i):
        self.checked.add(i)
        if not st.inFlight:
            return
        flow = self.check.flow
        for span in flow.mfmaSpans[i]:
            for read in st.inFlight:
                if _spansOverlap(span, flow.readSpan[read]):
                    self.check.fail(self, i, "%s: an MFMA reads v%s while the ds_read that writes it (%s) has not retired: %s"
                                    % (self.check.where(i), span[1], flow.region[read], flow.instruction(i)))
                    return

    def finish(self):
        flow = self.check.flow
        if self.requireIn and not any(flow.region[i].startswith(self.requireIn) for i in self.checked):
            raise RuntimeError("the main-loop MFMA operand check found no MFMA")
        regions = {}
        for i in self.checked:
            regions[flow.region[i]] = regions.get(flow.region[i], 0) + 1
        return {"mfmas": len(self.checked), "regions": regions}


class _StraightLine:
    """Path state of BarriersFollowReadDrain: whether a label or a branch of a region held was passed since the last full drain."""
    __slots__ = ("broken",)

    def __init__(self, broken=False):
        self.broken = broken

    def copy(self):
        return _StraightLine(self.broken)

    def key(self):
        return self.broken


class BarriersFollowReadDrain(FinalOrderRule):
    """Every s_barrier of the regions named ``within`` passes with no local read in flight.

    A barrier lets the loads behind it overwrite LDS the reads ahead of it
    took, of any tensor.  Held on every path into the barrier: the back
    edge, and the way in from the preloop.  Within those regions the drain
    is in straight line ahead of the barrier: a label or a branch of a
    region between the two is refused, since nothing says what another way
    into that label would leave in flight.  (The labels and branches
    between the regions, the loop's own, are followed.)

    Counts: "barriers", the barriers checked.
    """
    name = "barriersFollowReadDrain"
    priority = 30

    def __init__(self, within="MAINLOOP", require=True):
        self.within, self.require = within, require

    def begin(self, check):
        self.check, self.checked = check, set()
        return True

    def newState(self):
        return _StraightLine()

    def _held(self, i):
        return self.check.flow.region[i].startswith(self.within)

    def label(self, st, own, i):
        if self._held(i):
            own.broken = True

    def other(self, st, own, i):
        if self.check.flow.succ[i] is not None and self._held(i):
            own.broken = True

    def waited(self, st, own, i):
        if self.check.flow.waitCount[i] == 0:
            own.broken = False

    def barrier(self, st, own, i):
        if not self._held(i):
            return
        self.checked.add(i)
        if own.broken or not st.drained():
            self.check.fail(self, i, "%s: an s_barrier passes with %s local reads in flight"
                            % (self.check.where(i), "an unknown number of" if own.broken or st.blocked
                               else "up to %d" % (len(st.older) + len(st.window))))

    def finish(self):
        if self.require and not self.checked:
            raise RuntimeError("the main-loop barrier check found no s_barrier")
        return {"barriers": len(self.checked)}


class _UsedUnfixed:
    """Path state of ScaleFixOrder: register -> the first MFMA that used it unfixed since it was read."""
    __slots__ = ("mfma",)

    def __init__(self, mfma=None):
        self.mfma = mfma or {}

    def copy(self):
        return _UsedUnfixed(dict(self.mfma))

    def key(self):
        return tuple(sorted(self.mfma.items()))


class ScaleFixOrder(FinalOrderRule):
    """The group-read scale registers ("perm", "modtile") are read, waited for and fixed before they are used.

    The fix-up of a scale register (v_perm_b32 with a selector of
    selectorVgprs) and the MFMAs that take it as a scale operand rely on
    the register's ds_read_b32 having returned.  The schedule places a
    fix-up at the register's first consumer and waits for the reads at the
    first consumer of the read event
    (LogicalScheduler._attach_scale_fix_ops); what is emitted is that plan
    after the instruction scheduler has interleaved reads and MFMAs.  On
    every path:
      - a fix-up or an MFMA does not read a scale register whose read is
        still in flight;
      - an MFMA does not use a register whose fix-up follows it without a
        read of the register in between;
      - a fix-up does not take its upper bytes from a register already
        fixed since it was read (the source has to be as read), nor fix a
        register a second time; it keeps its own register's lower bytes;
      - with ``spacing`` (gfx950): an MFMA is at least
        VALU_WRITE_TO_MFMA_READ_SLOTS instructions behind the fix-up of a
        scale register it reads (WaitAluInsertion.insertScaleFixMfmaWait
        pads for it; gfx1250 waits otherwise).

    A flow without a fix-up is not held to anything.  ``suffix`` is added
    to the region in the messages.  Raises OddScaleSchemeError.

    Counts: "fixUps", the fix-ups walked.
    """
    name = "scaleFixOrder"
    priority = 10
    usesScales = True

    def __init__(self, selectorVgprs, spacing=False, suffix=""):
        self.selectorVgprs, self.spacing, self.suffix = set(selectorVgprs), spacing, suffix

    def begin(self, check):
        self.check, self.scale = check, check.scale
        if not self.scale.fixOf:
            return False
        for i in sorted(self.scale.fixOf):
            if not self.scale.fixKeepsLower[i]:
                self._fail(i, "a scale fix-up does not keep its own register's lower bytes", i)
        return True

    def newState(self):
        return _UsedUnfixed()

    def _fail(self, order, what, i):
        self.check.fail(self, order, "%s: %s: %s" % (self.check.where(i, self.suffix), what, self.check.flow.text(i)))

    @staticmethod
    def _pending(st, register):
        return st.lastRead.get(register) in st.inFlight

    def read(self, st, own, i):
        register = self.scale.readOf.get(i)
        if register is not None:
            own.mfma.pop(register, None)

    def fix(self, st, own, i):
        dst, src0 = self.scale.fixOf[i]
        if self._pending(st, dst) or self._pending(st, src0):
            self._fail(i, "a scale fix-up comes before the read of v%d has been waited for"
                       % (dst if self._pending(st, dst) else src0), i)
        elif src0 != dst and src0 in st.fixed:
            self._fail(i, "a scale fix-up takes its upper bytes from v%d, which is already fixed" % src0, i)
        elif dst in st.fixed:
            self._fail(i, "a scale register is fixed twice without a read in between", i)
        used = own.mfma.pop(dst, None)
        if used is not None:
            self._fail(used, "an MFMA comes before the fix-up of its scale register v%d" % dst, used)

    def mfma(self, st, own, i):
        for register in self.scale.mfmaScales.get(i, ()):
            if self._pending(st, register):
                self._fail(i, "an MFMA comes before the read of its scale register v%d has been waited for" % register, i)
                return
            if register in st.sinceFix:
                self._fail(i, "an MFMA reads v%d with %d instruction(s) between it and the register's scale fix-up; "
                           "a VALU write needs %d" % (register, st.sinceFix[register], VALU_WRITE_TO_MFMA_READ_SLOTS), i)
                return
            if register not in st.fixed and register in self.scale.fixAt:
                own.mfma.setdefault(register, i)

    def finish(self):
        return {"fixUps": len(self.scale.fixOf)}

    def refuse(self, messages):
        from .SubtileScaleEmit import OddScaleSchemeError
        raise OddScaleSchemeError(messages[0])


class _Followed:
    """Path state of ScalePrefetchPaths, per scale register since its last read.

    dead: no longer followed (its first consumer was passed and no fix-up
    names it, or it was written by something else); needsDrain: what was
    in flight when it was read is not known, so only a full drain covers
    it; consumed: its first consumer was passed; served: it gave its upper
    bytes to another register's fix-up; moved: its address register was
    written since; partner: the reads of the registers it shares a fix-up
    with that were issued behind it, as (register, read from another
    buffer state); seen: the registers read on this path at all; start:
    the trail where the read was issued (not part of the key).
    """
    __slots__ = ("dead", "needsDrain", "consumed", "served", "moved", "partner", "seen", "start")

    def __init__(self):
        self.dead, self.needsDrain, self.consumed, self.served, self.moved = set(), set(), set(), set(), set()
        self.partner, self.seen, self.start = {}, set(), {}

    def copy(self):
        other = _Followed.__new__(_Followed)
        other.dead, other.needsDrain, other.consumed = set(self.dead), set(self.needsDrain), set(self.consumed)
        other.served, other.moved, other.seen = set(self.served), set(self.moved), set(self.seen)
        other.partner, other.start = dict(self.partner), dict(self.start)
        return other

    def key(self):
        return (frozenset(self.dead), frozenset(self.needsDrain), frozenset(self.consumed), frozenset(self.served),
                frozenset(self.moved), tuple(sorted(self.partner.items())), frozenset(self.seen))


class ScalePrefetchPaths(FinalOrderRule):
    """Every scale read of the preloop, the loop and its exits reaches its first consumer covered, on every path.

    ScaleFixOrder knows a register by what happened to it on the path; this
    rule follows each ds_read_b32 of a scale register from where it is
    issued, across regions: the entry scales the tail of a body prefetches
    for the next C0 (LogicalScheduler._place_scale_LRs_epoch), the seeds
    the preloop reads for the first epoch, and the next epoch an exit body
    loads for its NLL.

      - completion before use: the first instruction that reads the
        register (an MFMA operand, a fix-up, any other instruction), or
        writes it other than by a newer ds_read, comes after a wait that
        covers the read.  What was in flight ahead of the read counts as
        unknown unless a full drain precedes it in straight line; then
        only lgkmcnt(0) covers it.
      - no clobber: a read of ``nextEpochReads`` (the reads the schedule
        placed in a body for the epoch after it) has no consumer left in
        its own region, which would want the epoch the read replaces, and
        has one in another region; and within one region no scale
        register is consumed on both sides of a read of it.
      - fix-up order: a register that a fix-up names is followed past its
        first consumer, to the next read of it or to where the path
        leaves the module.  The entry scales of a "perm" dimension are
        read in one region and fixed in another (_entry_scales_qualify).
        Between two reads of a register that takes a fix-up there is
        exactly one, ahead of every instruction that uses the register;
        the register a fix-up takes its upper bytes from is still as
        read, and gives them to one fix-up only.  The two registers of a
        fix-up hold the same epoch: when one is read behind the other,
        the address register of the reads is not written in between, and
        it is the same register.  And no fix-up of a register read in
        another region is reached on a path without a read of its
        registers (a seed the preloop would have to issue).
      - nothing left behind: a path does not leave the module with the
        read uncovered.

    Raises OddScaleSchemeError; with a list as ``failures`` nothing is
    raised: the first failure of each read is appended to it, in the
    order of the reads, then the fix-ups reached unread.

    Counts: "reads" (scale reads), "crossRegionReads" (first consumed in
    another region than they are read in), "nextEpochReads",
    "consumerRegions" and "coverRegions" (per region: the (read, first
    consumer) and the (read, covering wait) pairs found there), "fixUps",
    "crossRegionFixUps" (fix-ups that fix or take a register read in
    another region).
    """
    name = "scalePrefetchPaths"
    priority = 20
    usesScales = True
    where = "scale prefetch (final order)"

    def __init__(self, selectorVgprs, nextEpochReads=(), failures=None):
        self.selectorVgprs, self.nextEpochReads, self.failures = set(selectorVgprs), set(nextEpochReads), failures

    # -- what an instruction does to the scale registers --------------------------------
    def _touches(self, i):
        """{register: "read", "reread" (a newer ds_read of it) or "write"} for the scale registers instruction i names."""
        flow, registers = self.check.flow, self.scale.registers
        inst = flow.items[i]
        found = {}

        def holds(span):
            if span is None or span[0] != "v" or not isinstance(span[1], int):
                return ()
            return [reg for reg in range(span[1], span[1] + span[2]) if reg in registers]

        if isinstance(inst, LocalReadInstruction):
            # dst and address only: _instructionRegisterSpans lists a ds_read's dst among its sources as well
            for reg in holds(_registerSpan(getattr(inst, "src", None))):
                found[reg] = "read"
            for reg in holds(_registerSpan(inst.dst)):
                found[reg] = "reread"
            return found
        for reg in self.scale.mfmaScales.get(i, ()):
            found[reg] = "read"
        for role, span in _instructionRegisterSpans(inst):
            for reg in holds(span):
                if role != "dst":
                    found[reg] = "read"
                else:
                    found.setdefault(reg, "write")
        return found

    def begin(self, check):
        self.check, self.scale = check, check.scale
        flow = check.flow
        self.failed = {}           # read -> its first failure
        self.unread = set()        # (fix-up, register) reached with no read of the register on the path
        self.crossRegion, self.crossRegionFixes = set(), set()
        self.consumers, self.covers = set(), set()
        self.epochReads = sum(1 for i in self.scale.readOf if id(flow.items[i]) in self.nextEpochReads)
        self.touch = {}
        self.address = {i: _registerIndex(_dsReadDstAddr(flow.items[i])[1]) for i in self.scale.readOf}
        addresses = {address for address in self.address.values() if address is not None}
        self.addressWritten = {}
        for i, inst in enumerate(flow.items):
            if flow.kind[i] in (_SKIP, _LABEL, _WAIT):
                continue
            touched = self._touches(i)
            if touched:
                self.touch[i] = touched
            if addresses and flow.kind[i] != _MFMA:
                written = {span[1] + n for role, span in _instructionRegisterSpans(inst)
                           if role == "dst" and span[0] == "v" and isinstance(span[1], int)
                           for n in range(span[2])} & addresses
                if written:
                    self.addressWritten[i] = written
        # What can be in flight when a read is issued is known only behind a full drain in straight line.
        self.unknownAhead = {}
        unknown = True
        for i, inst in enumerate(flow.items):
            if i in self.scale.readOf:
                self.unknownAhead[i] = unknown
            kind = flow.kind[i]
            if kind == _LABEL:
                unknown = True
            elif kind == _WAIT:
                if flow.waitCount[i] == 0:
                    unknown = False
            elif kind != _SKIP and (flow.opcode.get(i, "").startswith(("s_branch", "s_cbranch") + _JUMPS)
                                    or flow.blocks[i]):
                unknown = True
        for p in sorted(self.scale.readOf):
            self._holdOwnRegion(p)
        return True

    def newState(self):
        return _Followed()

    def _fail(self, p, what, i, path):
        """The first failure of read p (None: of a fix-up reached unread)."""
        flow = self.check.flow
        where = "%s: %s" % (self.check.kernel, self.where) if self.check.kernel else self.where
        message = "%s: %s: %s [%s] (path: %s)" % (where, what, flow.instruction(i), flow.region[i], " -> ".join(path))
        if p is None:
            self.check.fail(self, (len(flow.items), i), message)
        elif p not in self.failed:
            self.failed[p] = message
            self.check.fail(self, (p, 0), message)

    def _describe(self, p):
        flow = self.check.flow
        return "%s in %s" % (flow.instruction(p), flow.region[p])

    def _holdOwnRegion(self, p):
        """No clobber, within the label-free run of p's region around p."""
        flow, reg = self.check.flow, self.scale.readOf[p]
        touch = lambda j: self.touch.get(j, {}).get(reg)
        first = last = p
        while first > 0 and flow.region[first - 1] == flow.region[p] and not isinstance(flow.items[first - 1], Label):
            first -= 1
        while last + 1 < len(flow.items) and flow.region[last + 1] == flow.region[p] and not isinstance(flow.items[last + 1], Label):
            last += 1
        later = next((j for j in range(p + 1, last + 1) if touch(j) in ("read", "reread")), None)
        if later is None or touch(later) != "read":
            return
        if id(flow.items[p]) in self.nextEpochReads:
            self._fail(p, "the next epoch's read of v%d (%s) is followed in its own region by a consumer of the epoch it replaces"
                       % (reg, self._describe(p)), later, [flow.region[p]])
            return
        earlier = next((j for j in range(p - 1, first - 1, -1) if touch(j) in ("read", "reread")), None)
        if earlier is not None and touch(earlier) == "read":
            self._fail(p, "v%d is consumed on both sides of its read (%s) within one region" % (reg, self._describe(p)),
                       later, [flow.region[p]])

    # -- the walk -------------------------------------------------------------------
    def _covered(self, st, own, reg):
        return st.lastRead[reg] not in st.inFlight and reg not in own.needsDrain

    def _path(self, st, own, reg):
        return [self.check.flow.region[st.lastRead[reg]]] + st.path(own.start.get(reg))

    def _touched(self, st, own, i):
        flow, scale = self.check.flow, self.scale
        written = self.addressWritten.get(i)
        if written:
            for reg, p in st.lastRead.items():
                if reg not in own.dead and self.address[p] in written and (reg in scale.fixAt or reg in scale.partners):
                    own.moved.add(reg)
        fix = scale.fixOf.get(i)
        if fix is not None:
            for reg in set(fix):
                if reg not in own.seen:
                    self.unread.add((i, reg))
        for reg, what in self.touch.get(i, {}).items():
            p = st.lastRead.get(reg)
            if p is None or reg in own.dead or p in self.failed:
                continue
            follows = reg in scale.fixAt or reg in scale.partners
            if not self._covered(st, own, reg) and what != "reread":
                self._fail(p, "v%d is %s before its read (%s) has been waited for"
                           % (reg, "read" if what == "read" else "written", self._describe(p)), i, self._path(st, own, reg))
                continue
            if what == "read" and reg not in own.consumed:
                self.consumers.add((p, i))
                if flow.region[i] != flow.region[p]:
                    self.crossRegion.add(p)
            if what != "read" or not follows:
                own.dead.add(reg)
                continue
            own.consumed.add(reg)
            if fix is not None and reg in fix:
                dst, src0 = fix
                if flow.region[i] != flow.region[p]:
                    self.crossRegionFixes.add(i)
                if reg in st.fixed:
                    self._fail(p, "v%d is fixed twice without a read in between (%s)" % (reg, self._describe(p)) if dst == reg else
                               "a scale fix-up takes its upper bytes from v%d, which is already fixed since its read (%s)"
                               % (reg, self._describe(p)), i, self._path(st, own, reg))
                    continue
                other = src0 if dst == reg else dst
                if other != reg:
                    if dict(own.partner.get(reg, ())).get(other):
                        self._fail(p, "a scale fix-up joins v%d (%s) and v%d, read behind it from another state of the scale buffer "
                                   "(the address register was written in between, or is another one)"
                                   % (reg, self._describe(p), other), i, self._path(st, own, reg))
                        continue
                    if dst != reg:
                        if reg in own.served:
                            self._fail(p, "v%d (%s) gives its upper bytes to a second scale fix-up without a newer read"
                                       % (reg, self._describe(p)), i, self._path(st, own, reg))
                            continue
                        own.served.add(reg)
            elif reg in scale.fixAt and reg not in st.fixed:
                self._fail(p, "v%d (%s) is used ahead of its fix-up" % (reg, self._describe(p)), i, self._path(st, own, reg))

    other = mfma = fix = _touched

    def read(self, st, own, i):
        self._touched(st, own, i)
        reg = self.scale.readOf.get(i)
        if reg is None:
            return
        for other in self.scale.partners.get(reg, ()):
            p = st.lastRead.get(other)
            if p is not None and other not in own.dead:
                differs = other in own.moved or self.address[p] is None or self.address[i] != self.address[p]
                own.partner[other] = tuple(sorted(
                    [entry for entry in own.partner.get(other, ()) if entry[0] != reg] + [(reg, differs)]))
        for field in (own.dead, own.consumed, own.served, own.moved):
            field.discard(reg)
        own.partner.pop(reg, None)
        if self.unknownAhead[i]:
            own.needsDrain.add(reg)
        else:
            own.needsDrain.discard(reg)
        own.seen.add(reg)
        own.start[reg] = st.trail

    def wait(self, st, own, i):
        self._uncovered = [reg for reg in st.lastRead if reg not in own.dead and not self._covered(st, own, reg)]

    def waited(self, st, own, i):
        if self.check.flow.waitCount[i] == 0:
            own.needsDrain.clear()
        for reg in self._uncovered:
            if self._covered(st, own, reg):
                self.covers.add((st.lastRead[reg], i))

    def leave(self, st, own, cameFrom):
        for reg, p in st.lastRead.items():
            if reg not in own.dead and p not in self.failed and not self._covered(st, own, reg):
                self._fail(p, "v%d (%s) is still in flight where the path leaves the loop and its exits"
                           % (reg, self._describe(p)), cameFrom, self._path(st, own, reg))

    def finish(self):
        flow, scale = self.check.flow, self.scale
        for p in sorted(scale.readOf):
            if id(flow.items[p]) in self.nextEpochReads and p not in self.crossRegion and p not in self.failed:
                self._fail(p, "the next epoch's read of v%d has no consumer in another region" % scale.readOf[p], p, [flow.region[p]])
        if self.crossRegionFixes:
            # A read is followed from where it is issued; a fix-up of a register read in another region
            # must also not be reached on a path that has no read of its registers at all.
            for f, reg in sorted(self.unread):
                self._fail(None, "a scale fix-up is reached on a path with no read of v%d" % reg, f, [flow.region[f]])

        def perRegion(pairs, which):
            out = {}
            for pair in pairs:
                name = flow.region[pair[which]]
                out[name] = out.get(name, 0) + 1
            return out

        return {"reads": len(scale.readOf), "crossRegionReads": len(self.crossRegion), "nextEpochReads": self.epochReads,
                "consumerRegions": perRegion(self.consumers, 1), "coverRegions": perRegion(self.covers, 1),
                "fixUps": len(scale.fixOf), "crossRegionFixUps": len(self.crossRegionFixes)}

    def refuse(self, messages):
        from .SubtileScaleEmit import OddScaleSchemeError
        if self.failures is None:
            raise OddScaleSchemeError(messages[0])
        self.failures.extend(messages)
