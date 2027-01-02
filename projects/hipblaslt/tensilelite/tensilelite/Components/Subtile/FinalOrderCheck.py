# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One check of the final order of emitted subtile code.  It rewrites nothing.

The logical schedule is not the order that is emitted: emitting one body moves
reads and VALU in another, the passes behind emission drop waits and
barriers, and the fused-store arms are woven with hoisted instructions.  What
has to hold of the emitted instructions is checked here, in three layers:

  EmittedFlow      the path model: the instructions of a module in their
                   final order, the region each belongs to, and where control
                   goes from each (fall-through, s_branch / s_cbranch, the
                   long branch, an indirect jump, the end of the module).
  _State           the machine state followed along every path: which local
                   reads can be in flight and what a wait retires, which read
                   last loaded a scale register and whether it was fixed
                   since, and the distance behind a fix-up's VALU write.
  FinalOrderRule   a rule: a few events over that state.  The rules are
                   in FinalOrderRules.

checkFinalOrder walks every path once for all the rules given.
"""

import re

from rocisa.code import Label, TextBlock
from rocisa.instruction import DSLoadB32, Instruction, MXMFMAInstruction, SNop
from .InstructionPredicates import (
    _MAX_LGKM_COUNT, _MAX_LGKM_WAIT, _instructionRegisterSpans, _isBarrier, _isCodeModule,
    _isComment, _isControlFlow, _isDsRead, _isMfma, _isWaitCnt, _issuedCounts, _lgkmCount,
    _registerSpan,
)
from .WaitAluInsertion import VALU_WRITE_TO_MFMA_READ_SLOTS, scaleFixRegisters

# What is in flight where a flow is entered.
ENTRY_UNKNOWN = "unknown"      # anything: only a full drain retires a read
ENTRY_DRAINED = "drained"      # nothing

OUTSIDE_REGIONS = "outside the regions"

# Instructions of a long branch, from its s_getpc to its s_setpc (rocisa SLongBranch*).
_LONG_BRANCH_LENGTH = 5
_INDIRECT_CALL = "indirect call"
_LABEL_NAME = re.compile(r"\b(label_\w+)")
_TEXT_LABEL = re.compile(r"^(label_\w+):$")
_JUMPS = ("s_setpc", "s_swappc", "s_call")

# Instruction kinds of the walk.
_SKIP, _LABEL, _WAIT, _READ, _MFMA, _BARRIER, _OTHER = range(7)
# A slot of the in-flight window that is not a ds_read.
_NOT_A_READ = -1


def _textLabels(inst):
    """The labels of a TextBlock that holds nothing but labels, directives and comments, else None."""
    labels = []
    for line in (raw.strip() for raw in str(inst).splitlines()):
        found = _TEXT_LABEL.match(line)
        if found:
            labels.append(found.group(1))
        elif line and not line.startswith((".", "//", "/*")):
            return None
    return labels or None


class EmittedFlow:
    """The path model: a module's instructions in final order and where control goes from each.

    ``module`` is walked by instruction, whatever its modules are named.
    ``regions`` ({id(region module): label}) names where an instruction is;
    without an entry an instruction takes the name of the outermost named
    module around it, or ``name`` when it is in ``module`` itself.

    A label is a Label, or a text block that holds nothing but labels and
    directives (the aligned loop head); as raw text it still counts as
    something that may issue anything.

    Successors are fall-through, the target of s_branch / s_cbranch, and the
    long branch (s_getpc, s_add_i32 <label>, s_setpc).  A jump through a
    register loaded elsewhere (the activation call of a fused store) is
    taken as a call that returns behind the jump; what the callee issues is
    not known.  A branch to a label that is not in the module, s_endpgm and
    the end of the module leave it: the code behind is not walked.

    The flow is entered at its first instruction and at every instruction
    nothing in it leads to, with ``entry`` in flight: ENTRY_UNKNOWN, or
    ENTRY_DRAINED for a region checked on its own.
    """

    def __init__(self, module, regions=None, name="", entry=ENTRY_UNKNOWN):
        regions = regions or {}
        self.entry = entry
        self.items, self.region = [], []

        def walk(container, current):
            for item in container.items():
                if _isCodeModule(item):
                    # a region of the schedule, else the outermost named module around it
                    inner = regions.get(id(item)) or (None if current else getattr(item, "name", None))
                    walk(item, inner or current)
                else:
                    self.items.append(item)
                    self.region.append(current or OUTSIDE_REGIONS)

        walk(module, name)
        self._text = {}
        self._classify()
        self._link()

    # -- text, for messages and for the few instructions read by mnemonic ------------------
    def text(self, i):
        found = self._text.get(i)
        if found is None:
            found = self._text[i] = str(self.items[i]).strip()
        return found

    def instruction(self, i):
        """Instruction i without its comment."""
        return self.text(i).split("//")[0].strip()

    def _classify(self):
        items = self.items
        count = len(items)
        self.kind = [_OTHER] * count
        self.issued = [0] * count          # lgkm slots an instruction adds, None when unknown
        self.blocks = [False] * count      # it issues something that is not a ds_read, or it is not known what
        self.waitCount = [None] * count    # of an s_waitcnt: its lgkm count
        self.opcode = {}                   # mnemonic of control flow and raw text
        self.labelAt = {}
        self.readSpan = {}                 # ds_read -> span it writes
        self.mfmaSpans = {}                # MFMA -> spans it reads
        for i, inst in enumerate(items):
            if isinstance(inst, Label):
                self.kind[i] = _LABEL
                self.labelAt[inst.getLabelName()] = i
            elif isinstance(inst, TextBlock):
                if _isComment(inst):
                    self.kind[i] = _SKIP
                    continue
                # raw text: it may issue anything
                self.issued[i], self.blocks[i] = None, True
                labels = _textLabels(inst)
                if labels:
                    self.kind[i] = _LABEL
                    for label in labels:
                        self.labelAt[label] = i
                else:
                    text = self.text(i)
                    self.opcode[i] = text.split(None, 1)[0] if text else ""
            elif _isWaitCnt(inst):
                self.kind[i] = _WAIT
                self.waitCount[i] = _lgkmCount(inst)
            elif _isDsRead(inst):
                self.kind[i] = _READ
                self.issued[i] = 1
                self.readSpan[i] = _registerSpan(inst.dst)
            elif _isMfma(inst):
                self.kind[i] = _MFMA
                self.mfmaSpans[i] = [span for role, span in _instructionRegisterSpans(inst) if role != "dst"]
            elif _isBarrier(inst):
                self.kind[i] = _BARRIER
            else:
                issued = _issuedCounts(inst)[0]
                self.issued[i] = issued
                self.blocks[i] = issued is None or issued > 0
                if _isControlFlow(inst) or type(inst).__name__.startswith(("SSetPC", "SSwapPC", "SCall", "SEndpgm", "SAddI32")):
                    text = self.text(i)
                    self.opcode[i] = text.split(None, 1)[0] if text else ""

    def _successors(self, i):
        """[(index, or None where the path leaves the module; the edge's name, None for fall-through)]."""
        op = self.opcode.get(i, "")
        if op == "s_endpgm":
            return ((None, "s_endpgm"),)
        if op == "s_branch" or op.startswith("s_cbranch"):
            target = _LABEL_NAME.search(self.instruction(i)).group(1)
            taken = (self.labelAt.get(target), target)
            return (taken,) if op == "s_branch" else (taken, (i + 1, None))
        if op.startswith(_JUMPS):
            # the long branch: the label is added to the pc a few instructions ahead
            for j in range(i - 1, max(i - _LONG_BRANCH_LENGTH, -1), -1):
                if isinstance(self.items[j], Label):
                    break
                if self.opcode.get(j) == "s_add_i32" and _LABEL_NAME.search(self.instruction(j)):
                    target = _LABEL_NAME.search(self.instruction(j)).group(1)
                    return ((self.labelAt.get(target), target),)
            return ((i + 1, _INDIRECT_CALL),)
        return None      # fall-through

    def _link(self):
        count = len(self.items)
        self.succ = [None] * count
        reached = [False] * count
        for i in self.opcode:
            self.succ[i] = self._successors(i)
        for i in range(count):
            for target, _edge in self.succ[i] or ((i + 1, None),):
                if target is not None and target < count:
                    reached[target] = True
        self.entries = [i for i in range(count) if i == 0 or not reached[i]]

    # -- scale registers ---------------------------------------------------------------
    def scales(self, selectorVgprs):
        """The scale registers of the flow and what names them (_ScaleFacts), for the fix-up selectors given."""
        key = frozenset(selectorVgprs)
        cache = self.__dict__.setdefault("_scales", {})
        if key not in cache:
            cache[key] = _ScaleFacts(self, key)
        return cache[key]


class _ScaleFacts:
    """Scale registers: the ones an MFMA takes as a scale operand or a fix-up names.

    A fix-up is a v_perm_b32 on vgprs with a selector of selectorVgprs
    (WaitAluInsertion.scaleFixRegisters); it writes ``dst`` and takes its
    upper bytes from ``src0``.
    """

    def __init__(self, flow, selectorVgprs):
        self.registers = set()
        self.fixOf = {}            # fix-up -> (dst, src0)
        self.fixKeepsLower = {}    # fix-up -> whether src1 is dst
        self.fixAt = {}            # register -> its fix-ups
        self.partners = {}         # register -> the registers it shares a fix-up with
        self.mfmaScales = {}       # MFMA -> (mxsa, mxsb)
        self.readOf = {}           # ds_read_b32 of a scale register -> the register
        for i, inst in enumerate(flow.items):
            if flow.kind[i] == _MFMA:
                if isinstance(inst, MXMFMAInstruction) and inst.mxsa is not None and inst.mxsb is not None:
                    self.mfmaScales[i] = (inst.mxsa.regIdx, inst.mxsb.regIdx)
                    self.registers.update(self.mfmaScales[i])
            elif flow.kind[i] == _OTHER and selectorVgprs:
                fix = scaleFixRegisters(inst, selectorVgprs)
                if fix is not None:
                    dst, src0, src1 = fix
                    self.fixOf[i] = (dst, src0)
                    self.fixKeepsLower[i] = dst == src1
                    self.fixAt.setdefault(dst, []).append(i)
                    self.registers.update((dst, src0))
                    if dst != src0:
                        self.partners.setdefault(dst, set()).add(src0)
                        self.partners.setdefault(src0, set()).add(dst)
        for i, inst in enumerate(flow.items):
            if flow.kind[i] == _READ and isinstance(inst, DSLoadB32) and inst.dst.regIdx in self.registers:
                self.readOf[i] = inst.dst.regIdx


class _State:
    """The machine state on one path.

    In flight: LDS ops return in order, so a wait for N retires every
    ds_read but the N issued last.  ``window`` holds the newest slots in
    issue order (a ds_read by its index), ``older`` the reads behind them;
    lgkmcnt saturates at 15, so no wait tells those apart.  While
    anything that is not a ds_read can be in flight (``blocked``: a scalar
    load, an LDS write, raw text, the callee of an indirect jump, what was
    in flight on entry) it may return out of order, and only lgkmcnt(0)
    retires a read.

    Scale registers: ``lastRead`` is the ds_read_b32 that last loaded a
    register on this path, ``fixed`` the registers fixed since they were
    read (or since the entry), ``sinceFix`` the instruction slots behind a
    fix-up's VALU write while they are fewer than an MFMA needs.

    ``trail`` is the regions and named branches the path went through, for
    messages; it is not part of what makes two states equal.  ``rules``
    holds one path state per rule that keeps one.
    """

    __slots__ = ("blocked", "older", "window", "inFlight", "lastRead", "fixed", "sinceFix", "trail", "at", "rules")

    def __init__(self, entry):
        self.blocked = entry != ENTRY_DRAINED
        self.older, self.window, self.inFlight = set(), [], set()
        self.lastRead, self.fixed, self.sinceFix = {}, set(), {}
        self.trail, self.at = None, None
        self.rules = []

    def copy(self):
        other = _State.__new__(_State)
        other.blocked = self.blocked
        other.older, other.window, other.inFlight = set(self.older), list(self.window), set(self.inFlight)
        other.lastRead, other.fixed, other.sinceFix = dict(self.lastRead), set(self.fixed), dict(self.sinceFix)
        other.trail, other.at = self.trail, self.at
        other.rules = [None if state is None else state.copy() for state in self.rules]
        return other

    def key(self):
        return (self.blocked, frozenset(self.older), tuple(self.window),
                tuple(sorted(self.lastRead.items())), frozenset(self.fixed), tuple(sorted(self.sinceFix.items())),
                tuple(None if state is None else state.key() for state in self.rules))

    # -- the lgkm counter ------------------------------------------------------------
    def issueRead(self, i):
        self.inFlight.add(i)
        if self.blocked:
            self.older.add(i)
            return
        self.window.append(i)
        if len(self.window) > _MAX_LGKM_COUNT:
            self.older.add(self.window.pop(0))

    def block(self):
        """Something that is not a ds_read may be in flight from here on."""
        if not self.blocked:
            self.blocked = True
            self.older.update(self.window)
            self.window = []

    def wait(self, count):
        """s_waitcnt with lgkm count ``count`` (None when it does not wait on lgkm)."""
        if count is None:
            return
        if count == 0:
            self.blocked = False
            self.older, self.window, self.inFlight = set(), [], set()
        elif count <= _MAX_LGKM_WAIT and not self.blocked and count < len(self.window):
            self.older = set()
            self.window = self.window[len(self.window) - count:]
            self.inFlight = set(self.window)

    def drained(self):
        return not (self.blocked or self.inFlight)

    def path(self, since):
        """The regions and branches from the trail node ``since`` to here."""
        out, node = [], self.trail
        while node is not None and node is not since:
            out.append(node[1])
            node = node[0]
        return out[::-1]


class FinalOrderRule:
    """A rule over the machine state.  A subclass overrides the events it needs.

    The events run ahead of the instruction's own effect on the state,
    except waited().  ``priority`` orders the rules when more than one
    fails: the lowest is raised.
    """
    name = "rule"
    error = RuntimeError
    priority = 0
    usesScales = False

    def begin(self, check):
        """Before the walk.  Return False when the rule has nothing to hold in this flow."""
        self.check = check
        return True

    def newState(self):
        """The rule's own path state (with copy() and key()), or None."""
        return None

    read = mfma = fix = barrier = other = label = wait = waited = leave = None

    def finish(self):
        """After the walk: the counts the rule returns.  A rule that had nothing to look at raises here."""
        return {}

    def refuse(self, messages):
        """The rule's failures, in its order."""
        raise self.error(messages[0])


class _Failure:
    __slots__ = ("rule", "order", "message")

    def __init__(self, rule, order, message):
        self.rule, self.order, self.message = rule, order, message


class _Check:
    """One walk of a flow for a set of rules."""

    def __init__(self, flow, rules, kernel):
        self.flow, self.kernel = flow, kernel
        self.failures = []
        self.scale = None
        self.rules = []
        for rule in sorted(rules, key=lambda rule: rule.priority):
            if rule.usesScales and self.scale is None:
                self.scale = flow.scales(rule.selectorVgprs)
            if rule.begin(self) is not False:
                self.rules.append(rule)
        handlers = lambda event: [(getattr(rule, event), n) for n, rule in enumerate(self.rules)
                                  if getattr(rule, event) is not None]
        self.onRead, self.onMfma, self.onFix = handlers("read"), handlers("mfma"), handlers("fix")
        self.onBarrier, self.onOther, self.onLabel = handlers("barrier"), handlers("other"), handlers("label")
        self.onWait, self.onWaited, self.onLeave = handlers("wait"), handlers("waited"), handlers("leave")
        self.trackScales = self.scale is not None and any(rule.usesScales for rule in self.rules)
        self.spacing = any(getattr(rule, "spacing", False) for rule in self.rules)

    def where(self, i, suffix=""):
        region = self.flow.region[i] + suffix
        return "%s: %s" % (self.kernel, region) if self.kernel else region

    def fail(self, rule, order, message):
        self.failures.append(_Failure(rule, order, message))

    def run(self):
        self.states = 0
        if self.rules:
            self._walk()
        counts = {"flow": {"instructions": len(self.flow.items), "states": self.states}}
        for rule in self.rules:
            counts[rule.name] = rule.finish()
            found = sorted((f for f in self.failures if f.rule is rule), key=lambda f: f.order)
            if found:
                rule.refuse([f.message for f in found])
        return counts

    def _walk(self):
        flow, scale = self.flow, self.scale
        items, kind, region, succ = flow.items, flow.kind, flow.region, flow.succ
        blocks, waitCount = flow.blocks, flow.waitCount
        count = len(items)
        readOf = scale.readOf if self.trackScales else {}
        fixOf = scale.fixOf if self.trackScales else {}
        spacing = self.spacing
        seen = {}
        stack = []
        for entry in reversed(flow.entries):
            state = _State(flow.entry)
            state.rules = [rule.newState() for rule in self.rules]
            stack.append((entry, state, None))
        while stack:
            i, st, cameFrom = stack.pop()
            fresh = True
            while True:
                if i is None or i >= count:
                    for handler, n in self.onLeave:
                        handler(st, st.rules[n], cameFrom)
                    break
                k = kind[i]
                if fresh or k == _LABEL:
                    # a join: a state that was here already goes the same way again
                    key = st.key()
                    known = seen.setdefault(i, set())
                    if key in known:
                        break
                    known.add(key)
                    self.states += 1
                    fresh = False
                if region[i] is not st.at:
                    if st.at is not None and region[i] != st.at:
                        st.trail = (st.trail, region[i])
                    st.at = region[i]
                if k == _LABEL:
                    for handler, n in self.onLabel:
                        handler(st, st.rules[n], i)
                    if blocks[i]:
                        st.block()
                elif k == _OTHER:
                    if i in fixOf:
                        for handler, n in self.onFix:
                            handler(st, st.rules[n], i)
                        st.fixed.add(fixOf[i][0])
                        if spacing:
                            self._tick(st, i)
                            st.sinceFix[fixOf[i][0]] = 0
                    else:
                        for handler, n in self.onOther:
                            handler(st, st.rules[n], i)
                        if blocks[i]:
                            st.block()
                        if st.sinceFix:
                            self._tick(st, i)
                elif k == _READ:
                    for handler, n in self.onRead:
                        handler(st, st.rules[n], i)
                    st.issueRead(i)
                    if i in readOf:
                        st.lastRead[readOf[i]] = i
                        st.fixed.discard(readOf[i])
                    if st.sinceFix:
                        self._tick(st, i)
                elif k == _MFMA:
                    for handler, n in self.onMfma:
                        handler(st, st.rules[n], i)
                    if st.sinceFix:
                        self._tick(st, i)
                elif k == _WAIT:
                    for handler, n in self.onWait:
                        handler(st, st.rules[n], i)
                    st.wait(waitCount[i])
                    for handler, n in self.onWaited:
                        handler(st, st.rules[n], i)
                    if st.sinceFix:
                        self._tick(st, i)
                elif k == _BARRIER:
                    for handler, n in self.onBarrier:
                        handler(st, st.rules[n], i)
                    if st.sinceFix:
                        self._tick(st, i)
                following = succ[i]
                if following is None:
                    i, cameFrom = i + 1, i
                    continue
                for target, edge in following[1:]:
                    branch = st.copy()
                    self._take(branch, edge)
                    stack.append((target, branch, i))
                target, edge = following[0]
                self._take(st, edge)
                i, cameFrom = target, i
                fresh = len(following) > 1 or edge is not None

    @staticmethod
    def _take(st, edge):
        if edge is _INDIRECT_CALL:
            st.block()
        elif edge is not None:
            st.trail = (st.trail, "branch to " + edge)

    def _tick(self, st, i):
        """Count instruction i against the distance behind each fix-up's VALU write."""
        inst = self.flow.items[i]
        if not isinstance(inst, Instruction):
            return
        slots = int(inst.getParams()[0]) + 1 if isinstance(inst, SNop) else 1
        st.sinceFix = {reg: n + slots for reg, n in st.sinceFix.items() if n + slots < VALU_WRITE_TO_MFMA_READ_SLOTS}


def checkFinalOrder(flow, rules, kernel=""):
    """Hold the emitted order of ``flow`` to ``rules``, following every path once.

    Raises the first failure of the first rule (by priority) that has one,
    as that rule's error; a rule given a ``failures`` list appends to it
    instead.  ``kernel`` names the kernel in the messages.  Returns
    {rule name: its counts}, and under "flow" the instructions walked and
    the states met at the joins.
    """
    return _Check(flow, rules, kernel).run()
