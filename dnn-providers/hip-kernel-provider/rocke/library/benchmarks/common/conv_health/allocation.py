# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Does the compiler reload from a spill slot only what it stored there?

A register allocator that splits a scalar register tuple (a kernarg load of
eight SGPRs, say) may spill one piece of it and later reload the whole tuple
from that slot. The lanes it never stored come back as whatever the slot's
registers held, and the kernel reads another value's bits: wrong output on
every launch, with no diagnostic. This module finds that in the compiler's own
record of its allocation, on the host, for any arch.

The check reads the machine code the loaded compiler prints right after its
greedy register allocator (``-print-after=greedy``), where registers are still
virtual and every scalar spill and reload names its stack slot. Per function
it follows, over the control flow graph, which lanes of each scalar virtual
register are defined and which lanes each slot was stored with, and reports
every instruction that reads a lane reloaded from a slot the lane was not
stored to on every path (a path on which the program itself leaves the value
undefined stores nothing, and asks nothing):

* ``ok``: no such read;
* ``miscompiled``: the slot, the lanes and the instructions that read them;
* ``not_checkable``: why (the compiler prints no machine code, a dump the
  parser does not fully account for, a read that is right only if a store the
  compiler dropped was meant for that slot, which the dump does not say, a
  kernel that does not compile).

It judges that one property. It says nothing about any other way a compiler
can be wrong, and nothing about vector registers.

**Validity.** The check parses a compiler's debugging output, so its verdict
is trusted only for the compiler builds listed in
``library/tests/conv_instance_allocation_validated.json`` (the key scheme of
the health budgets: ``llvm<major>-<12 hex of the commit>``). For any other
build :func:`validated_for` returns None: ``conv_health alloc-check`` says so,
and the per-instance test skips. ``alloc-check --validate`` is how a build
gets listed (:func:`validate`). It does not rest on what one kernel happens to
do under one compiler: it takes every catalog kernel in which the loaded
compiler spills a scalar tuple and reads it back, plants two faults into that
compiler's own dump of each (the slot's stores removed, so a reload reads
lanes never stored; a store narrowed to one lane, the real defect's shape) and
requires each reported with exactly the lanes it unstores. A compiler that
spills no scalar tuple anywhere has nothing to lose and nothing to check,
which is a valid outcome of its own. Where a build is known to miscompile a
committed IR fixture, that fixture must be reported too.

**How the dump is made.** The kernel is compiled once more, by the loaded
COMGR, in a child process, with the print option added to its own options;
the child's standard error is the dump. Nothing else is needed on the host:
no ``llc``, no ``clang``. The product compile path is not touched. The child
goes to the COMGR pipeline past the measured-option table, as
``platform/tools/gen_compiler_options.py`` does, because a compiler that does
not know the option only ends that child, which is reported as
``not_checkable``.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import collect

#: The report's schema.
SCHEMA = "rocke.conv_allocation/v1"

OK = "ok"
MISCOMPILED = "miscompiled"
NOT_CHECKABLE = "not_checkable"
STATUSES = (OK, MISCOMPILED, NOT_CHECKABLE)

#: The backend option that makes the compiler print the machine code after
#: each run of its greedy register allocator.
DUMP_OPTIONS = ("-mllvm", "-print-after=greedy")

VALIDATED_SCHEMA = "rocke.conv_instance_allocation_validated/v2"
_TESTS = Path(__file__).resolve().parents[3] / "tests"
#: The compiler builds the check is validated on, beside the health budgets.
VALIDATED_PATH = _TESTS / "conv_instance_allocation_validated.json"
#: Where the IR fixtures live: sampled gfx950 dgrad kernels, reduced, each
#: miscompiled by the compiler builds whose record names it.
FIXTURE_DIR = _TESTS
#: A fixture every compiler spills scalar registers in (the first one made).
FIXTURE_PATH = FIXTURE_DIR / "conv_allocation_fixture_gfx950_dgrad.ll"
FIXTURE_ISA = "amdgcn-amd-amdhsa--gfx950"
#: Validation outcomes: faults planted and reported; or no scalar tuple is
#: spilled and read back anywhere, so there is nothing the compiler can lose.
VALIDATED = "validated"
NOTHING_TO_CHECK = "nothing_to_check"
FAILED = "failed"
#: How many probe instances a record keeps for the quick re-validation.
RECORDED_PROBES = 12
VALIDATE_COMMAND = (
    "python -m benchmarks.common.conv_health alloc-check --validate "
    "--record --reason '<why>'"
)


# ---------------------------------------------------------------------------
# The dump
# ---------------------------------------------------------------------------

_DUMP_TITLE = re.compile(r"^#? ?\*\*\* IR Dump After (.*?) \*\*\*:?\s*$")
_FUNCTION = re.compile(r"^# Machine code for function ([^:]+):")
_BLOCK = re.compile(r"^(?:\d+[A-Za-z]\t)?bb\.(\d+)(?:\.[^\s:(]+)?(?: \([^)]*\))?:")
_INSTRUCTION = re.compile(r"^(?:(\d+[A-Za-z])\t)?[ \t]+(\S.*)$")
_VREG = re.compile(r"^%(\d+)(?:\.([A-Za-z0-9_]+))?(?::([A-Za-z0-9_]+))?")
_OPCODE = re.compile(r"^[A-Z][A-Za-z0-9_]*$")
_SPILL = re.compile(r"^SI_SPILL_S(\d+)_(SAVE|RESTORE)$")
_SPILL_TEXT = re.compile(r"\bSI_SPILL_S\d+_(?:SAVE|RESTORE)\b")
_STACK = re.compile(r"^%stack\.\d+$")
# A frame object of the dump's listing: its index, stack id and byte size.
_FRAME_OBJECT = re.compile(r"^\s+fi#(\d+): id=(\d+) size=(\d+)")
_PHYSICAL_SCALAR = re.compile(r"^\$sgpr\d+(?:_sgpr\d+)*$")
_OPERAND_FLAGS = frozenset(
    {
        "renamable",
        "killed",
        "dead",
        "undef",
        "implicit",
        "implicit-def",
        "early-clobber",
        "internal",
        "debug-use",
    }
)


@dataclass(frozen=True)
class Operand:
    """One operand of a printed instruction. ``vreg`` is None for anything
    but a virtual register (a physical SGPR tuple is ``scalar`` with no
    ``vreg``); ``lanes`` are the 32-bit pieces it names, None when its
    sub-register index is not one this parser understands."""

    text: str
    flags: frozenset[str]
    is_def: bool
    vreg: int | None = None
    scalar: bool = False
    lanes: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Instruction:
    index: str
    opcode: str
    defs: tuple[Operand, ...]
    uses: tuple[Operand, ...]
    text: str


@dataclass
class Function:
    """One function of a dump: its blocks in print order, each block's
    successors and instructions."""

    name: str
    order: list[int] = field(default_factory=list)
    successors: dict[int, list[int]] = field(default_factory=dict)
    instructions: dict[int, list[Instruction]] = field(default_factory=dict)
    scalar_spills_in_text: int = 0
    #: ``{slot: lanes}`` of the frame objects the compiler marks as scalar
    #: spill slots (stack id 1), from the dump's frame listing.
    frame_scalar_slots: dict[str, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


def _split_top(text: str) -> list[str]:
    """``text`` split at the commas outside brackets."""
    parts, depth, current = [], 0, []
    for ch in text:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth <= 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _class_lanes(register_class: str) -> int:
    """How many 32-bit lanes a register of ``register_class`` has."""
    m = re.search(r"_(\d+)", register_class)
    return max(1, int(m.group(1)) // 32) if m else 1


def _is_scalar_class(register_class: str) -> bool:
    return "sgpr" in register_class or "sreg" in register_class


def _sub_register_lanes(index: str) -> tuple[int, ...] | None:
    """The 32-bit lanes a printed sub-register index names, in order: ``sub4``
    is lane 4 and ``sub4_sub5`` lanes 4 and 5. A wide tuple's index may be
    printed in 16-bit halves (``lo16_hi16_sub1_lo16_sub1_hi16``: lanes 0 and
    1); a half counts as its lane. None for any other spelling."""
    lanes: list[int] = []
    previous = ""
    for word in index.split("_"):
        if re.fullmatch(r"sub\d+", word):
            lane = int(word[3:])
        elif word in ("lo16", "hi16"):
            if previous.startswith("sub"):  # the half of the lane just named
                previous = word
                continue
            lane = 0
        else:
            return None
        if lane not in lanes:
            lanes.append(lane)
        previous = word
    return tuple(lanes) if lanes else None


def _operand(token: str, is_def: bool, classes: dict[int, str]) -> Operand:
    words = token.split()
    flags = set()
    while words and words[0] in _OPERAND_FLAGS:
        flags.add(words.pop(0))
    body = " ".join(words)
    is_def = is_def or "implicit-def" in flags
    if _PHYSICAL_SCALAR.match(body):
        return Operand(
            body, frozenset(flags), is_def, None, True, tuple(range(body.count("sgpr")))
        )
    m = _VREG.match(body)
    if m is None or body.startswith(("%bb.", "%stack.")):
        return Operand(body, frozenset(flags), is_def)
    vreg = int(m.group(1))
    register_class = m.group(3) or classes.get(vreg, "")
    if m.group(3):
        classes[vreg] = m.group(3)
    scalar = _is_scalar_class(register_class)
    sub = m.group(2)
    if sub is None:
        lanes: tuple[int, ...] | None = tuple(range(_class_lanes(register_class)))
    else:
        lanes = _sub_register_lanes(sub)
    return Operand(body, frozenset(flags), is_def, vreg, scalar, lanes)


def _instruction(index: str, text: str, classes: dict[int, str]) -> Instruction | None:
    body = text.split(" :: ")[0]
    body = re.sub(r", debug-location .*$", "", body).rstrip()
    if body.endswith("{"):  # the head of a bundle; its members follow
        body = body[:-1].rstrip()
    lhs, rhs = body.split(" = ", 1) if " = " in body else ("", body)
    words = rhs.split()
    lead = []
    while words and not _OPCODE.match(words[0]):
        lead.append(words.pop(0))
    if not words:
        return None
    # ``internal`` leads a bundle member that defines nothing.
    opcode = words[0]
    rest = " ".join(words[1:])
    defs = tuple(_operand(t, True, classes) for t in _split_top(lhs)) if lhs else ()
    uses = tuple(_operand(t, False, classes) for t in _split_top(rest)) if rest else ()
    return Instruction(index, opcode, defs, uses, text)


def parse_dump(
    text: str, *, after: str = "Greedy Register Allocator"
) -> list[Function]:
    """The functions of every dump in ``text`` printed after the pass whose
    title starts with ``after``, in print order (one entry per dump: three per
    function where the target runs the allocator once per register kind)."""
    functions: list[Function] = []
    current: Function | None = None
    wanted = False
    block: int | None = None
    classes: dict[int, str] = {}
    for line in text.splitlines():
        title = _DUMP_TITLE.match(line)
        if title is not None:
            wanted = title.group(1).startswith(after)
            current, block = None, None
            continue
        if not wanted:
            continue
        named = _FUNCTION.match(line)
        if named is not None:
            current = Function(named.group(1))
            functions.append(current)
            block, classes = None, {}
            continue
        if current is None:
            continue
        if _SPILL_TEXT.search(line):
            current.scalar_spills_in_text += 1
        head = _BLOCK.match(line)
        if head is not None:
            block = int(head.group(1))
            current.order.append(block)
            current.successors[block] = []
            current.instructions[block] = []
            continue
        if block is None:
            frame = _FRAME_OBJECT.match(line)
            if frame is not None and frame.group(2) == "1":
                slot = f"%stack.{frame.group(1)}"
                current.frame_scalar_slots[slot] = max(1, int(frame.group(3)) // 4)
            continue
        stripped = line.strip()
        if not stripped or stripped == "}" or stripped.startswith(("; ", "liveins:")):
            continue
        if re.fullmatch(r"\d+[A-Za-z]\t\s*}", line):
            continue
        if stripped.startswith("successors:"):
            current.successors[block] = [
                int(n) for n in re.findall(r"%bb\.(\d+)", stripped.split(";")[0])
            ]
            continue
        if line.startswith("#"):
            continue
        m = _INSTRUCTION.match(line)
        if m is None:
            current.problems.append(f"a line that is no instruction: {stripped[:80]}")
            continue
        inst = _instruction(m.group(1) or "", m.group(2), classes)
        if inst is None:
            current.problems.append(
                f"an instruction without an opcode: {stripped[:80]}"
            )
            continue
        current.instructions[block].append(inst)
    return functions


# ---------------------------------------------------------------------------
# The check of one function
# ---------------------------------------------------------------------------

# A lane's state is a tuple: ("def", origins) for a defined lane, origins
# being the (slot, slot lane) pairs it may have been reloaded from (none for
# a lane computed in place); ("undef", no origins) for a lane the program
# leaves undefined (IMPLICIT_DEF), which any bits satisfy; ("lost", slot, slot
# lane) for a lane reloaded from a slot that lane was not stored to; or
# ("doubt", slot, slot lane) for one that is lost unless a store the compiler
# dropped as undefined was that slot's (see ``KILL`` below). An absent lane is
# undefined for another reason, which this check does not judge.
_NO_ORIGIN: frozenset = frozenset()
_DEFINED = ("def", _NO_ORIGIN)
_UNDEFINED = ("undef", _NO_ORIGIN)


@dataclass(frozen=True)
class LostRead:
    """One instruction that reads a lane its slot was never stored with."""

    slot: str
    lane: int
    block: int
    index: str
    text: str


@dataclass
class FunctionVerdict:
    name: str
    status: str
    why: str = ""
    #: Stack slots scalar registers were stored to or reloaded from.
    slots: tuple[str, ...] = ()
    #: Per slot, the slot lanes read after a reload (lost ones included).
    read_lanes: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    #: Per slot, how many 32-bit lanes it holds.
    slot_lanes: Mapping[str, int] = field(default_factory=dict)
    #: Per slot, how many stores it has from a virtual register, and from a
    #: physical one.
    stores: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    lost: tuple[LostRead, ...] = ()

    def lost_lanes(self) -> dict[str, list[int]]:
        """``{slot: lanes read but never stored}``."""
        out: dict[str, set[int]] = {}
        for read in self.lost:
            out.setdefault(read.slot, set()).add(read.lane)
        return {slot: sorted(lanes) for slot, lanes in sorted(out.items())}


def _join_lane(states: Sequence[tuple | None]) -> tuple | None:
    for kind in ("lost", "doubt"):
        found = [s for s in states if s is not None and s[0] == kind]
        if found:
            return min(found)
    if any(s is None for s in states):
        return None
    # A way in on which the program leaves the lane undefined asks nothing.
    defined = [s for s in states if s[0] == "def"]
    if not defined:
        return _UNDEFINED
    if all(s == defined[0] for s in defined):
        return defined[0]
    return ("def", frozenset().union(*(s[1] for s in defined)))


def _join(states: Sequence[dict]) -> dict:
    """The state where control flow meets: a lane is lost if it is lost on
    any way in, else in doubt if it is on any, else defined if every way in
    defines it or leaves it to the program's undefined; a slot holds the lanes
    stored on every way in."""
    if len(states) == 1:
        return {"lanes": dict(states[0]["lanes"]), "slots": dict(states[0]["slots"])}
    lanes: dict = {}
    for key in set().union(*(s["lanes"] for s in states)):
        joined = _join_lane([s["lanes"].get(key) for s in states])
        if joined is not None:
            lanes[key] = joined
    slots: dict = {}
    for slot in set(states[0]["slots"]).intersection(*(s["slots"] for s in states[1:])):
        stored: dict = {}
        contents = [s["slots"][slot] for s in states]
        for lane in set().union(*contents):
            ways = [c.get(lane) for c in contents]
            joined = _join_lane(ways)
            # Not stored on some way in is lost, whatever another leaves open.
            if joined is not None and not (joined[0] == "doubt" and None in ways):
                stored[lane] = joined
        slots[slot] = stored
    return {"lanes": lanes, "slots": slots}


def _stack_slot(inst: Instruction) -> str | None:
    return next((o.text for o in inst.uses if _STACK.match(o.text)), None)


def _spilled_register(inst: Instruction) -> Operand | None:
    """The register a scalar spill stores or reloads: a virtual register, or
    a physical SGPR tuple named as an operand of its own (a live-in stored
    straight from its register)."""
    return next(
        (
            o
            for o in inst.defs + inst.uses
            if o.vreg is not None
            or (o.scalar and not o.flags & {"implicit", "implicit-def"})
        ),
        None,
    )


def check_function(fn: Function) -> FunctionVerdict:
    """The verdict of one parsed function (see the module docstring)."""
    if fn.problems:
        return FunctionVerdict(fn.name, NOT_CHECKABLE, f"the dump has {fn.problems[0]}")
    if not fn.order:
        return FunctionVerdict(fn.name, NOT_CHECKABLE, "the dump has no basic block")
    predecessors: dict[int, list[int]] = {b: [] for b in fn.order}
    for b in fn.order:
        for s in fn.successors[b]:
            if s not in predecessors:
                return FunctionVerdict(
                    fn.name, NOT_CHECKABLE, f"bb.{b} branches to an unprinted block"
                )
            predecessors[s].append(b)

    # Every instruction that names a slot the frame lists as a scalar spill
    # slot must be a scalar spill this parser reads: a renamed or new spill
    # instruction is a dump it does not understand, not a clean one. (A slot
    # nothing names any more is one the spiller gave up, and says nothing.)
    for block in fn.order:
        for inst in fn.instructions[block]:
            slot = _stack_slot(inst)
            if slot in fn.frame_scalar_slots and not _SPILL.match(inst.opcode):
                return FunctionVerdict(
                    fn.name,
                    NOT_CHECKABLE,
                    f"the dump has an instruction it does not know on the scalar "
                    f"spill slot {slot}: {inst.opcode}",
                )
    # The lanes of each slot, from the frame listing and the registers stored
    # to and reloaded from it; and its stores by the kind of register.
    slot_lanes: dict[str, int] = dict(fn.frame_scalar_slots)
    stores: dict[str, list[int]] = {}
    for block in fn.order:
        for inst in fn.instructions[block]:
            spill = _SPILL.match(inst.opcode)
            if spill is not None:
                slot = _stack_slot(inst)
                reg = _spilled_register(inst)
                if slot is not None and reg is not None and reg.lanes is not None:
                    slot_lanes[slot] = max(slot_lanes.get(slot, 0), len(reg.lanes))
                    if spill.group(2) == "SAVE":
                        stores.setdefault(slot, [0, 0])[reg.vreg is None] += 1

    lost: dict[tuple, LostRead] = {}
    doubtful: dict[str, set[int]] = {}
    read_lanes: dict[str, set[int]] = {}
    slots_seen: set[str] = set()
    parsed_spills = 0
    problems: list[str] = []

    def transfer(block: int, state: dict, report: bool) -> dict:
        nonlocal parsed_spills
        lanes: dict = dict(state["lanes"])
        slots: dict = dict(state["slots"])

        def account(status: tuple | None, inst: Instruction) -> None:
            """Count a read of a lane in ``status`` against the slot lanes it
            may come from, and record it when the lane is lost or in doubt."""
            if status is None:
                return
            if status[0] == "doubt":
                doubtful.setdefault(status[1], set()).add(status[2])
                return
            if status[0] != "lost":
                for slot, lane in status[1]:
                    read_lanes.setdefault(slot, set()).add(lane)
                return
            read_lanes.setdefault(status[1], set()).add(status[2])
            key = (status[1], status[2], block, inst.index, inst.text)
            lost.setdefault(
                key, LostRead(status[1], status[2], block, inst.index, inst.text)
            )

        def read(op: Operand, inst: Instruction) -> None:
            for lane in op.lanes or ():
                account(lanes.get((op.vreg, lane)), inst)

        def define(op: Operand, values: Sequence[tuple | None] | None = None) -> None:
            if "undef" in op.flags:  # the other lanes are not kept
                for key in [k for k in lanes if k[0] == op.vreg]:
                    del lanes[key]
            for n, lane in enumerate(op.lanes or ()):
                value = _DEFINED if values is None else values[n]
                if value is None:
                    lanes.pop((op.vreg, lane), None)
                else:
                    lanes[(op.vreg, lane)] = value

        for inst in fn.instructions[block]:
            scalars = [o for o in inst.defs + inst.uses if o.scalar]
            if report and any(o.lanes is None for o in scalars):
                problems.append(
                    f"a sub-register index it does not know: {inst.text[:80]}"
                )
            spill = _SPILL.match(inst.opcode)
            if spill is not None:
                slot = _stack_slot(inst)
                reg = _spilled_register(inst)
                if slot is None or reg is None or reg.lanes is None:
                    if report:
                        problems.append(f"a spill it cannot read: {inst.text[:80]}")
                    continue
                if report:
                    parsed_spills += 1
                    slots_seen.add(slot)
                if spill.group(2) == "SAVE":
                    stored = {}
                    for lane in reg.lanes:
                        # A physical register always holds its value.
                        status = (
                            _DEFINED
                            if reg.vreg is None
                            else lanes.get((reg.vreg, lane))
                        )
                        if status is not None and status[0] == "def":
                            stored[lane] = ("def", frozenset({(slot, lane)}))
                        elif status is not None:
                            stored[lane] = status
                    slots[slot] = stored
                    continue
                held = slots.get(slot, {})
                reloaded = [held.get(n, ("lost", slot, n)) for n in reg.lanes]
                if reg.vreg is not None:
                    define(reg, reloaded)
                    continue
                # Reloaded into a physical register, whose readers the dump
                # does not tie to it: the reload itself counts as the read.
                if report:
                    for status in reloaded:
                        account(status, inst)
                continue
            if report and "SPILL_S" in inst.opcode:
                problems.append(
                    f"a scalar spill instruction it does not know: {inst.opcode}"
                )
            if (
                inst.opcode == "KILL"
                and len(scalars) == 1
                and scalars[0].vreg is not None
            ):
                # What the spiller prints in place of a store when the value
                # is undefined. It does not name the slot. Where one slot has
                # that width it is that one, which holds "anything" here. Of
                # several, one does and the others hold what they held: a lane
                # stored before is good either way, and one that was not is in
                # doubt. Taking every slot as "anything" would pass a store
                # missing from another of them; taking none would report
                # correct code as miscompiled.
                reg = scalars[0]
                states = [lanes.get((reg.vreg, lane)) for lane in reg.lanes or ()]
                if states and all(s == _UNDEFINED for s in states):
                    width = len(states)
                    owners = [s for s, n in slot_lanes.items() if n == width]
                    if len(owners) == 1:
                        slots[owners[0]] = {n: _UNDEFINED for n in range(width)}
                        continue
                    for slot in owners:
                        good = {
                            n: s
                            for n, s in slots.get(slot, {}).items()
                            if s[0] in ("def", "undef")
                        }
                        doubt = {n: ("doubt", slot, n) for n in range(width)}
                        slots[slot] = {**doubt, **good}
                continue
            if inst.opcode == "IMPLICIT_DEF":
                for op in inst.defs:
                    if op.scalar and op.vreg is not None:
                        define(op, [_UNDEFINED] * len(op.lanes or ()))
                continue
            is_copy = (
                inst.opcode == "COPY" and len(inst.defs) == 1 and len(inst.uses) >= 1
            )
            if is_copy and inst.defs[0].scalar and inst.defs[0].vreg is not None:
                src, dst = inst.uses[0], inst.defs[0]
                if src.scalar and src.vreg is not None and "undef" not in src.flags:
                    # A copy moves a lane's state; the read that matters is the
                    # one of the instruction that consumes it.
                    values = [lanes.get((src.vreg, lane)) for lane in src.lanes or ()]
                    if len(values) == len(dst.lanes or ()):
                        define(dst, values)
                        continue
                define(dst)
                continue
            for op in inst.uses:
                judged = op.scalar and op.vreg is not None and not op.is_def
                if judged and "undef" not in op.flags and report:
                    read(op, inst)
            for op in inst.defs + tuple(o for o in inst.uses if o.is_def):
                if op.scalar and op.vreg is not None:
                    define(op)
        return {"lanes": lanes, "slots": slots}

    entry = fn.order[0]
    out: dict[int, dict] = {}
    incoming: dict[int, dict] = {}
    work = [entry]
    while work:
        block = work.pop(0)
        ins = [out[p] for p in predecessors[block] if p in out]
        if block == entry:
            ins.append({"lanes": {}, "slots": {}})
        state = _join(ins)
        incoming[block] = state
        result = transfer(block, state, report=False)
        if out.get(block) != result:
            out[block] = result
            work.extend(s for s in fn.successors[block] if s not in work)
    for block in fn.order:
        if block in incoming:
            transfer(block, incoming[block], report=True)

    if problems:
        return FunctionVerdict(fn.name, NOT_CHECKABLE, f"the dump has {problems[0]}")
    reachable = sum(
        1
        for block in incoming
        for inst in fn.instructions[block]
        if _SPILL.match(inst.opcode)
    )
    unreachable = sum(
        1
        for block in fn.order
        if block not in incoming
        for inst in fn.instructions[block]
        if _SPILL.match(inst.opcode)
    )
    if (
        reachable + unreachable != fn.scalar_spills_in_text
        or parsed_spills != reachable
    ):
        return FunctionVerdict(
            fn.name,
            NOT_CHECKABLE,
            f"the dump names {fn.scalar_spills_in_text} scalar spill instructions, "
            f"of which the parser read {parsed_spills}",
        )
    if doubtful and not lost:
        return FunctionVerdict(
            fn.name,
            NOT_CHECKABLE,
            "; ".join(
                f"{slot} is reloaded and read in lanes {sorted(lanes)} it was not "
                "stored with, unless the store the compiler dropped as undefined "
                "(KILL) was to it and not to another slot of its width"
                for slot, lanes in sorted(doubtful.items())
            ),
        )
    verdict = FunctionVerdict(
        fn.name,
        MISCOMPILED if lost else OK,
        slots=tuple(sorted(slots_seen)),
        read_lanes={s: tuple(sorted(v)) for s, v in sorted(read_lanes.items())},
        slot_lanes={s: slot_lanes[s] for s in sorted(slots_seen)},
        stores={s: (v[0], v[1]) for s, v in sorted(stores.items())},
        lost=tuple(
            sorted(lost.values(), key=lambda r: (r.slot, r.lane, r.block, r.index))
        ),
    )
    if lost:
        verdict.why = "; ".join(
            f"{slot} is reloaded and read in lanes {lanes} it was not stored with"
            for slot, lanes in verdict.lost_lanes().items()
        )
    return verdict


def _allocator_dump(functions: Sequence[Function], name: str | None) -> Function | None:
    """Of the dumps of one function (one per allocator run), the one that
    still has the scalar spills by slot: the first that names any, else the
    first."""
    mine = [f for f in functions if name is None or f.name == name]
    if not mine:
        return None
    return next((f for f in mine if f.scalar_spills_in_text), mine[0])


def check_dump(text: str, kernel_name: str | None = None) -> FunctionVerdict:
    """The verdict of the kernel ``kernel_name`` (default: the only function)
    from the compiler's standard error ``text``."""
    functions = parse_dump(text)
    if kernel_name is None:
        names = {f.name for f in functions}
        if len(names) > 1:
            return FunctionVerdict(
                "?", NOT_CHECKABLE, f"the dump has {len(names)} functions"
            )
    fn = _allocator_dump(functions, kernel_name)
    if fn is None:
        return FunctionVerdict(
            kernel_name or "?",
            NOT_CHECKABLE,
            "the compiler printed no machine code after its register allocator",
        )
    return check_function(fn)


# ---------------------------------------------------------------------------
# The dump of one compile
# ---------------------------------------------------------------------------

# Runs in the child: the kernel's own COMGR input, with the print option.
_CHILD = """
import hashlib, json, sys
from pathlib import Path
from rocke.runtime import comgr
job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
hsaco, _ = comgr._build_hsaco(
    (Path(job["ir"]).read_text(encoding="utf-8"),), isa=job["isa"], options=job["options"]
)
print("conv-allocation-code-object " + hashlib.sha256(bytes(hsaco)).hexdigest())
"""

_UNKNOWN_OPTION = "Unknown command line argument"
#: Seconds one kernel's compile may take in its child.
COMPILE_TIMEOUT_S = 900


@dataclass(frozen=True)
class Dump:
    """What one dump compile gave: the compiler's printed machine code, the
    hash of the code object it built, or why there is neither."""

    text: str = ""
    code_sha256: str | None = None
    error: str = ""


def machine_code_dump(llvm_text: str, isa: str, options: Sequence[str]) -> Dump:
    """Compile ``llvm_text`` for ``isa`` with ``options`` and the print option
    in a child process, on the COMGR this process loaded."""
    from rocke.runtime import comgr
    from rocke.tests.subprocess_launcher import (
        rocke_python_command,
        rocke_subprocess_env,
    )

    try:
        env = rocke_subprocess_env(comgr.comgr_child_env())
    except comgr.ComgrError as e:
        return Dump(error=f"no COMGR loads: {collect._one_line(e)}")
    with tempfile.TemporaryDirectory(prefix="conv_alloc_") as tmp:
        ir = Path(tmp) / "kernel.ll"
        ir.write_text(llvm_text, encoding="utf-8")
        job = Path(tmp) / "job.json"
        job.write_text(
            json.dumps(
                {"ir": str(ir), "isa": isa, "options": [*options, *DUMP_OPTIONS]}
            ),
            encoding="utf-8",
        )
        try:
            proc = subprocess.run(
                rocke_python_command("-c", _CHILD, job),
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
                timeout=COMPILE_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Dump(error=f"the compile did not finish in {COMPILE_TIMEOUT_S} s")
    built = re.search(
        r"^conv-allocation-code-object ([0-9a-f]{64})$", proc.stdout, re.MULTILINE
    )
    if proc.returncode != 0 or built is None:
        if _UNKNOWN_OPTION in proc.stderr:
            return Dump(
                error=f"the loaded compiler does not accept {DUMP_OPTIONS[1]}, so it "
                "prints no machine code"
            )
        tail = " ".join(proc.stderr.strip().splitlines()[-3:])
        return Dump(error=f"the compile failed (exit {proc.returncode}): {tail[-400:]}")
    return Dump(text=proc.stderr, code_sha256=built.group(1))


def check_ir(
    llvm_text: str,
    isa: str,
    options: Sequence[str],
    kernel_name: str | None = None,
    *,
    plant: bool = False,
) -> dict[str, Any]:
    """The record of one kernel given as LLVM IR: its status and what the
    report keeps of the verdict. ``plant=True`` also plants the two faults
    into the kernel's dump where it has a slot to plant into, and records
    whether each was reported (the record's ``probe``; see :func:`plant_faults`)."""
    dump = machine_code_dump(llvm_text, isa, options)
    if dump.error:
        return {"status": NOT_CHECKABLE, "stage": "compile", "why": dump.error}
    verdict = check_dump(dump.text, kernel_name)
    record = _kernel_record(verdict, dump.code_sha256)
    if plant and verdict.status != NOT_CHECKABLE:
        record["probe"] = plant_faults(dump.text, verdict, kernel_name)
    return record


def _kernel_record(verdict: FunctionVerdict, code_sha256: str | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "status": verdict.status,
        "kernel_name": verdict.name,
        "scalar_slots": len(verdict.slots),
        # Slots of two or more lanes: the only ones a piece can be lost from.
        "tuple_slots": sum(1 for n in verdict.slot_lanes.values() if n >= 2),
        "code_object_sha256": code_sha256,
    }
    if verdict.status == NOT_CHECKABLE:
        record["stage"] = "dump"
    if verdict.why:
        record["why"] = verdict.why
    if verdict.lost:
        reads: dict[str, list[LostRead]] = {}
        for read in verdict.lost:
            reads.setdefault(read.slot, []).append(read)
        record["lost"] = [
            {
                "slot": slot,
                "lanes": lanes,
                "reads": len(reads[slot]),
                "first_read": f"bb.{reads[slot][0].block}: {reads[slot][0].text[:160]}",
            }
            for slot, lanes in verdict.lost_lanes().items()
        ]
    return record


# ---------------------------------------------------------------------------
# Catalog instances
# ---------------------------------------------------------------------------


def _plan_kernels(inst_id: str) -> list[tuple[bool, Any]]:
    """``(is the instance's own kernel, COMGR input)`` of every kernel the
    launch plan of ``inst_id`` launches, the instance's own first."""
    from builders.common import conv_instances as harness

    inst = harness.instance_by_id(inst_id)
    built = harness.build(inst, harness.smallest_shape(inst))
    own = inst.identity
    ordered = sorted(built.kernels.items(), key=lambda item: item[0] != own)
    return [(identity == own, comgr_input) for identity, comgr_input in ordered]


def check_instance(inst_id: str, *, plant: bool = False) -> dict[str, Any]:
    """The record of one catalog instance: the status of each kernel of its
    launch plan and the worst of them (``plant``: see :func:`check_ir`). Never
    raises for the instance's own failure."""
    record: dict[str, Any] = {"status": OK, "kernels": []}
    try:
        kernels = _plan_kernels(inst_id)
    except Exception as e:  # noqa: BLE001 - recorded, the run goes on
        return {
            "status": NOT_CHECKABLE,
            "stage": "build",
            "why": f"it does not build: {type(e).__name__}: {collect._one_line(e)}",
            "kernels": [],
        }
    for own, comgr_input in kernels:
        kernel = check_ir(
            comgr_input.llvm_text,
            comgr_input.isa,
            comgr_input.options,
            comgr_input.kernel_name,
            plant=plant,
        )
        kernel["kernel_name"] = comgr_input.kernel_name
        kernel["own"] = own
        record["kernels"].append(kernel)
    statuses = {k["status"] for k in record["kernels"]}
    if MISCOMPILED in statuses:
        record["status"] = MISCOMPILED
    elif NOT_CHECKABLE in statuses:
        record["status"] = NOT_CHECKABLE
    if record["status"] != OK:
        record["why"] = "; ".join(
            f"{k['kernel_name']}: {k['why']}" for k in record["kernels"] if k.get("why")
        )
    return record


def _worker(args: tuple[str, bool]) -> tuple[str, dict]:
    inst_id, plant = args
    return inst_id, check_instance(inst_id, plant=plant)


def run(
    ids: Sequence[str],
    *,
    workers: int | None = None,
    progress=None,
    plant: bool = False,
) -> dict[str, dict]:
    """The records of ``ids``, over ``workers`` processes (each builds its
    instances' IR and waits for the child that compiles each kernel)."""
    workers = workers or collect.default_workers(len(ids))
    records: dict[str, dict] = {}
    if workers == 1:
        for inst_id in ids:
            records[inst_id] = check_instance(inst_id, plant=plant)
            if progress:
                progress(len(records), len(ids))
        return records
    with collect._pool(workers) as pool:
        futures = {pool.submit(_worker, (inst_id, plant)): inst_id for inst_id in ids}
        for fut in cf.as_completed(futures):
            try:
                inst_id, record = fut.result()
            except Exception as e:  # noqa: BLE001 - a dead worker costs its instance
                inst_id = futures[fut]
                record = {
                    "status": NOT_CHECKABLE,
                    "stage": "worker",
                    "why": f"the worker died: {type(e).__name__}: {collect._one_line(e)}",
                    "kernels": [],
                }
            records[inst_id] = record
            if progress:
                progress(len(records), len(ids))
    return records


def make_report(
    refs: Sequence[collect.InstanceRef], records: Mapping[str, dict]
) -> dict[str, Any]:
    """The report: the compiler, whether the check is validated for it, the
    counts and the records sorted by id."""
    compiler = collect.compiler_identity()
    instances = {}
    for ref in sorted(refs, key=lambda r: r.id):
        instances[ref.id] = {"label": ref.label, "arch": ref.arch, **records[ref.id]}
    counts = {status: 0 for status in STATUSES}
    kernels = 0
    # Per arch, the kernels that spill a scalar tuple: the others pass because
    # there is nothing in them the compiler could lose.
    tuple_kernels = {ref.arch: 0 for ref in refs}
    for record in instances.values():
        counts[record["status"]] += 1
        kernels += len(record["kernels"])
        tuple_kernels[record["arch"]] += sum(
            1 for k in record["kernels"] if k.get("tuple_slots")
        )
    entry = validated_for(compiler)
    return {
        "schema": SCHEMA,
        "compiler": compiler,
        "compiler_key": collect.compiler_key(compiler),
        "validated": entry is not None,
        "counts": {"instances": len(instances), "kernels": kernels, **counts},
        "tuple_kernels": dict(sorted(tuple_kernels.items())),
        "instances": instances,
    }


def check_catalog(
    *,
    arch: str | None = None,
    direction: str | None = None,
    substring: str | None = None,
    ids: Sequence[str] | None = None,
    workers: int | None = None,
    progress=None,
) -> dict[str, Any]:
    """Select catalog instances, check them and return the report."""
    refs = collect.select(
        collect.all_instances(),
        arch=arch,
        direction=direction,
        substring=substring,
        ids=ids,
    )
    records = run([r.id for r in refs], workers=workers, progress=progress)
    return make_report(refs, records)


# ---------------------------------------------------------------------------
# Which compilers the check is validated on
# ---------------------------------------------------------------------------


def load_validated(path: Path = VALIDATED_PATH) -> dict[str, Any]:
    """The validated-compilers file (an empty one when it is missing)."""
    if not Path(path).is_file():
        return {"schema": VALIDATED_SCHEMA, "compilers": {}}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != VALIDATED_SCHEMA:
        raise ValueError(
            f"{path}: schema {doc.get('schema')!r}, expected {VALIDATED_SCHEMA!r}"
        )
    return doc


def validated_for(
    compiler: Mapping[str, Any] | None, doc: Mapping[str, Any] | None = None
) -> Mapping[str, Any] | None:
    """The validation record of ``compiler``'s exact build, or None: a build
    the check was not validated on gets no verdict from it."""
    key = collect.compiler_key(compiler)
    if key is None:
        return None
    doc = load_validated() if doc is None else doc
    return doc.get("compilers", {}).get(key)


def not_validated_message(compiler: Mapping[str, Any] | None) -> str:
    key = collect.compiler_key(compiler) or "an unknown compiler"
    known = ", ".join(sorted(load_validated().get("compilers", {}))) or "none"
    return (
        f"the allocation check is not validated for this compiler ({key}; validated: "
        f"{known}). It reads the compiler's debugging output, so its verdict counts "
        f"only for a build it was validated on: {VALIDATE_COMMAND}"
    )


def _first_allocator_dump(text: str) -> tuple[int, int] | None:
    """``(start, end)`` character offsets of the dump :func:`check_dump`
    judges in ``text``."""
    starts = [
        m.start() for m in re.finditer(r"^#? ?\*\*\* IR Dump ", text, re.MULTILINE)
    ]
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(text)
        title = text[start : text.find("\n", start)]
        if "After Greedy Register Allocator" in title and _SPILL_TEXT.search(
            text, start, end
        ):
            return start, end
    return None


def _spill_lines(text: str, slot: str) -> Iterator[re.Match]:
    """The stores of a virtual register to ``slot``: the register, its class
    and the type the printer may add (``%7:sgpr_64(p4)``)."""
    pattern = (
        r"^.*\bSI_SPILL_S\d+_SAVE (?:killed )?(%\d+)(:[A-Za-z0-9_]+)(\([^)]*\))?, "
        rf"{re.escape(slot)},.*$"
    )
    return re.finditer(pattern, text, re.MULTILINE)


def plant_removed_stores(text: str, slot: str) -> str:
    """``text`` with every store to ``slot`` deleted from the judged dump: its
    reloads then read lanes no path stored."""
    span = _first_allocator_dump(text)
    if span is None:
        return text
    body = text[span[0] : span[1]]
    for m in reversed(list(_spill_lines(body, slot))):
        body = body[: m.start()] + body[m.end() + 1 :]
    return text[: span[0]] + body + text[span[1] :]


def plant_narrowed_stores(text: str, slot: str, lane: int) -> str:
    """``text`` with every store to ``slot`` storing a register of which only
    ``lane`` is defined: the fault of an allocator that spills one piece of a
    split tuple."""
    span = _first_allocator_dump(text)
    if span is None:
        return text
    body = text[span[0] : span[1]]
    fresh = 1 + max((int(n) for n in re.findall(r"%(\d+)", body)), default=0)
    for m in reversed(list(_spill_lines(body, slot))):
        reg, register_class = m.group(1), m.group(2)
        line = m.group(0).replace(
            f"{reg}{register_class}{m.group(3) or ''}", f"%{fresh}{register_class}", 1
        )
        copy = (
            f"  undef %{fresh}.sub{lane}{register_class} = COPY "
            f"{reg}.sub{lane}{register_class}"
        )
        body = body[: m.start()] + copy + "\n" + line + body[m.end() :]
        fresh += 1
    return text[: span[0]] + body + text[span[1] :]


def probe_slot(verdict: FunctionVerdict) -> str | None:
    """The slot of a judged kernel to plant faults into, or None: a slot of
    two or more lanes, stored from virtual registers only (what the planting
    rewrites), reloaded and read in a lane it does hold; of those, the one
    read in the most such lanes (the first by name among equals)."""
    lost = verdict.lost_lanes()
    best, held_best = None, 0
    for slot, lanes in sorted(verdict.read_lanes.items()):
        virtual, physical = verdict.stores.get(slot, (0, 0))
        held = sum(1 for n in lanes if n not in lost.get(slot, ()))
        if verdict.slot_lanes.get(slot, 0) < 2 or not virtual or physical:
            continue
        if held > held_best:
            best, held_best = slot, held
    return best


def plant_faults(
    dump_text: str, verdict: FunctionVerdict, kernel_name: str | None = None
) -> dict[str, Any] | None:
    """Plant the two faults into the judged kernel's own dump and say whether
    the check reports each with exactly the lanes it unstores (the lanes the
    kernel already loses stay lost). None when the kernel has no slot to plant
    into (:func:`probe_slot`).

    ``removed``: every store to the slot is deleted, so each lane read after
    a reload is one no path stored. ``narrowed``: every store keeps one lane
    (one that is not read where there is one, so that every read lane is
    lost; else the first read one)."""
    slot = probe_slot(verdict)
    if slot is None:
        return None
    span = _first_allocator_dump(dump_text)
    body = dump_text[span[0] : span[1]] if span else ""
    rewritable = len(list(_spill_lines(body, slot)))
    if rewritable != verdict.stores[slot][0]:
        # The planter's own limit, said rather than passed over.
        return {
            "slot": slot,
            "plants": [],
            "unplantable": f"{rewritable} of the {verdict.stores[slot][0]} stores to "
            f"{slot} can be rewritten",
        }
    lost = verdict.lost_lanes()
    read = list(verdict.read_lanes[slot])
    width = verdict.slot_lanes[slot]
    unread = [n for n in range(width) if n not in read]
    held = [n for n in read if n not in lost.get(slot, ())]
    keep = unread[0] if unread else held[0]
    plants = []
    for kind, text, gone in (
        ("removed", plant_removed_stores(dump_text, slot), read),
        (
            "narrowed",
            plant_narrowed_stores(dump_text, slot, keep),
            [n for n in read if n != keep],
        ),
    ):
        expected = {k: v for k, v in {**lost, slot: sorted(gone)}.items() if v}
        found = check_dump(text, kernel_name)
        plants.append(
            {
                "kind": kind,
                "expected": expected,
                "found": found.lost_lanes(),
                "reported": found.status == (MISCOMPILED if expected else OK)
                and found.lost_lanes() == expected,
            }
        )
    return {"slot": slot, "lanes": width, "read": read, "keep": keep, "plants": plants}


@dataclass
class Validation:
    """What :func:`validate` found for the loaded compiler."""

    key: str | None
    #: ``validated``, ``nothing_to_check`` or ``failed``.
    outcome: str
    lines: list[str]
    kernels: int = 0
    #: Kernels with a scalar slot of two or more lanes.
    tuple_kernels: int = 0
    #: ``(instance id, kernel name)`` of every kernel faults were planted into.
    probes: list[tuple[str, str]] = field(default_factory=list)
    #: ``{fixture file name: {slot: lanes}}`` this compiler loses.
    miscompiles: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    #: Catalog instances the unmodified check reports as miscompiled.
    miscompiled_instances: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.outcome in (VALIDATED, NOTHING_TO_CHECK)


def check_fixture(name: str) -> tuple[str, dict[str, list[int]], str]:
    """``(status, lost lanes by slot, why)`` of the IR fixture ``name`` under
    the loaded compiler."""
    path = FIXTURE_DIR / Path(name).name
    if not path.is_file():
        return NOT_CHECKABLE, {}, f"the fixture {path.name} is missing"
    dump = machine_code_dump(path.read_text(encoding="utf-8"), FIXTURE_ISA, ["-O3"])
    if dump.error:
        return NOT_CHECKABLE, {}, dump.error
    verdict = check_dump(dump.text)
    return verdict.status, verdict.lost_lanes(), verdict.why


def validate(
    recorded: Mapping[str, Any] | None = None,
    *,
    ids: Sequence[str] | None = None,
    miscompiled: Sequence[str] = (),
    workers: int | None = None,
    progress=None,
) -> Validation:
    """Validate the check on the loaded compiler.

    Every instance of ``ids`` (default: every catalog instance) is checked
    with the two faults planted into each kernel that has a slot for them
    (:func:`plant_faults`). The outcome is

    * ``failed`` when a dump is not fully accounted for, when a planted fault
      is not reported with exactly its lanes, or when a fixture this build is
      known to miscompile (``recorded["miscompiles"]`` and ``miscompiled``,
      fixture file names) is not reported, or not with its recorded lanes;
    * ``nothing_to_check`` when no kernel spills a scalar tuple and reads it
      back, so the compiler has nothing to lose;
    * ``validated`` otherwise.

    A catalog kernel the unmodified check reports is a finding, listed in
    ``miscompiled_instances``; it does not make the check invalid."""
    key = collect.compiler_key(collect.compiler_identity())
    result = Validation(key, FAILED, [])
    failures: list[str] = []
    known = dict((recorded or {}).get("miscompiles", {}))
    for name in miscompiled:
        known.setdefault(Path(name).name, None)
    for name, want in sorted(known.items()):
        status, lost, why = check_fixture(name)
        if status != MISCOMPILED or (want is not None and lost != dict(want)):
            failures.append(
                f"the fixture {name} should be miscompiled"
                + (f" {dict(want)}" if want else "")
                + f"; found {status} {lost or why}"
            )
        else:
            result.miscompiles[name] = lost
            result.lines.append(f"fixture {name}: miscompiled {lost}, as it must be")
    refs = (
        collect.all_instances()
        if ids is None
        else collect.select(collect.all_instances(), ids=list(ids))
    )
    records = run([r.id for r in refs], workers=workers, progress=progress, plant=True)
    unreported: list[str] = []
    undumped: list[str] = []
    uncompiled = 0
    plants = 0
    for inst_id in sorted(records):
        record = records[inst_id]
        if record["status"] == MISCOMPILED:
            result.miscompiled_instances.append(inst_id)
        if not record["kernels"] and record["status"] == NOT_CHECKABLE:
            uncompiled += 1
        for kernel in record["kernels"]:
            result.kernels += 1
            name = kernel["kernel_name"]
            if kernel["status"] == NOT_CHECKABLE:
                if kernel.get("stage") == "dump":
                    undumped.append(f"{inst_id} ({name}): {kernel.get('why')}")
                else:
                    uncompiled += 1
                continue
            result.tuple_kernels += kernel["tuple_slots"] > 0
            probe = kernel.get("probe")
            if probe is None:
                continue
            if probe.get("unplantable"):
                unreported.append(f"{inst_id} ({name}): {probe['unplantable']}")
                continue
            result.probes.append((inst_id, name))
            for plant in probe["plants"]:
                plants += 1
                if not plant["reported"]:
                    unreported.append(
                        f"{inst_id} ({name}): {probe['slot']} {plant['kind']}: expected "
                        f"lost {plant['expected']}, found {plant['found']}"
                    )
    result.lines.append(
        f"{len(records)} instances, {result.kernels} kernels: {result.tuple_kernels} "
        f"spill a scalar tuple, {len(result.probes)} of them read it back"
        + (f"; {uncompiled} do not compile here" if uncompiled else "")
    )
    for label, items in (
        ("a dump the check does not account for", undumped),
        ("a planted fault not reported", unreported),
    ):
        if items:
            failures.append(f"{len(items)} x {label}; first: {items[0]}")
    if result.probes:
        result.lines.append(
            f"{plants} faults planted into the dumps of {len(result.probes)} kernels: "
            f"{plants - len(unreported)} reported with exactly their lanes"
        )
    if result.miscompiled_instances:
        result.lines.append(
            f"FINDING: {len(result.miscompiled_instances)} catalog instance(s) are "
            f"miscompiled; first: {result.miscompiled_instances[0]}"
        )
    if failures:
        result.lines.extend(f"FAIL: {f}" for f in failures)
    elif result.probes:
        result.outcome = VALIDATED
    else:
        result.outcome = NOTHING_TO_CHECK
        result.lines.append(
            "nothing to check on this compiler: no scalar tuple is spilled and read "
            "back, so no lane of one can be lost"
        )
    return result


def revalidate(
    recorded: Mapping[str, Any], *, workers: int | None = None
) -> Validation:
    """Validate again a compiler build the file records, quickly: on the
    probe instances its record keeps, where they still give a kernel to plant
    into; on every instance when none of them does (the catalog moved on)."""
    probes = [i for i in recorded.get("probe_instances", ()) if i in _catalog_ids()]
    if probes:
        result = validate(recorded, ids=probes, workers=workers)
        if result.outcome != NOTHING_TO_CHECK:
            return result
    if recorded.get("outcome") == NOTHING_TO_CHECK and not probes:
        # Nothing was planted then; the fixtures are all there is to repeat.
        return validate(recorded, ids=[], workers=workers)
    return validate(recorded, workers=workers)


def _catalog_ids() -> frozenset[str]:
    return frozenset(r.id for r in collect.all_instances())


def record_validation(
    result: Validation, reason: str, path: Path = VALIDATED_PATH
) -> dict[str, Any]:
    """Write ``result`` as the loaded compiler's entry of the validated file
    and return the entry. Refuses a validation that did not pass."""
    if not result.passed or result.key is None:
        raise ValueError("only a validation that passed is recorded")
    doc = load_validated(path)
    entry: dict[str, Any] = {
        "outcome": result.outcome,
        "kernels": result.kernels,
        "tuple_kernels": result.tuple_kernels,
        "probes": len(result.probes),
        # Every RECORDED_PROBES-th or so, so the quick re-validation spans the
        # catalogs instead of one family.
        "probe_instances": _spread(
            sorted({inst_id for inst_id, _ in result.probes}), RECORDED_PROBES
        ),
    }
    if result.miscompiles:
        entry["miscompiles"] = result.miscompiles
    entry["evidence"] = reason
    doc.setdefault("compilers", {})[result.key] = entry
    doc["compilers"] = dict(sorted(doc["compilers"].items()))
    Path(path).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return entry


def _spread(items: Sequence[str], count: int) -> list[str]:
    """``count`` of ``items``, evenly spaced, in order (all when fewer)."""
    if len(items) <= count:
        return list(items)
    return [items[(n * len(items)) // count] for n in range(count)]


def write_report(report: Mapping[str, Any], path: Path | None) -> None:
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if path is None:
        sys.stdout.write(text)
    else:
        Path(path).write_text(text, encoding="utf-8")
