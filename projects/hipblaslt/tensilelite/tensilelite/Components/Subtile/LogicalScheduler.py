# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""MFMATile-based logical scheduler.

Builds a logical schedule using MFMA tile indices as the core primitive,
with explicit per-operation load granularity for GR/LR on A, B, SA, SB.

The schedule is built in these passes:
  place_LRs                — place LRs based on their granularities
  assign_vgpr_tiles        — assign physical vgprTileIds with per-tensor free-lists
  place_GRs                — place GRs
  annotate_deps            — annotate raw per-op dependencies
  remove_unnecessary_gr_deps — remove redundant LR→GR deps
  remove_unnecessary_lr_deps — remove redundant GR→LR deps covered by MFMA syncs
  remove_cross_deps        — replace cross-subIterK deps with wait preOps
  insert_gr_lr_inc         — insert lr_inc/gr_inc preOps at MT transitions
  group                    — serialize and group (produce paths for instructionSchedule)
  remove_wait_lr_sync      — remove redundant wait_lr_sync after grouping
  remove_wait_gr_sync      — drop redundant wait_gr_sync on interior partition s1
  emit                     — produce List[EmittedModule] with before-link chains
"""

from __future__ import annotations
from ...ExecutionPolicy import hasStaticAssignment
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, ClassVar, Dict, List, NamedTuple, Optional, Tuple, Union
from bisect import bisect_left
from contextlib import contextmanager
import copy
import io
import math
import re

from rocisa.instruction import SBitcmp1B32

from rocisa.code import Module
from .ScheduleTypes import (
    AnnotatedSchedule,
    AugmentedSchedule,
    EmittedSchedule,
    LogicalSchedule,
    PartitionSchedule,
)
from rocisa.instruction import Instruction, \
    MFMAInstruction, MXMFMAInstruction, VCvtPkF32toBF16, VCvtPkF32toFP16

from ...Common.GlobalParameters import globalParameters
from ...Common import isMxf4SubtilePath, persistentSpatialCluster, plsinBlockSchedTile
from ...Common.Utilities import storeCachelineAlignEnabled
from .SubtileScaleEmit import SCALE_SUBTILES_PER_GROUP
from .SubtileLgkmWait import assignCountedLgkmWaits


# ds_load_b128 reads 4 contiguous VGPRs.
DS_B128_VGPRS = 4

# PostLoopStoreInNll store-init weave unit kinds (B2): the split-unit contract
# between the producer KernelWriterAssembly._splitHoistableStoreInit and the
# consumer _weaveStoreInitIntoLoop (below). Each hoistable unit is a 2-tuple:
#   (WEAVE_UNIT_ALU,   inst)      one scatterable pure-ALU / RegSet instruction,
#                                 dropped one-per-MFMA-gap (SCC carry chains kept
#                                 together via readsSccCarry)
#   (WEAVE_UNIT_BLOCK, [insts])   a self-contained branch/label/compare region,
#                                 dropped CONTIGUOUSLY into one gap so a taken
#                                 branch never jumps across an interleaved loop MFMA
WEAVE_UNIT_ALU = 'alu'
WEAVE_UNIT_BLOCK = 'block'

# Number of MT0 buffer_load atoms per cluster in the preloop GR interleave.
# Every tuned solution that set the former PreloopGRClusterSize parameter used 6
# with no variation, so it is a constant rather than a tuning axis.
PRELOOP_GR_CLUSTER_SIZE = 6

# Bound on the main-loop copies of every assignment path.  A copy is a full
# loop body, so this is the code-size bound: the free-list search gives up
# after this many unroll iterations and the deterministic lcm formula may not
# exceed it.  Shipped kernels and the test corpus use at most 6.
MAX_UNROLL = 8

# MFMAs that must issue between the last read of a direct-to-VGPR operand register
# and the global load that overwrites it.  No documented rule covers a VMEM write
# over a register an earlier MFMA reads as SrcA/SrcB, so this is a margin that keeps
# the load behind the MFMA's operand read.
DTV_MIN_MFMA_GAP = 4


class UnschedulableKernelError(RuntimeError):
    """The scheduler cannot fit this candidate kernel within its resources.

    Raised for a valid solution whose schedule does not fit.  It derives from
    RuntimeError so getSourceFileString drops the one kernel instead of
    aborting the whole build or tuning run.
    """


class DtvReuseGapError(UnschedulableKernelError):
    """A direct-to-VGPR load overwrites a register fewer than DTV_MIN_MFMA_GAP MFMAs after its last read."""


class DtvRingLoad(NamedTuple):
    """One late-ring A load: the tiles [tile_start, tile_end) of one window, issued in slot `slot` of the body.

    mt is 1 when the load is for the next DepthU, which the previous body issues.
    """
    window: int
    tile_start: int
    tile_end: int
    mt: int
    slot: int


def _dtv_ring_slot_plan(ring: int, num_windows: int, num_a_tiles: int, num_b_tiles: int) -> List[DtvRingLoad]:
    """Where the loads of a late A ring go, in window then tile order.

    Window W reads set W % ring, so the set's previous reader is window W - ring, whose last read of the tile at
    position p is MFMA number (W - ring) * c + (p + 1) * nb of the stream (a slot issues c = tiles A * tiles B
    MFMAs, A tile major).  A load issued in window slot W - ring + j is counted at the first MFMA of the slot
    (_check_dtv_mfma_gap), so it keeps j * c + 1 - (p + 1) * nb MFMAs from that read.  Each tile takes the earliest
    slot j in 1..ring - 1 that keeps DTV_MIN_MFMA_GAP; the tiles of one window and slot are one load.  A slot before
    the body starts belongs to the previous body, whose load is for the next DepthU.
    Raises DtvReuseGapError when some tile finds no slot, that is, the ring is too small.
    """
    c = num_a_tiles * num_b_tiles
    plan = []
    for window in range(num_windows):
        slots = []
        for p in range(num_a_tiles):
            slot = next((j for j in range(1, ring)
                         if j * c + 1 - (p + 1) * num_b_tiles >= DTV_MIN_MFMA_GAP), None)
            if slot is None:
                raise DtvReuseGapError(
                    f"direct-to-vgpr A ring of {ring} sets leaves tile {p} of window {window} no load slot "
                    f"{DTV_MIN_MFMA_GAP} MFMAs behind the last read of its registers")
            slots.append(slot)
        start = 0
        for p in range(1, num_a_tiles + 1):
            if p < num_a_tiles and slots[p] == slots[start]:
                continue
            issue = window - ring + slots[start]
            behind = issue < 0
            plan.append(DtvRingLoad(window, start, p, int(behind), issue + num_windows if behind else issue))
            start = p
    return plan


def _checkout_tile(pool, numRegs, tag):
    """Check out one VGPR tile as a single contiguous block: 4-aligned when it is whole b128s, else even-aligned (or 1 for a single VGPR)."""
    from .Kernel import RegisterTileInfo
    # Whole-b128 tiles get 4-VGPR alignment; smaller tiles aren't padded up to 4
    # (which would waste registers and can break occupancy).  A tile that is not
    # whole b128s (fp6: 6) only needs the even start every VGPR tuple does;
    # 4-alignment would pad each to 8.
    align = DS_B128_VGPRS if numRegs % DS_B128_VGPRS == 0 else min(numRegs, 2)
    base = pool.checkOutAligned(numRegs, align, tag=tag)
    tile = RegisterTileInfo(pool)
    for k in range(numRegs):
        tile.append(base + k)
    return tile


def _checkin_tile(tile):
    """Return a contiguous tile to its pool via its base-register handle."""
    tile.regList.pool.checkIn(tile.regList.indices[0])


def _mfmaScaleOperands(module):
    """The scale registers of each scaled MFMA in a scheduled region, in order."""
    return [(str(inst.mxsa), str(inst.mxsb)) for inst in module.flatitems()
            if hasattr(inst, "mxsa") and hasattr(inst, "mxsb")]


def _hoistSetupBeforeLastMFMA(loopBody, setupInsts):
    """Move loop-control setup (dec + compare) above the body's last MFMA.

    Place the loop-control branch immediately after the last MFMA to hide
    branching latency behind it. The decrement+compare that feed the branch's
    SCC are normally emitted right after the body (MFMA; s_sub; s_cmp;
    s_cbranch); hoisting them above the final MFMA produces (s_sub; s_cmp;
    MFMA; s_cbranch) so the branch directly follows the MFMA.

    The hoist is dependency-safe: SCC set by s_cmp survives the MFMA (which
    never touches SCC), and the MFMA does not read LoopCounterL.

    Falls back to appending the setup when the body has no MFMA (e.g. a skip
    branch with no preceding compute), leaving behavior unchanged there.
    Returns a rebuilt Module; the input is left untouched.
    """
    from rocisa.instruction import MFMAInstruction, MXMFMAInstruction

    items = loopBody.flatitems()
    lastMfma = -1
    for idx, it in enumerate(items):
        if isinstance(it, (MFMAInstruction, MXMFMAInstruction)):
            lastMfma = idx

    rebuilt = Module(loopBody.name)
    if lastMfma < 0:
        for it in items:
            rebuilt.add(it)
        for s in setupInsts:
            rebuilt.add(s)
        return rebuilt

    for idx, it in enumerate(items):
        if idx == lastMfma:
            for s in setupInsts:
                rebuilt.add(s)
        rebuilt.add(it)
    return rebuilt


def _emitBodySetupBranch(module, loopBody, setupInsts, branch, hoist):
    """Append a loop body, its dec+compare setup, and the trailing control branch.

    When ``hoist`` is set, the setup is moved above the body's last MFMA (via
    _hoistSetupBeforeLastMFMA) so the branch lands right after that MFMA to hide
    branching latency. Otherwise the setup and branch simply follow the body.
    """
    if hoist:
        module.add(_hoistSetupBeforeLastMFMA(loopBody, setupInsts))
    else:
        module.add(loopBody)
        for s in setupInsts:
            module.add(s)
    module.add(branch)


def checkScaleFixOrder(module, selectorVgprs, where):
    """Check the emitted order of one loop section for the group-read scale registers ("perm", "modtile"); raises OddScaleSchemeError.

    The fix-up of a scale register (v_perm_b32 with a selector of
    selectorVgprs) and the MFMAs that take it as a scale operand rely on the
    register's ds_read_b32 having returned.  The schedule places a fix-up at
    the register's first consumer and waits for the reads at the first
    consumer of the read event (LogicalScheduler._attach_scale_fix_ops); what
    is emitted is that plan after the instruction scheduler has interleaved
    reads and MFMAs.  Walking the final order, straight-line (what is known is
    dropped at a label: a scale read still in flight from the body before is
    not seen; the fix-up of a register read in another region, as the entry
    scales of a "perm" dimension are (_entry_scales_qualify), is held to its
    read by checkScalePrefetchPaths, which follows every path):
      - a fix-up or an MFMA must not read a scale register whose read is not
        yet covered by a wait: a full drain, or a wait for N when at least N
        lgkm ops followed the read and no scalar load can be in flight;
      - an MFMA must not use a register whose fix-up follows it without a
        read of the register in between;
      - a fix-up must not take its upper bytes from a register already fixed
        since it was read (the source has to be as read), nor fix a register
        a second time.
    """
    from rocisa.code import Label
    from rocisa.instruction import (DSLoadB32, DSLoadU16, LocalReadInstruction,
                                    LocalWriteInstruction, SWaitCnt)
    from .InstructionPredicates import _issuedCounts, _lgkmInFlightAfter
    from .SubtileScaleEmit import OddScaleSchemeError
    from .WaitAluInsertion import scaleFixRegisters

    def fail(what, inst):
        raise OddScaleSchemeError("%s: %s: %s" % (where, what, str(inst).strip()))

    items = list(module.flatitems())
    scaleRegs = set()        # registers a fix-up or an MFMA's scale operand names
    fixAt = {}               # register -> indices of its fix-ups
    readAt = {}              # register -> indices of its ds_read_b32 (ds_read_u16 for the 2D A scale)
    for i, inst in enumerate(items):
        fix = scaleFixRegisters(inst, selectorVgprs)
        if fix is not None:
            dst, src0, src1 = fix
            if dst != src1:
                fail("a scale fix-up does not keep its own register's lower bytes", inst)
            scaleRegs.update((dst, src0))
            fixAt.setdefault(dst, []).append(i)
        elif isinstance(inst, MXMFMAInstruction) and inst.mxsa is not None and inst.mxsb is not None:
            scaleRegs.update((inst.mxsa.regIdx, inst.mxsb.regIdx))
        elif isinstance(inst, (DSLoadB32, DSLoadU16)):
            readAt.setdefault(inst.dst.regIdx, []).append(i)
    if not fixAt:
        return
    # Which reads a wait covers.  LDS ops return in order, so once at most N lgkm
    # ops can be in flight (InstructionPredicates._lgkmInFlightAfter: the bound
    # every local-read pass decides from) they are the N issued last; the
    # half-disjoint schedule relaxes a cell's leading drain to such a count
    # (InstructionScheduler._relaxCrossedFences).  A scalar load may return out
    # of order: while one can be in flight, only a full drain covers a read.
    # inflight: the lgkm ops that can be in flight, in issue order, as the scale
    # register a ds_read_b32 (ds_read_u16 for the 2D A scale) loads, SCALAR for a scalar load, None otherwise.
    SCALAR = object()
    inflight, bound, fixed = [], None, set()
    pending = set()
    for i, inst in enumerate(items):
        if isinstance(inst, Label):
            inflight, bound, fixed = [], None, set()
        else:
            after = _lgkmInFlightAfter(bound, inst)
            if isinstance(inst, SWaitCnt):
                if after == 0:
                    inflight = []
                elif after is not None and after < len(inflight) and SCALAR not in inflight:
                    inflight = inflight[len(inflight) - after:]
            else:
                issued = _issuedCounts(inst)[0]
                if issued:
                    if isinstance(inst, (DSLoadB32, DSLoadU16)) and inst.dst.regIdx in scaleRegs:
                        entry = inst.dst.regIdx
                        fixed.discard(entry)
                    else:
                        entry = None if isinstance(inst, (LocalReadInstruction, LocalWriteInstruction)) else SCALAR
                    inflight.extend([entry] * issued)
            bound = after
        pending = {reg for reg in inflight if reg is not None and reg is not SCALAR}
        if isinstance(inst, (Label, SWaitCnt, DSLoadB32, DSLoadU16)):
            continue
        if scaleFixRegisters(inst, selectorVgprs) is not None:
            dst, src0, _ = scaleFixRegisters(inst, selectorVgprs)
            if dst in pending or src0 in pending:
                fail("a scale fix-up comes before the read of v%d has been waited for" % (dst if dst in pending else src0), inst)
            if src0 != dst and src0 in fixed:
                fail("a scale fix-up takes its upper bytes from v%d, which is already fixed" % src0, inst)
            if dst in fixed:
                fail("a scale register is fixed twice without a read in between", inst)
            fixed.add(dst)
        elif isinstance(inst, MXMFMAInstruction) and inst.mxsa is not None and inst.mxsb is not None:
            for reg in (inst.mxsa.regIdx, inst.mxsb.regIdx):
                if reg in pending:
                    fail("an MFMA comes before the read of its scale register v%d has been waited for" % reg, inst)
                if reg in fixed or reg not in fixAt:
                    continue
                # the next thing that happens to the register, up to the next label
                end = next((j for j in range(i + 1, len(items)) if isinstance(items[j], Label)), len(items))
                later = sorted([(j, "fix") for j in fixAt[reg] if i < j < end] + [(j, "read") for j in readAt.get(reg, ()) if i < j < end])
                if later and later[0][1] == "fix":
                    fail("an MFMA comes before the fix-up of its scale register v%d" % reg, inst)


# Instructions of a long branch, from its s_getpc to its s_setpc (rocisa SLongBranch*).
_LONG_BRANCH_LENGTH = 5
_INDIRECT_CALL = "indirect call"


def checkScalePrefetchPaths(module, selectorVgprs, where, regions, nextEpochReads=(), failures=None):
    """Follow every scale read of the preloop, the loop and its exits to its first consumer, on every path; raises OddScaleSchemeError.

    checkScaleFixOrder walks one region in a straight line and forgets what it
    knows at a label, so it never sees a scale register that is read in one
    body and used in another: the entry scales the tail of a body prefetches
    for the next C0 (LogicalScheduler._place_scale_LRs_epoch), the seeds the
    preloop reads for the first epoch, and the next epoch an exit body loads
    for its NLL.  This check walks the control-flow graph of ``module`` in its
    final order instead: fall-through, s_branch / s_cbranch targets and the
    long branch (s_getpc, s_add_i32 <label>, s_setpc).  It goes by
    instruction, not by region, so a body is walked whatever its name;
    ``regions`` ({id(region module): label}) only names where things are.

    A scale register is one an MFMA takes as a scale operand or a fix-up
    (v_perm_b32 with a selector of selectorVgprs) names.  From each
    ds_read_b32 of one (ds_read_u16 for the 2D A scale), on every path:

      - completion before use: the first instruction that reads the
        register (an MFMA operand, a fix-up, any other instruction), or
        writes it other than by a newer ds_read, comes after a wait that
        covers the read.  LDS ops return in order, so lgkmcnt(N) covers it
        once N or more LDS ops were issued behind it (the bound of
        InstructionPredicates._issuedCounts / _lgkmCount, as in
        checkScaleFixOrder).  While a scalar load, or anything that is not
        known to be an LDS op, can be in flight only lgkmcnt(0) covers it;
        what is in flight ahead of the read counts as unknown unless a
        full drain precedes it in straight line.
      - no clobber: a read of ``nextEpochReads`` (the reads the schedule
        placed in a body for the epoch after it) has no consumer left in
        its own region, which would want the epoch the read replaces; and
        within one region no scale register is consumed on both sides of
        a read of it.
      - fix-up order: a register that a fix-up names is followed past its
        first consumer, to the next read of it or to where the path leaves
        the module.  checkScaleFixOrder holds this order within one region;
        the entry scales of a "perm" dimension are read in one region and
        fixed in another (_entry_scales_qualify), so here it is held on
        every path.  Between two reads of a register that takes a fix-up
        there is exactly one, ahead of every MFMA that uses the register;
        the register a fix-up takes its upper bytes from is still as read,
        and gives them to one fix-up only.  The two registers of a fix-up
        hold the same epoch: when one is read behind the other, the address
        register of the reads is not written in between, and it is the same
        register.  And no fix-up of a register read in another region is
        reached on a path without a read of its registers (a seed the
        preloop would have to issue).
      - nothing left behind: a path does not leave ``module`` (a branch to
        a label outside it, its end) with the read uncovered.  The code
        behind the exits (the store, the tail loop) is not walked.

    A jump through a register loaded elsewhere (the activation call of a
    fused store) is taken as a call that returns behind the jump, and what
    the callee issues is not known: from there on only lgkmcnt(0) covers a
    read, as with a scalar load in flight.

    Returns counts: the scale reads walked, how many were read in one region
    and first consumed in another, the next-epoch reads found, the paths (to
    the first consumer), per region the first consumers and the covering
    waits found there, the fix-ups, and how many of them fix or take a
    register read in another region.  With
    a list as ``failures`` nothing is raised: the first failure of each read
    is appended to it.
    """
    from rocisa.code import Label
    from rocisa.instruction import DSLoadB32, DSLoadU16, LocalReadInstruction, LocalWriteInstruction, SWaitCnt
    from .InstructionPredicates import (
        _MAX_LGKM_WAIT, _dsReadDstAddr, _instructionRegisterSpans, _isCodeModule, _isComment, _issuedCounts, _lgkmCount,
        _registerIndex, _registerSpan)
    from .SubtileScaleEmit import OddScaleSchemeError
    from .WaitAluInsertion import scaleFixRegisters

    items, region = [], []

    def walk(container, name):
        for item in container.items():
            if _isCodeModule(item):
                # a region of the schedule, else the outermost named module around it (the preloop, an arm's wrapper)
                inner = regions.get(id(item)) or (None if name else getattr(item, "name", None))
                walk(item, inner or name)
            else:
                items.append(item)
                region.append(name or "outside the regions")

    walk(module, "")
    text = [str(inst).strip() for inst in items]
    code = [not isinstance(inst, Label) and not _isComment(inst) for inst in items]
    opcode = [t.split(None, 1)[0] if c and t else "" for t, c in zip(text, code)]
    instruction = lambda i: text[i].split("//")[0].strip()

    class _NextRead(Exception):
        pass

    def fail(what, i, path):
        message = "%s: %s: %s [%s] (path: %s)" % (where, what, instruction(i), region[i], " -> ".join(path))
        if failures is None:
            raise OddScaleSchemeError(message)
        failures.append(message)
        raise _NextRead()

    labelName = re.compile(r"\b(label_\w+)")
    labelAt = {}
    for i, inst in enumerate(items):
        if isinstance(inst, Label):
            labelAt[labelName.search(text[i]).group(1)] = i

    def successors(i):
        """[(index, or None where the path leaves the module; the edge's name, None for fall-through)]."""
        op = opcode[i]
        if op == "s_endpgm":
            return [(None, "s_endpgm")]
        if op == "s_branch" or op.startswith("s_cbranch"):
            target = labelName.search(instruction(i)).group(1)
            taken = [(labelAt.get(target), target)]
            return taken if op == "s_branch" else taken + [(i + 1, None)]
        if op.startswith(("s_setpc", "s_swappc", "s_call")):
            # the long branch: the label is added to the pc a few instructions ahead
            for j in range(i - 1, max(i - _LONG_BRANCH_LENGTH, -1), -1):
                if isinstance(items[j], Label):
                    break
                if opcode[j] == "s_add_i32" and labelName.search(instruction(j)):
                    target = labelName.search(instruction(j)).group(1)
                    return [(labelAt.get(target), target)]
            return [(i + 1, _INDIRECT_CALL)]
        return [(i + 1, None)]

    # fixAt: register -> its fix-ups; fixOf: fix-up -> (register, register its upper bytes come from);
    # partners: register -> the registers it shares a fix-up with, as source or as destination.
    scaleRegs, fixAt, fixOf, partners = set(), {}, {}, {}
    for i, inst in enumerate(items):
        fix = scaleFixRegisters(inst, selectorVgprs)
        if fix is not None:
            scaleRegs.update(fix[:2])
            fixAt.setdefault(fix[0], []).append(i)
            fixOf[i] = fix[:2]
            if fix[0] != fix[1]:
                partners.setdefault(fix[0], set()).add(fix[1])
                partners.setdefault(fix[1], set()).add(fix[0])
        elif isinstance(inst, MXMFMAInstruction) and inst.mxsa is not None and inst.mxsb is not None:
            scaleRegs.update((inst.mxsa.regIdx, inst.mxsb.regIdx))

    def holds(span, reg):
        return span is not None and span[0] == "v" and isinstance(span[1], int) and span[1] <= reg < span[1] + span[2]

    def touches(i, reg):
        """What instruction i does to vgpr reg: "read", "reread" (a newer ds_read of it), "write", or None."""
        inst = items[i]
        if not code[i] or isinstance(inst, SWaitCnt):
            return None
        if isinstance(inst, LocalReadInstruction):
            # dst and address only: _instructionRegisterSpans lists a ds_read's dst among its sources as well
            if holds(_registerSpan(inst.dst), reg):
                return "reread"
            return "read" if holds(_registerSpan(getattr(inst, "src", None)), reg) else None
        if isinstance(inst, MXMFMAInstruction) and inst.mxsa is not None and inst.mxsb is not None \
                and reg in (inst.mxsa.regIdx, inst.mxsb.regIdx):
            return "read"
        written = None
        for role, span in _instructionRegisterSpans(inst):
            if holds(span, reg):
                if role != "dst":
                    return "read"
                written = "write"
        return written

    def writes(i, reg):
        return code[i] and any(role == "dst" and holds(span, reg) for role, span in _instructionRegisterSpans(items[i]))

    def addressOf(i):
        return _registerIndex(_dsReadDstAddr(items[i])[1])

    def onlyLdsOp(inst):
        return isinstance(inst, (LocalReadInstruction, LocalWriteInstruction))

    def unknownInFlight(p):
        """Can anything but LDS ops be in flight when the read at p issues?  Unknown counts as yes."""
        for j in range(p - 1, -1, -1):
            inst = items[j]
            if not code[j]:
                if isinstance(inst, Label):
                    return True
                continue
            if isinstance(inst, SWaitCnt):
                if _lgkmCount(inst) == 0:
                    return False
                continue
            if opcode[j].startswith(("s_branch", "s_cbranch", "s_setpc", "s_swappc", "s_call")):
                return True
            issued = _issuedCounts(inst)[0]
            if issued is None or (issued and not onlyLdsOp(inst)):
                return True
        return True

    def straightLine(p):
        """(first, last) index of the label-free run of p's region around p."""
        first = last = p
        while first > 0 and region[first - 1] == region[p] and not isinstance(items[first - 1], Label):
            first -= 1
        while last + 1 < len(items) and region[last + 1] == region[p] and not isinstance(items[last + 1], Label):
            last += 1
        return first, last

    counts = {"reads": 0, "crossRegionReads": 0, "nextEpochReads": 0, "paths": 0, "consumerRegions": {}, "coverRegions": {},
              "fixUps": len(fixOf), "crossRegionFixUps": 0}
    crossRegionFixes = set()

    def tally(key, name):
        counts[key][name] = counts[key].get(name, 0) + 1

    def followRead(p, reg):
        read = "%s in %s" % (instruction(p), region[p])
        nextEpoch = id(items[p]) in nextEpochReads
        counts["reads"] += 1
        counts["nextEpochReads"] += nextEpoch
        first, last = straightLine(p)
        later = next((j for j in range(p + 1, last + 1) if touches(j, reg) in ("read", "reread")), None)
        if later is not None and touches(later, reg) == "read":
            if nextEpoch:
                fail("the next epoch's read of v%d (%s) is followed in its own region by a consumer of the epoch it replaces"
                     % (reg, read), later, [region[p]])
            earlier = next((j for j in range(p - 1, first - 1, -1) if touches(j, reg) in ("read", "reread")), None)
            if earlier is not None and touches(earlier, reg) == "read":
                fail("v%d is consumed on both sides of its read (%s) within one region" % (reg, read), later, [region[p]])
        crossRegion = False
        seen = set()
        # A register a fix-up names is followed past its first consumer, to the next read of it:
        # fixed is whether its own fix-up has run since the read, served whether it has given its
        # upper bytes to another register's fix-up, moved whether its address register was written
        # since the read, and partnerReads the reads of the registers it shares a fix-up with that
        # were issued behind it: (register, read from another buffer state than this one).
        follows = reg in fixAt or reg in partners
        address = addressOf(p)
        # (index, LDS ops issued behind the read, only a full drain counts, covered, region the path is in,
        #  path so far, index the path came from, first consumer passed, fixed, served, moved, partnerReads)
        stack = [(p + 1, 0, unknownInFlight(p), False, region[p], (region[p],), p, False, False, False, False, ())]
        while stack:
            i, behind, fullDrainOnly, covered, at, path, cameFrom, consumed, fixed, served, moved, partnerReads = stack.pop()
            while True:
                if i is None or i >= len(items):
                    counts["paths"] += not consumed
                    if not covered:
                        fail("v%d (%s) is still in flight where the path leaves the loop and its exits" % (reg, read), cameFrom, path)
                    break
                state = (i, 0 if covered else min(behind, _MAX_LGKM_WAIT + 1), fullDrainOnly and not covered, covered,
                         consumed, fixed, served, moved, partnerReads)
                if state in seen:
                    break
                seen.add(state)
                if region[i] != at:
                    at = region[i]
                    path = path + (at,)
                if follows and code[i]:
                    if address is not None and writes(i, address):
                        moved = True
                    if isinstance(items[i], (DSLoadB32, DSLoadU16)) and items[i].dst.regIdx in partners.get(reg, ()):
                        other = items[i].dst.regIdx
                        partnerReads = tuple(sorted(
                            [entry for entry in partnerReads if entry[0] != other]
                            + [(other, moved or address is None or addressOf(i) != address)]))
                what = touches(i, reg)
                if what is not None:
                    if not covered and what != "reread":
                        fail("v%d is %s before its read (%s) has been waited for"
                             % (reg, "read" if what == "read" else "written", read), i, path)
                    counts["paths"] += not consumed
                    if what == "read" and not consumed:
                        tally("consumerRegions", at)
                        if at != region[p]:
                            crossRegion = True
                    if what != "read" or not follows:
                        break
                    consumed = True
                    if i in fixOf and reg in fixOf[i]:
                        dst, src0 = fixOf[i]
                        if at != region[p]:
                            crossRegionFixes.add(i)
                        if fixed:
                            fail("v%d is fixed twice without a read in between (%s)" % (reg, read) if dst == reg else
                                 "a scale fix-up takes its upper bytes from v%d, which is already fixed since its read (%s)"
                                 % (reg, read), i, path)
                        other = src0 if dst == reg else dst
                        if other != reg:
                            if dict(partnerReads).get(other):
                                fail("a scale fix-up joins v%d (%s) and v%d, read behind it from another state of the scale buffer "
                                     "(the address register was written in between, or is another one)" % (reg, read, other), i, path)
                            if dst != reg:
                                if served:
                                    fail("v%d (%s) gives its upper bytes to a second scale fix-up without a newer read"
                                         % (reg, read), i, path)
                                served = True
                        if dst == reg:
                            fixed = True
                    elif reg in fixAt and not fixed:
                        fail("v%d (%s) is used ahead of its fix-up" % (reg, read), i, path)
                if isinstance(items[i], SWaitCnt):
                    count = _lgkmCount(items[i])
                    if not covered and (count == 0 or (
                            count is not None and count <= _MAX_LGKM_WAIT and not fullDrainOnly and behind >= count)):
                        covered = True
                        tally("coverRegions", at)
                elif code[i] and not covered:
                    issued = _issuedCounts(items[i])[0]
                    if issued is None:
                        fullDrainOnly = True
                    elif issued:
                        behind += issued
                        fullDrainOnly = fullDrainOnly or not onlyLdsOp(items[i])
                following = successors(i)
                for target, edge in following[1:]:
                    stack.append((target, behind, fullDrainOnly, covered, at, path, i, consumed, fixed, served, moved, partnerReads))
                target, edge = following[0]
                if edge is _INDIRECT_CALL:
                    fullDrainOnly = True
                elif edge is not None:
                    path = path + ("branch to " + edge,)
                i, cameFrom = target, i
        counts["crossRegionReads"] += crossRegion
        if nextEpoch and not crossRegion:
            fail("the next epoch's read of v%d has no consumer in another region" % reg, p, [region[p]])

    def reachedUnread(f, reg):
        """Is the fix-up at f reached from where the module is entered without a read of reg?"""
        seen, stack = {f}, [f]
        while stack:
            i = stack.pop()
            if i == 0 or (not predecessors[i] and isinstance(items[i], Label)):
                return True
            for j in predecessors[i]:
                if j not in seen and not (isinstance(items[j], (DSLoadB32, DSLoadU16)) and items[j].dst.regIdx == reg):
                    seen.add(j)
                    stack.append(j)
        return False

    for p, inst in enumerate(items):
        if isinstance(inst, (DSLoadB32, DSLoadU16)) and inst.dst.regIdx in scaleRegs:
            try:
                followRead(p, inst.dst.regIdx)
            except _NextRead:
                pass
    counts["crossRegionFixUps"] = len(crossRegionFixes)
    if crossRegionFixes:
        # followRead starts at a read; a fix-up of a register read in another region must also
        # not be reached on a path that has no read of its registers at all.
        predecessors = [[] for _ in items]
        for i in range(len(items)):
            for target, _ in successors(i):
                if target is not None and target < len(items):
                    predecessors[target].append(i)
        for f in sorted(fixOf):
            for reg in sorted(set(fixOf[f])):
                if reachedUnread(f, reg):
                    try:
                        fail("a scale fix-up is reached on a path with no read of v%d" % reg, f, [region[f]])
                    except _NextRead:
                        pass
    return counts


class ScheduleNotConverged(Exception):
    """The register assignment of a schedule does not repeat within the unroll limit.

    Raised for exactly that, so it can be told from a failed assertion.  It is
    an error of the kernel: the partition search does not skip such a
    candidate.
    """


class Pass(IntEnum):
    """Scheduler passes in dependency order.

    The numeric value defines topological order. The main pipeline is linear
    (each pass depends on the previous), except VGPR_TILES which forks off
    LR independently of GR.
    """
    LR                  = 0
    VGPR_TILES          = 1
    GR                  = 2
    DEPS                = 3
    REMOVE_GR_DEPS      = 4
    REMOVE_LR_DEPS      = 5
    REMOVE_DEPS         = 6
    GR_INC              = 7
    GROUP_LR_GR         = 8
    REMOVE_WAIT_LR_SYNC = 9
    REMOVE_WAIT_GR_SYNC = 10
    EMIT                = 11
    BUILD               = 12
    POPULATE            = 13

    @classmethod
    def pipeline(cls) -> Tuple[Pass, ...]:
        """Ordered pipeline passes (LR through EMIT)."""
        return tuple(cls(i) for i in range(cls.EMIT + 1))


TENSOR_SIDE = {'A': 'A', 'B': 'B', 'SA': 'A', 'SB': 'B'}

def fmt_mt(mt: int) -> str:
    """Format MT iteration integer as display string: 0 → 'n', 1 → 'n+1', 2 → 'n+2'."""
    return "n" if mt == 0 else f"n+{mt}"

# ── Core primitives ─────────────────────────────────────────

@dataclass
class MFMATileRange:
    """A rectangular range of MFMA tile coordinates for one read."""
    subIterK_start: int
    subIterK_end: int          # exclusive
    tileId_start: int
    tileId_end: int            # exclusive

    @property
    def subIterK_list(self) -> List[int]:
        return list(range(self.subIterK_start, self.subIterK_end))

    @property
    def tileId_list(self) -> List[int]:
        return list(range(self.tileId_start, self.tileId_end))

    def fmt_k(self) -> str:
        ids = self.subIterK_list
        if len(ids) == 1:
            return f"[{ids[0]}]"
        return f"[{ids[0]},{ids[-1]}]"

    def fmt_tiles(self) -> str:
        return f"[{self.tileId_start}-{self.tileId_end - 1}]"


@contextmanager
def _oddScaleErrorIn(writer, label):
    """Name the kernel and the loop region in an OddScaleSchemeError of the instruction scheduler, which knows neither."""
    from .SubtileScaleEmit import OddScaleSchemeError
    try:
        yield
    except OddScaleSchemeError as ex:
        raise OddScaleSchemeError("%s: %s: %s" % (writer.states.kernelName, label, ex)) from ex


def _padScaleFixesInPlace(module, selectorVgprs):
    """insertScaleFixMfmaWait on module itself: holders of the module see the padded order."""
    from .WaitAluInsertion import insertScaleFixMfmaWait
    padded = insertScaleFixMfmaWait(module, selectorVgprs)
    if padded is not module:
        module.setItems(list(padded.items()))


class HalfDisjointPlanRefused(RuntimeError):
    """A uniformPgrEpoch schedule has no half-disjoint load plan.

    Kernel.mainLoop skips the partition candidate, and fails the kernel's
    codegen when no candidate is left.
    """


BALANCE_MIN_LEAD_MFMAS = 6
BALANCE_MIN_HALF_MFMAS = 28


def planHalfDisjointBalance(firstHalfMfmas, secondHalfMfmas, wrapTiles, ownTiles,
                            wrapA, partitionZeroB, grAmn, lrAmn,
                            wrapLoads, ownLoads, loadsPerATile):
    """A tiles [ts, te) to move from the wrap prefetch to partition 0, or None.

    Each moved tile shifts its loads from the first half to the second and its reads the other
    way, so only an even MFMA split can balance both; k = (wrapTiles - ownTiles) // 2 tiles
    then even the reads (to within one tile).  The move must also leave the first-half and
    second-half load counts (wrapLoads, ownLoads; loadsPerATile per moved tile) strictly
    closer, since A and B tiles need not cost the same number of buffer loads.  The last k
    wrap A tiles move, and the range must keep the A load and read atoms whole and leave
    every moved tile at least BALANCE_MIN_LEAD_MFMAS partition-0 MFMAs before its first use
    (tile j feeds MFMA j * partitionZeroB).  Halves shorter than BALANCE_MIN_HALF_MFMAS are
    left alone: the move adds issue work to the barrier gap, which only pays off when the
    long load stream of a long half is what stalls.
    """
    if firstHalfMfmas != secondHalfMfmas or firstHalfMfmas < BALANCE_MIN_HALF_MFMAS:
        return None
    k = (wrapTiles - ownTiles) // 2
    if k <= 0:
        return None
    shifted = k * loadsPerATile
    if abs(wrapLoads - ownLoads - 2 * shifted) >= abs(wrapLoads - ownLoads):
        return None
    start, end = wrapA
    ts = end - k
    if ts <= start or (ts - start) * partitionZeroB < BALANCE_MIN_LEAD_MFMAS:
        return None
    if (ts - start) % grAmn or (ts - start) % lrAmn or k % grAmn or k % lrAmn:
        return None
    return ts, end


# ── Config ──────────────────────────────────────────────────

@dataclass
class ReadGranularity:
    """Load granularity for one operation on one tensor, measured in MFMA tiles.

    mn: how many MFMA tiles in the M (for A/SA) or N (for B/SB) dimension
    k:  how many subIterK steps one read covers
    """
    mn: int
    k: int

    def tile_range(self, k: int, t_start: int, t_end: int) -> 'MFMATileRange':
        """Snap subIterK and tile indices to this granularity, return MFMATileRange."""
        ks = (k // self.k) * self.k
        ts = (t_start // self.mn) * self.mn
        te = ((t_end + self.mn - 1) // self.mn) * self.mn
        return MFMATileRange(ks, ks + self.k, ts, te)


class GRPlacementStrategy(IntEnum):
    """How Global Reads are spread across (partition, subIterK) slots.

    SPREAD   — distribute GR atoms across all slots weighted by partition
               MFMA count. Default for buffer-load GR (gfx9xx): spreading
               avoids issue-slot pressure on the SIMD.
    BUNCHED  — pin every GR atom to partition 0, subIterK 0. Suitable when
               the GR instruction does not contend for SIMD issue slots
               (e.g. TDM tensor_load_to_lds on gfx1250).
    """
    SPREAD  = 0
    BUNCHED = 1


@dataclass
class SchedulerConfig:
    """Configuration for the MFMATile-based scheduler."""
    numMFMATilesM: int    # MFMA tiles in M dimension (for A)
    numMFMATilesN: int    # MFMA tiles in N dimension (for B)
    numSubIterK: int      # subIterK steps within the macrotile (may be expanded in __post_init__)
    lrA: ReadGranularity
    lrB: ReadGranularity
    grA: ReadGranularity
    grB: ReadGranularity
    lrSA: Optional[ReadGranularity] = None
    lrSB: Optional[ReadGranularity] = None
    grSA: Optional[ReadGranularity] = None
    grSB: Optional[ReadGranularity] = None
    partitionSizeM: Union[int, List[int]] = 0  # partition size(s) in M dimension (0 = full dim)
    partitionSizeN: Union[int, List[int]] = 0  # partition size(s) in N dimension (0 = full dim)
    pgr: int = 2              # Prefetch Global Read
    # Prefetch Local Read: local-read lookahead distance, in chunk slots between
    # issuing a read and its consumer; it sets the operand (A/B/scale) VGPR set count.
    #   plr=1 -> double-buffered local reads (two operand sets).
    #   plr=0 -> single operand set (no local-read prefetch).
    #   plr=2, 3 -> a read is issued two or three chunks ahead of its consumer,
    #   with plr + 1 operand sets (see lrLookaheadFor for the per-tensor cap).
    # -1 (default) auto-derives from pgr (0 when pgr==0, else 1) to preserve
    # legacy behavior.  plr is independent of pgr: a PGR2+PLR0 pipeline
    # prefetches global reads two DUs deep into LDS while keeping one operand
    # set, matching the non-subtile F8 MT256x256 kernel's register profile.
    plr: int = -1
    # Per-tensor operand double-buffering overlay on top of a plr=0 base.
    #   Tensors listed here get TWO operand VGPR sets (num_sets=2) with an
    #   mtIteration=1 prefetch local read, while all other tensors keep the
    #   single-set, blocking PLR0 behavior.  This realizes the asymmetric
    #   "double-buffer B, single-buffer A" hybrid: B's ds_read latency is
    #   hidden by prefetch (B tiles stay live across the whole MFMA sweep and
    #   cannot be prefetched in-place), while A stays single-set (A tiles free
    #   early and are handled by in-place prefetch).  Requires plr==0 base and
    #   numPartitions==1.  Empty tuple = legacy behavior.
    doubleBufferTensors: tuple = ()
    # Tensors loaded global->VGPR with no LDS stage.  Empty tuple = legacy behavior.
    dtvTensors: tuple = ()
    # One more A register group for the rotation, so a load lands a whole DepthU further from the last read of
    # its registers.  For tiles whose DepthU holds too few MFMAs to cover DTV_MIN_MFMA_GAP.
    dtvSpareSet: bool = False
    # Register sets of the late A ring, 0 for the (pgr + 1) * nkg sets of the plain rotation.  The window W of the
    # K stream reads set W % ring and its load is issued 1 to ring - 1 windows before it, at most one DepthU ahead,
    # so the registers cover few windows where a whole prefetched DepthU would not fit.
    dtvRing: int = 0
    # Whether the kernel emits a tail loop.  Only a direct-to-VGPR tensor's register count depends on it.
    hasTailLoop: bool = True
    # Partition-directed local-read prefetch.  Unlike conventional PLR, the
    # lookahead axis is the compute partition: partition pi loads operands for
    # pi+1 in the same MT; the final partition wraps to partition 0 of MT n+1.
    # This is intentionally independent of PGR's global-read lookahead.
    prefetchNextPartition: bool = False
    # Emit one complete A/B epoch at the configured PGR distance instead of
    # deriving the epoch from partition-ring wrap.  For PGR2 partition
    # prefetch, the legacy ring produces a diagonal stream (non-wrapping
    # partitions load n+1, wrapping partitions load n+2).  Uniform epoch mode
    # makes every A/B GR in a body target n+2, while preserving the independent
    # scale cadence.  The preloop correspondingly seeds a complete n+1 A/B
    # epoch so the first steady-state wrap has a producer.  Each K iteration
    # splits into two halves of the partition sequence.  A tile's
    # direct-to-LDS load goes in the half that does not read it, and one VMEM
    # wait and barrier open each half.  Every A/B tile must be read in a
    # single half: place_LRs raises HalfDisjointPlanRefused for any other
    # schedule, so a built schedule has halfDisjoint set exactly when this
    # is.  The plan also needs a dual scale period.
    uniformPgrEpoch: bool = False
    # Buffer loads one GR atom issues, per tensor.  A tensor missing here
    # issues one load per atom.
    grLoadsPerAtom: Dict[str, int] = field(default_factory=dict)
    # Physical traversal of the 2-D partition grid.  "m-major" preserves the
    # legacy order (M varies fastest).  "n-major" visits the 2x2 grid as
    # c00,c01,c10,c11 (N varies fastest).
    partitionOrder: str = "m-major"
    grPlacement: GRPlacementStrategy = GRPlacementStrategy.SPREAD
    pgl: int = 0              # Prefetch GL2 (0=off, 1 or 2 tiles ahead)
    # Dual-period MXFP8: how many data (DepthU) iterations share one 256-K scale
    # epoch.  >1 decouples the data K cadence from the scale cadence: numSubIterK
    # / numUnroll are then derived from the DATA tensors only, and the scale
    # tensors advance / reload once per epoch (every scaleReuse data iterations)
    # rather than every data iteration.  1 = legacy single-period behavior.
    scaleReuse: int = 1
    blockSched: bool = False  # Tile is scoped for block scheduling (see plsinBlockSchedTile)
    # Kernel is on the MXF4 subtile path (see isMxf4SubtilePath). Optimizations
    # that change the schedule for every subtile kernel, not just this PR's
    # target, are bounded by this; it defaults False so a config built without
    # it keeps the pre-existing behavior.
    isMxf4Subtile: bool = False
    # The PGR1 pre-loop issues its loads in the main loop's order and waits only
    # for the prefix the first sub-iteration reads (see build_preloop). PGR>=2 is
    # left out: its loop order is a ring over several macro tiles that one slot
    # walk does not give.
    progressiveFirstWait: bool = False
    # Forces spanNgllMerge instead of reading the environment. The four-deep
    # tail is scheduled by its own LogicalScheduler, and under
    # under tail-own-tiles that sub-scheduler is the only one that spans
    # -- the parent stays on the baseline schedule and allocation.
    spanTailOverride: Optional[bool] = None
    # Set by the kernel-level partition choice, not read from the environment
    # here: only kernels whose store the tail can actually stage qualify, and
    # that test needs the tile geometry.
    tailOwnTiles: bool = False
    tailPartitionSizeN: int = 0
    # M-side tail split (0 = keep the full M dimension in one partition). An M
    # split is what takes the tail grid past the N axis alone: 8 N tiles floor at
    # 4 partitions once the MX scale granularity forbids a partition narrower
    # than 2 tiles, so further staging has to come from M.
    tailPartitionSizeM: int = 0
    # Scale tensors ('SA', 'SB') of an odd per-wave tile count that use the
    # "perm" scheme (SubtileScaleEmit.oddScaleScheme): the local reads
    # are one aligned dword per tile pair, into the even tile's register, and a
    # ScaleFixOp rotates the bytes of a wave that starts mid-group before the
    # first MFMA that consumes them.  The granularity of the read placement
    # stays one tile (lrS*.mn == 1); registers are assigned per pair
    # (LogicalScheduler._reg_tile).
    scalePermTensors: tuple = ()
    # Scale tensors on the "modtile" scheme: the waves' pair parts start on a
    # group boundary (plain even reads and operands); only the last tile, the
    # wave's mod tile, has a start parity.  Its group dword is read through
    # the second address register and gets a one-register ScaleFixOp.
    scaleModTensors: tuple = ()

    # Resolve a partition spec into per-partition sizes along one dimension.
    # spec is either:
    #  - an explicit list (must sum to total)
    #  - a single tile size (0 means full dim).
    # Uneven splits place the remainder in the middle so the smaller partition is bracketed by full ones.
    #
    # Every partition size must be a multiple of `mn` (LR read granularity) to avoid emitting under-sized LRs.
    # Single-int specs are rounded DOWN to an mn-multiple (smaller partition, less VGPR usage).
    # If no solution exists, we return [total] (single partition).
    @staticmethod
    def _data_tensors_multi_du(numUnroll: dict) -> bool:
        """True when A/B use numUnroll > 1 (MX multi-DU data path)."""
        return numUnroll.get('A', 1) > 1 or numUnroll.get('B', 1) > 1

    @staticmethod
    def _even_split_size(total: int, mn: int = 1) -> int:
        """Half of `total`, rounded UP to the local-read granularity `mn`.

        Feeding this to _normalize_partition_sizes splits `total` into an even
        number of partitions (or a single one, when `total` is not a multiple of
        `mn` and no split happens at all).

        Partition-directed prefetch forms a cycle: partition pi local-reads the
        operands for pi+1, and the last partition wraps to partition 0 of the
        next DepthU.  The operand VGPR set is picked by partition-index parity,
        so the cycle is 2-colourable only when its length is even.  Rounding the
        half DOWN instead yields an odd three-way split whenever total/mn is odd
        (6, 10, 14, 18 -> [2,2,2], [4,2,4], [6,2,6], [8,2,8]), and the last
        partition would then prefetch into the set it is still reading.
        """
        mn = max(1, mn)
        half = -(-total // 2)  # ceil(total / 2)
        return max(1, min(total, ((half + mn - 1) // mn) * mn))

    @staticmethod
    def _normalize_partition_sizes(spec: Union[int, List[int]], total: int, dim: str,
                                   mn: int = 1, remainder_last: bool = False,
                                   align: int = 1) -> List[int]:
        if isinstance(spec, (list, tuple)):
            assert sum(spec) == total, \
                f"partition sizes for {dim} must sum to {total}, got {sum(spec)}"
            assert all(s >= 1 for s in spec), \
                f"all partition sizes for {dim} must be >= 1"
            assert all(s % mn == 0 for s in spec), \
                f"partition sizes for {dim} must be multiples of mn={mn}, got {list(spec)}"
            return list(spec)
        s = spec if spec != 0 else total
        assert 1 <= s <= total, \
            f"partition size for {dim} must be in [1, {total}], got {s}"
        if total % mn != 0:
            return [total]
        s = max(mn, (s // mn) * mn)
        if s > total:
            return [total]
        if align > 1 and s % align != 0:
            # One global read covers `align` tile strips.  A boundary that is not a multiple of
            # it lets a partition's last load overwrite the first strips of the next partition
            # before they are read.  Keep the partition count, shrink the leading partitions to
            # the aligned size and give the rest to the last one (13 by 7 -> [6, 7]).
            count = -(-total // s)
            aligned = (s // align) * align
            if aligned == 0:
                return [total]
            return [aligned] * (count - 1) + [total - aligned * (count - 1)]
        num_full = total // s
        remainder = total - num_full * s
        if remainder == 0:
            return [s] * num_full
        if align > 1 and remainder % align != 0:
            return [s] * num_full + [remainder]
        if not remainder_last:
            if num_full == 1:
                return [s, remainder]
            mid = num_full // 2
            return [s] * mid + [remainder] + [s] * (num_full - mid)
        # Multi-DU: remainder (short) partition must come LAST.  PGR=1 multi-DU
        # codegen assumes every partition before the last is the full size `s`.
        return [s] * num_full + [remainder]

    @staticmethod
    def _build_prefix(sizes: List[int]) -> List[int]:
        prefix = [0]
        for s in sizes:
            prefix.append(prefix[-1] + s)
        return prefix

    def __post_init__(self):
        assert self.pgr in (0, 1, 2, 3), f"pgr must be 0, 1, 2 or 3, got {self.pgr}"
        if self.uniformPgrEpoch:
            assert self.pgr == 2, \
                "uniformPgrEpoch currently requires PrefetchGlobalRead=2"
            assert self.prefetchNextPartition, \
                "uniformPgrEpoch requires partition-directed prefetch"

        assert self.scaleReuse >= 1, f"scaleReuse must be >= 1, got {self.scaleReuse}"
        # Dual-period MXFP8: the scale epoch (256 K) spans scaleReuse data
        # iterations.  The data K unroll (numSubIterK / numUnroll) must then be
        # derived from the DATA tensors only; a scale gr.k > 1 must NOT expand
        # the data K axis.  Scales carry their own epoch cadence (scaleReuse).
        self.dualPeriodScale = self.hasScale and self.scaleReuse > 1

        grans = {'A': self.grA, 'B': self.grB}
        if self.hasScale:
            grans['SA'] = self.grSA
            grans['SB'] = self.grSB

        # Grans that drive the data K-unroll derivation (data-only in the
        # dual-period path, all tensors in the legacy single-period path).
        derivGrans = {'A': self.grA, 'B': self.grB} if self.dualPeriodScale else grans

        maxGrK = max(g.k for g in derivGrans.values())
        for t, g in derivGrans.items():
            assert maxGrK % g.k == 0, \
                f"grGran[{t}].k={g.k} must divide max(grGran.k)={maxGrK}"
        assert self.numSubIterK % maxGrK == 0 or maxGrK % self.numSubIterK == 0, \
            f"numSubIterK={self.numSubIterK} and max(grGran.k)={maxGrK} must be multiples of each other"

        original_numSubIterK = self.numSubIterK
        defaultReads = {t: original_numSubIterK // g.k for t, g in derivGrans.items()}
        expanded_k = max(original_numSubIterK, maxGrK)
        numUnroll = {}
        for t, g in derivGrans.items():
            reads = expanded_k // g.k
            numUnroll[t] = reads // (defaultReads[t] if defaultReads[t] != 0 else 1)
        # Scales never expand the data K unroll in the dual-period path; they are
        # scheduled at the epoch cadence (scaleReuse) instead.
        if self.dualPeriodScale:
            numUnroll['SA'] = 1
            numUnroll['SB'] = 1

        data_multi_du = self._data_tensors_multi_du(numUnroll)
        if data_multi_du:
            self.numSubIterK = expanded_k
            self.numUnroll = numUnroll
        else:
            self.numSubIterK = original_numSubIterK
            self.numUnroll = {t: 1 for t in grans}

        mn_M = max((g.mn for g in (self.lrA, self.lrSA) if g is not None), default=1)
        mn_N = max((g.mn for g in (self.lrB, self.lrSB) if g is not None), default=1)
        # The scale reads of an odd MIWaveTile dimension are placed per tile (lrS*.mn == 1), which drops
        # the pair alignment the scale local read gives even MX tiles, so align those boundaries to the load width.
        align_M = int(self.grA.mn) if self.lrSA is not None and self.lrSA.mn == 1 else 1
        align_N = int(self.grB.mn) if self.lrSB is not None and self.lrSB.mn == 1 else 1
        self._partitionSizesM = self._normalize_partition_sizes(
            self.partitionSizeM, self.numMFMATilesM, 'M', mn_M,
            remainder_last=data_multi_du, align=align_M)
        self._partitionSizesN = self._normalize_partition_sizes(
            self.partitionSizeN, self.numMFMATilesN, 'N', mn_N,
            remainder_last=data_multi_du, align=align_N)
        self._prefixM = self._build_prefix(self._partitionSizesM)
        self._prefixN = self._build_prefix(self._partitionSizesN)
        assert self.partitionOrder in ("m-major", "n-major"), \
            f"partitionOrder must be m-major or n-major, got {self.partitionOrder}"

        # plr=-1 auto-derives from pgr (legacy: 0 when pgr==0, else 1).
        if self.plr == -1:
            self.plr = 0 if self.pgr == 0 else 1
        assert self.plr in (0, 1, 2, 3), f"plr must be 0, 1, 2 or 3, got {self.plr}"
        # Each partition-ring wrap is one more macro tile of prefetch, so the offset is the lead in macro tiles.
        self.offsetPartition = max(self.pgr - 1, 0)
        if self.spanNgllMerge:
            # Block scheduling merges NGLL into NLL, so the tail is four
            # k-iterations deep instead of one. It reaches its second DepthU
            # back in partition 0 -- far too early to issue the loads that fill
            # it. Offsetting by the whole partition count makes every partition
            # wrap, so every load is issued a full macro tile earlier and is
            # resident by the time the tail starts.
            self.offsetPartition = self.numPartitions
        if self.pgr == 0:
            assert self.numPartitions == 1, "pgr=0 requires numPartitions=1"
        # A single operand set (plr=0) uses the single-partition LR placement
        # (_place_LRs_PLR0), so it requires one partition regardless of pgr.
        if self.lrLookahead == 0:
            assert self.numPartitions == 1, "plr=0 requires numPartitions=1"
        if self.prefetchNextPartition:
            assert self.numPartitions > 1, \
                "prefetchNextPartition requires more than one partition"
            assert self.numSubIterK == 1, \
                "initial prefetchNextPartition implementation requires numSubIterK=1"

        # Per-tensor double-buffer overlay (hybrid PLR): validate.
        self.doubleBufferTensors = tuple(self.doubleBufferTensors)
        if self.doubleBufferTensors:
            assert self.plr == 0, \
                "doubleBufferTensors requires a plr=0 base (hybrid overlay)"
            assert self.numPartitions == 1 or self.prefetchNextPartition, \
                "multi-partition doubleBufferTensors requires prefetchNextPartition"
            valid = set(['A', 'B'] + (['SA', 'SB'] if self.hasScale else []))
            assert set(self.doubleBufferTensors) <= valid, \
                f"doubleBufferTensors {self.doubleBufferTensors} not in {valid}"
        if self.prefetchNextPartition:
            assert {'A', 'B'} <= set(self.doubleBufferTensors), \
                "prefetchNextPartition requires double-buffered A and B"
        if self.plr >= 2:
            self._assertDeepLookaheadSupported()
        if self.pgr == 3:
            self._assertPgr3Supported()
        self.dtvTensors = tuple(self.dtvTensors)
        if self.dtvTensors:
            self._assertDirectToVgprSupported(data_multi_du)
        assert not self.dtvSpareSet or self.dtvTensors, "dtvSpareSet requires a direct-to-vgpr tensor"
        assert not self.dtvRing or self.dtvTensors, "dtvRing requires a direct-to-vgpr tensor"
        assert not (self.dtvRing and self.dtvSpareSet), "dtvRing excludes dtvSpareSet"
        assert not self.dtvRing or 2 <= self.dtvRing <= self.numSubIterK // self.lrA.k + 1, \
            f"dtvRing {self.dtvRing} is outside 2..{self.numSubIterK // self.lrA.k + 1}"

    def _assertDirectToVgprSupported(self, data_multi_du: bool):
        """Reject the schedule shapes direct-to-VGPR A has not been built for."""
        assert self.dtvTensors == ('A',), f"dtvTensors only supports A, got {self.dtvTensors}"
        assert self.pgr in (1, 2, 3) and self.plr in (1, 2, 3), \
            "direct-to-vgpr A requires pgr=1, 2 or 3 and plr=1, 2 or 3"
        assert self.numPartitions == 1, "direct-to-vgpr A requires a single compute partition"
        assert not data_multi_du and not self.dualPeriodScale, \
            "direct-to-vgpr A requires a single DepthU and single-period scales"
        assert self.lrA == ReadGranularity(1, 1) and self.grA == ReadGranularity(1, 1), \
            "direct-to-vgpr A loads one MFMA tile and one K window per read"
        assert not self.spanNgllMerge and not self.tailOwnTiles, \
            "direct-to-vgpr A does not support the four-deep tail"
        assert self.pgl == 0 and not self.prefetchNextPartition and not self.doubleBufferTensors, \
            "direct-to-vgpr A does not support PrefetchGL2 or partition-directed prefetch"

    def _assertDeepLookaheadSupported(self):
        """Reject the schedule shapes a lookahead of two or more chunks has not been built for."""
        assert self.pgr >= 1, "plr >= 2 requires pgr >= 1"
        assert self.numPartitions == 1, "plr >= 2 requires numPartitions=1"
        assert not self.prefetchNextPartition, "plr >= 2 is not supported with prefetchNextPartition"
        assert not self.doubleBufferTensors, "plr >= 2 is not supported with doubleBufferTensors"
        assert not self.spanNgllMerge, "plr >= 2 is not supported with the NGLL/NLL merge"
        assert not self.tailOwnTiles, "plr >= 2 is not supported with tailOwnTiles"
        assert not self.dualPeriodScale, "plr >= 2 is not supported with a dual-period scale"
        assert not self._data_tensors_multi_du(self.numUnroll), "plr >= 2 requires a single DepthU"

    def _assertPgr3Supported(self):
        """Reject the schedule shapes the three-buffer prefetch has not been built for."""
        assert self.plr >= 1, "pgr 3 requires plr >= 1"
        assert self.numPartitions == 1, "pgr 3 requires numPartitions=1"
        assert not self.prefetchNextPartition, "pgr 3 is not supported with prefetchNextPartition"
        assert not self.doubleBufferTensors, "pgr 3 is not supported with doubleBufferTensors"
        assert not self.blockSched, "pgr 3 is not supported with block scheduling"
        assert not self.tailOwnTiles, "pgr 3 is not supported with tailOwnTiles"
        assert not self.dualPeriodScale, "pgr 3 is not supported with a dual-period scale"
        assert not self._data_tensors_multi_du(self.numUnroll), "pgr 3 requires a single DepthU"
        assert self.pgl == 0, "pgr 3 is not supported with PrefetchGL2"

    @property
    def ldsBuffers(self) -> int:
        """LDS buffers the loads rotate through: a load issued pgr tiles ahead must not reach the tile being read."""
        return max(self.pgr, 2)

    @property
    def lrLookahead(self) -> int:
        """Slots ahead of its consumer that a local read is issued; 0 reads in the consumer's own slot."""
        # Partition-directed prefetch with plr==0 still reads one chunk ahead.
        return 0 if self.plr == 0 and not self.prefetchNextPartition else max(self.plr, 1)

    def lrLookaheadFor(self, tensor: str) -> int:
        """Lookahead d_t of one tensor: a tensor with fewer k chunks than d cannot read past the next DepthU."""
        gran = {'A': self.lrA, 'B': self.lrB, 'SA': self.lrSA, 'SB': self.lrSB}[tensor]
        return min(self.lrLookahead, self.numSubIterK // gran.k)

    def _num_operand_sets(self, tensor: str) -> int:
        """Operand VGPR sets for a tensor: 2 when double-buffered, else d_t + 1.

        A direct-to-VGPR tensor holds one set per K chunk for each of the pgr + 1
        iterations in flight: the load for iteration i + pgr lands while iteration
        i still reads its own registers.  The spare set adds one more iteration.  The late ring
        holds dtvRing sets, one per window in flight.
        """
        if tensor in self.dtvTensors and self.dtvRing:
            return self.dtvRing
        if tensor in self.dtvTensors:
            return (self.pgr + 1 + int(self.dtvSpareSet)) * (self.numSubIterK // self.lrA.k)
        if tensor in self.doubleBufferTensors:
            return 2
        return 1 if self.plr == 0 else self.lrLookaheadFor(tensor) + 1

    @property
    def spanNgllMerge(self) -> bool:
        """Does the tail run all four of a partition's k-subiterations?

        Asked from two very distant places -- here, where it sets the prefetch
        distance, and again at register allocation and emission -- so it lives
        on the config and is read nowhere else. The two used to read the
        environment separately with different defaults, and the build quietly
        reserved registers for a tail it then declined to emit.
        """
        if self.spanTailOverride is not None:
            return self.spanTailOverride
        if self.pgr < 2 or not self.blockSched:
            return False
        if self.tailOwnTiles:
            # The parent keeps the baseline schedule and allocation; only the
            # sub-scheduler built in _build_tail_merged spans.
            return False
        return True

    @property
    def scaleGroupReadTensors(self) -> tuple:
        """Scale tensors read as one aligned dword per tile pair ("perm" and "modtile")."""
        return tuple(self.scalePermTensors) + tuple(self.scaleModTensors)

    def scalePieceEndTiles(self, tensor: str) -> frozenset:
        """Last tiles of the pieces, but the last piece, a "perm" scale dimension is read in.

        The single-period schedule reads the scales of a partitioned dimension
        partition by partition (cut at even tiles).  Each such piece also reads
        the dword of the group behind it, into the register of its last (odd)
        tile, for a wave that starts mid-group.  The dual-period schedule reads
        a dimension as one event whatever the partitioning.
        """
        if tensor not in self.scalePermTensors or self.dualPeriodScale:
            return frozenset()
        prefix = self._prefixM if tensor == 'SA' else self._prefixN
        return frozenset(b - 1 for b in prefix[1:-1])

    @property
    def partitionSizesM(self) -> List[int]:
        return self._partitionSizesM

    @property
    def partitionSizesN(self) -> List[int]:
        return self._partitionSizesN

    @property
    def hasScale(self) -> bool:
        return self.lrSA is not None and self.lrSB is not None

    @property
    def numPartitionsM(self) -> int:
        return len(self._partitionSizesM)

    @property
    def numPartitionsN(self) -> int:
        return len(self._partitionSizesN)

    @property
    def numPartitions(self) -> int:
        return self.numPartitionsM * self.numPartitionsN

    def partition_coords(self, pi: int) -> Tuple[int, int]:
        """Return (M-partition, N-partition) in configured execution order."""
        assert 0 <= pi < self.numPartitions
        if self.partitionOrder == "n-major":
            return pi // self.numPartitionsN, pi % self.numPartitionsN
        return pi % self.numPartitionsM, pi // self.numPartitionsM

    @staticmethod
    def get_partition_candidates(tileInfoA, tileInfoB) -> list:
        """Return partition candidates as [(partitionSizeM, partitionSizeN), ...].

        For the smaller dimension, uses a single partition (full size).
        For the larger dimension, starts at full size then jumps to divUp(dim,2)
        and decrements from there, skipping unbalanced 2-partition sizes.
        """
        M = tileInfoA.localMMATileGrid[0]
        N = tileInfoB.localMMATileGrid[0]

        def divUp(n, d):
            return (n + d - 1) // d

        def partitionSizes(dim):
            return [dim] + list(range(divUp(dim, 2), 0, -1))

        if N >= M:
            candidates = [(M, s) for s in partitionSizes(N)]
        else:
            candidates = [(s, N) for s in partitionSizes(M)]

        return candidates


def dualPeriodPartitionSizes(waveTiles: int, scaleReadTiles: int, dim: str) -> List[int]:
    """Partition sizes of one MIWaveTile dimension of a dual-period MXFP8 main loop.

    Kernel.mainLoop forces SchedulerConfig._even_split_size(waveTiles,
    scaleReadTiles) and SchedulerConfig normalizes it at that granularity
    (9 tiles read per tile -> [5, 4]; per pair -> [9]).  Solution validation
    counts the partitions with this, before a scheduler exists.
    """
    return SchedulerConfig._normalize_partition_sizes(
        SchedulerConfig._even_split_size(waveTiles, scaleReadTiles), waveTiles, dim, scaleReadTiles)


# ── Schedule operation types ────────────────────────────────

@dataclass
class Emittable:
    """Base for anything placed in an EmittedModule."""
    kind: str = field(init=False, default="")


@dataclass
class MFMAPlacement(Emittable):
    """MFMA operation consuming data for one subIterK."""
    subIterK: int
    tileA: MFMATileRange       # A tiles consumed
    tileB: MFMATileRange       # B tiles consumed
    deps: List['Dep'] = field(default_factory=list)      # populated by annotate_deps()
    preOps: List['BaseOp'] = field(default_factory=list)     # populated by remove_cross_deps()
    postOps: List['BaseOp'] = field(default_factory=list)    # populated by insert_gr_lr_inc()
    vgpr_tile_maps: Dict[str, List[dict]] = field(default_factory=dict)  # {tensor: [{groupIdx: vgprTileId}]} per unroll iter

    def __post_init__(self):
        self.kind = 'mfma'

    def __str__(self):
        return (f"MFMAs (MT n, subIterK {self.subIterK}  ) "
                f"A : {self.tileA.fmt_tiles()} , B : {self.tileB.fmt_tiles()}")


@dataclass
class EntryScaleUse:
    """The MFMAs that bound a C0-entry scale read, as issue ranks in one body.

    Every unroll body issues its MFMAs in the same order with the same scale
    group per MFMA, so one pair of ranks holds for each of them.
    """
    firstUse: int              # first MFMA that reads the scale
    lastUse: int               # last MFMA that reads it


@dataclass
class LRPlacement(Emittable):
    """Local Read placement for one tensor in one subIterK slot."""
    tensor: str                # 'A', 'B', 'SA', 'SB'
    mtIteration: int           # 0 = current MT, 1 = next MT
    tiles: MFMATileRange
    subIterK_slot: int         # which subIterK this LR is placed in
    partition: int = 0         # which partition this LR belongs to
    targetPartition: int = 0   # partition that consumes the loaded operands
    balancedCurrentCell: bool = False  # half-disjoint balance: wrap tile read in its own first half
    # A balanced current-cell read: rank, in the body's MFMA order, of the
    # first MFMA that reads its tiles (_balance_half_disjoint_reads).
    consumerMfmaRank: Optional[int] = None
    # Dual-period scale read that partition 0's MFMAs consume (see
    # _place_scale_LRs_epoch); None for every other read.
    entryScale: Optional[EntryScaleUse] = None
    # The one unroll body that issues this read; None issues it in every
    # body (a dual-period scale read: in body 0).
    unrollBody: Optional[int] = None
    deps: List['Dep'] = field(default_factory=list)      # populated by annotate_deps()
    preOps: List['BaseOp'] = field(default_factory=list)     # populated by remove_cross_deps()
    postOps: List['BaseOp'] = field(default_factory=list)    # populated by insert_gr_lr_inc()
    vgpr_tile_map: List[dict] = field(default_factory=list)  # [{tileId: vgprTileId}] per unroll iter

    def __post_init__(self):
        self.kind = 'lr'

    def __str__(self):
        body = "" if self.unrollBody is None else f" body {self.unrollBody}"
        return (f"LR {self.tensor.ljust(2)} (MT {fmt_mt(self.mtIteration)}, "
                f"subIterK {self.tiles.fmt_k()}) {self.tiles.fmt_tiles()}{body}")


@dataclass
class GRPlacement(Emittable):
    """Global Read placement for one tensor in one subIterK slot."""
    tensor: str                # 'A', 'B', 'SA', 'SB'
    mtIteration: int           # 0 = current MT, 1 = next MT, 2 = two MTs ahead
    tiles: MFMATileRange
    subIterK_slot: int         # which subIterK this GR is placed in
    partition: int = 0         # which partition this GR belongs to
    unrollId: int = 0          # which inner-DU iteration (0 for single-DU configs)
    deps: List['Dep'] = field(default_factory=list)      # populated by annotate_deps()
    preOps: List['BaseOp'] = field(default_factory=list)     # populated by remove_cross_deps()
    postOps: List['BaseOp'] = field(default_factory=list)    # populated by insert_gr_lr_inc()
    # Destination operand tiles of a direct-to-VGPR load, [{tileId: vgprTileId}] per unroll iter.
    vgpr_tile_map: List[dict] = field(default_factory=list)

    def __post_init__(self):
        self.kind = 'gr'

    def __str__(self):
        return (f"GR {self.tensor} (MT {fmt_mt(self.mtIteration)}, "
                f"subIterK {self.tiles.fmt_k()}) ids {self.tiles.fmt_tiles()}")


# ── Per-subIterK container ──────────────────────────────────

@dataclass
class SubIterKSlot:
    """All operations placed in one subIterK step."""
    subIterK: int
    mfma: Optional[MFMAPlacement] = None
    lrs: List[LRPlacement] = field(default_factory=list)
    grs_by_unroll: Dict[int, List[GRPlacement]] = field(default_factory=lambda: {0: []})

    @property
    def grs(self) -> List[GRPlacement]:
        """All GRs across all unrollIds, in uid order."""
        result = []
        for uid in sorted(self.grs_by_unroll.keys()):
            result.extend(self.grs_by_unroll[uid])
        return result


# ── Dependency types ────────────────────────────────────────

@dataclass
class WaitGRCounts:
    """Per-tensor inflight load counts for wait_gr preOp."""
    A: int = 0
    B: int = 0
    SA: int = 0
    SB: int = 0
    # When True, emit_wait_gr resolves the count as
    # tileInfoA.numGRTotal + tileInfoB.numGRTotal + SA_count + SB_count
    # — the exact number of buffer_load instructions in flight.
    # Used for the PGR=2 preloop GR reorder (single-partition fast path).
    use_num_gr_total: bool = False
    # When True, A/B/SA/SB hold raw GRPlacement counts (one per subtile atom).
    # emit_wait_gr converts to buffer_loads via ceil(count / loadRatioGR),
    # which is exact for any partition/GR-subtile geometry.
    # Used for the PGR=2 preloop GR reorder when numPartitions > 1.
    use_gr_placement_counts: bool = False

    def __str__(self):
        if self.use_gr_placement_counts:
            return f"mt1_gr_placements(A={self.A} B={self.B} SA={self.SA} SB={self.SB})"
        if self.use_num_gr_total:
            return "num_gr_total"
        parts = []
        for t in ('A', 'B', 'SA', 'SB'):
            v = getattr(self, t)
            if v:
                parts.append(f"{t}={v}")
        return ",".join(parts) if parts else "0"


@dataclass
class BaseOp(Emittable):
    """Base class for typed dependency operations in a before-chain."""

    def __str__(self):
        return self.kind


@dataclass
class WaitGROp(BaseOp):
    """Wait for global reads to complete. Optionally includes a sync barrier."""
    wait_gr_counts: Optional[WaitGRCounts] = None
    # Some generated bodies intentionally omit requests (dual-period scales,
    # for example).  Epoch-frontier waits therefore need a distinct count for
    # each statically unrolled body; emitters that do not use this leave it
    # unset and retain the legacy wait_gr_counts behavior.
    wait_gr_counts_by_unroll: Optional[Tuple[WaitGRCounts, ...]] = None
    has_sync: bool = False
    adjustVmcnt: bool = True
    # When True the emitter ignores wait_gr_counts and forces a full vmcnt(0)
    # drain (all outstanding global reads must retire). wait_gr_counts is still
    # populated with the precise per-tensor inflight estimate for diagnostics,
    # and force_drain survives _merge_preops so the min-count merge cannot
    # silently weaken the drain back to a partial vmcnt.
    force_drain: bool = False
    # Half (0 or 1) whose opening wait this is in a half-disjoint body.
    halfOpener: Optional[int] = None
    # Wait of a direct-to-VGPR A operand.  Its count is set on the final scheduled stream
    # (SubtileVmcntWait), so every pass before that sees a full drain.
    dtvA: bool = False
    # Wait for only a prefix of the issued loads: the emitter adds trailingLoads
    # (younger vmem loads issued after the last prefetch load) to the count.
    progressive: bool = False
    trailingLoads: int = 0

    def __post_init__(self):
        self.kind = 'wait_gr'

    def __str__(self):
        if self.wait_gr_counts_by_unroll:
            return (f"{self.kind}("
                    + ",".join(str(c) for c in self.wait_gr_counts_by_unroll)
                    + ")")
        if self.wait_gr_counts:
            return f"{self.kind}({self.wait_gr_counts})"
        return self.kind


@dataclass
class WaitLROp(BaseOp):
    """Wait for local reads to complete. Optionally includes a sync barrier."""
    has_sync: bool = False
    # An MFMA's wait at a lookahead of two or more: its lgkmcnt is counted on the
    # final body (SubtileLgkmWait) instead of draining every read in flight.
    counted: bool = False
    # The local reads a global read's wait has to see retired (the LDS data the
    # global read overwrites); an empty list keeps the full drain.
    collisions: List['LRPlacement'] = field(default_factory=list)

    def __post_init__(self):
        self.kind = 'wait_lr'

    def __str__(self):
        return 'wait_lr_sync' if self.has_sync else 'wait_lr'


@dataclass
class ScaleFixOp(BaseOp):
    """Byte fix-up of freshly read scale dwords of an odd per-wave tile count ("perm": every pair register; "modtile": the mod tile's).

    A register is fixed once after the reads of its event have returned and
    before the first MFMA that consumes it; a second run on the same data would
    rotate a mid-group wave's bytes twice.

    fixes[tensor][unroll_iter] lists the fix-ups of this op in the order they
    are emitted: (index of the pair register within its read event, vgprTileId
    of the register, vgprTileId of the register its upper byte pair comes
    from).  "perm": the source is the next pair register of the event as read
    (not yet fixed), the register itself for the last pair of a dimension, or,
    for the last pair of a partition piece, the register holding the dword of
    the group behind the piece.  "modtile": one fix-up, of the mod tile's
    register from itself.  A fix-up of a register from itself is not emitted
    for the 2D A scale (scaleFixIsIdentity), only for the 1D scale.
    """
    fixes: Dict[str, List[List[Tuple[int, int, int]]]] = field(default_factory=dict)

    def __post_init__(self):
        self.kind = 'scale_fix'

    def __str__(self):
        return f"scale_fix({','.join(sorted(self.fixes))})"


@dataclass
class SyncOp(BaseOp):
    """Standalone sync barrier."""
    def __post_init__(self):
        self.kind = 'sync'


@dataclass
class MaskKOp(BaseOp):
    """Zero A and B vgprs whose K-index >= remaining
    tail K, for one subIterK group.
    """
    subIterK: int = 0
    vgpr_tile_map: dict = field(default_factory=dict)

    def __post_init__(self):
        self.kind = 'mask_k'

    def __str__(self):
        return f"mask_k(k={self.subIterK})"


@dataclass
class LRIncOp(BaseOp):
    """LDS buffer swap for local reads on a specific tensor."""
    tensor: str = ""
    isUnrollSwap: bool = False  # True when swap is at a unrollId boundary; preserved in NLL
    # Destination double-buffer (unrollId) this swap points LR at. Display-only:
    # surfaced by print_emit_dep_order so an unroll-swap is not mistaken for a bug
    # when the following same-MT LR belongs to a different uid. Ignored by codegen.
    unrollId: int = 0

    def __post_init__(self):
        self.kind = 'lr_inc'

    def __str__(self):
        return f"lr_inc({self.tensor})"


@dataclass
class GRIncOp(BaseOp):
    """Pointer update + LDS swap for global reads on a specific tensor."""
    tensor: str = ""
    unrollId: int = 0
    # Set on the PGR=2 pre-loop advance between the two prefetch clusters, where
    # the SRD must stay put when the summation fits in one DepthU. See emitSrdAdvance.
    holdOnLastIter: bool = False
    # Set on the tail loop's advance between uids, where Srd+2 has been tightened
    # to K_rem and so has to shrink with the base. See emitSrdAdvance.
    tightenLimit: bool = False

    def __post_init__(self):
        self.kind = 'gr_inc'

    def __str__(self):
        return f"gr_inc({self.tensor})"


@dataclass
class GL2PrefetchOp(BaseOp):
    """Issue GL2 prefetch loads (global_prefetch_b8) for all tensors."""

    def __post_init__(self):
        self.kind = 'gl2_prefetch'

    def __str__(self):
        return "gl2_prefetch"


@dataclass
class GL2PrefetchIncOp(BaseOp):
    """Increment GL2 prefetch addresses with end-of-K guard."""

    def __post_init__(self):
        self.kind = 'gl2_prefetch_inc'

    def __str__(self):
        return "gl2_prefetch_inc"


@dataclass
class SkipOp(BaseOp):
    """Skip guard: compare LoopCounter and branch.

    target is normally a short name (e.g. 'NLL'); the emitter prefixes 'SkipTo'.
    Set rawLabel=True to pass the label name through verbatim
    (e.g. 'SkipTailLoopL'). branchComment overrides the default."""
    compare: str = ""
    value: int = 0
    target: str = ""
    rawLabel: bool = False
    branchComment: str = ""

    def __post_init__(self):
        self.kind = 'skip'

    @property
    def tensor(self) -> str:
        return f"{self.compare}:{self.value}:{self.target}"

    def __str__(self):
        return f"skip({self.tensor})"


@dataclass
class InlineModuleOp(BaseOp):
    """Inline a writer-built Module at this point in the schedule.

    The callback receives the InstructionEmitter (so it can reach writer,
    kernel, tensorParametersMap, etc.) and must return a rocisa Module.
    Use this for one-off boilerplate that doesn't deserve its own Op class."""
    build: Optional[Callable] = None
    label: str = "inline"

    def __post_init__(self):
        self.kind = 'inline'

    def __str__(self):
        return f"inline({self.label})"


@dataclass
class Dep:
    """Dependency on another placement (annotate_deps output)."""
    ref: Union[LRPlacement, GRPlacement]
    mt_offset: int = 0  # 0 = same MT, -1 = prev MT, -2 = two MTs back, ...




# ── Emitted output ─────────────────────────────────────────

@dataclass
class EmittedModule:
    """One emitted module with before-link for instruction scheduling.

    Compatible with SubtileBasedInstructionScheduler.instructionSchedule().
    Instructions are left empty at the logical level — filled during emission.
    """
    moduleId: int = -1
    instructions: list = field(default_factory=list)
    # Optional per-instruction scheduler metadata populated by the concrete
    # emitter. Entries stay aligned with ``instructions``.
    instructionMetadata: list = field(default_factory=list)
    before: Optional[int] = None   # moduleId that must complete before this module
    source: Optional[Emittable] = None

    @property
    def opType(self) -> str:
        return self.source.kind if self.source else ""


class EpilogueFreeList:
    """VGPR free-list for the single-pass woven epilogue store allocator.

    As the store drains pair-by-pair (ascending gap position), each relocated
    terminal MFMA retires its operand VGPRs once its LAST reader has executed at
    its gap -- ``release`` returns those registers to the pool. The DPP cacheline align then
    ``acquire``s a 4-consecutive, 2-aligned quad for a coalesced store's blend or
    pack destination, and ``give_back``s it after the store has read it so the next
    pair can recycle it. Supply grows monotonically along the drain, so a forward
    sweep can satisfy demand without any fresh allocation (zero VGPR cost).

    This is a bookkeeping structure over VGPR *offsets*; it never allocates from
    the real register pool. It is inert unless ``acquire`` is called -- the
    plain-woven store (no cacheline align) only ever releases, so it changes no codegen.
    """

    __slots__ = ("_free", "_held")

    def __init__(self):
        self._free = set()   # offsets currently free (retired, not handed out)
        self._held = set()   # offsets handed out via acquire, awaiting give_back

    def release(self, offsets):
        """Return retired operand VGPR offsets to the free pool."""
        for off in offsets:
            if off not in self._held:
                self._free.add(off)

    def _quad_base(self, free):
        for b in sorted(free):
            if b % 2 == 0 and all((b + j) in free for j in range(4)):
                return b
        return None

    def can_acquire_quads(self, n):
        """True if ``n`` disjoint 4-consecutive 2-aligned quads are free now."""
        free = set(self._free)
        for _ in range(n):
            b = self._quad_base(free)
            if b is None:
                return False
            free.difference_update(range(b, b + 4))
        return True

    def acquire_quad(self):
        """Hand out one 4-consecutive 2-aligned free quad (its base), or None."""
        b = self._quad_base(self._free)
        if b is None:
            return None
        for j in range(4):
            self._free.discard(b + j)
            self._held.add(b + j)
        return b

    def give_back(self, base):
        """Recycle an acquired quad after its store has read it."""
        for j in range(4):
            self._held.discard(base + j)
            self._free.add(base + j)

    def free_count(self):
        return len(self._free)


# ── Main scheduler class ───────────────────────────────────

class LogicalScheduler:
    """Subtile-based logical scheduler.

    Pass methods are standalone; call build() to run the full pipeline.
    """

    _PASS_METHODS: ClassVar[Dict[Pass, str]] = {}

    def pipeline_pass(p, _methods=_PASS_METHODS):
        """Register a pipeline pass method. Use as @pipeline_pass(Pass.LR) on pass methods."""
        def decorator(fn):
            _methods[p] = fn.__name__
            return fn
        return decorator

    def __init__(self, config: SchedulerConfig):
        self.config = config
        self.tensors: List[str] = ['A', 'B'] + (['SA', 'SB'] if config.hasScale else [])
        # Shared mutable state across passes. The same field holds different
        # stage representations over time; see ScheduleTypes for stage meanings.
        self._partitions: Optional[Union[LogicalSchedule, AnnotatedSchedule, AugmentedSchedule]] = None
        self._emitted: Optional[EmittedSchedule] = None
        self._preloop_emitted: Optional[EmittedSchedule] = None
        # MT1 GR atoms the preloop issues after every MT0 load: a wait that leaves
        # at most these in flight on its skip to NGLL drains MT0. None when the
        # preloop does not bound them.
        self._preloopNgllInflight: Optional[WaitGRCounts] = None
        # True when the preloop's MT1 arm leaves MT0 loads its own reads do not
        # use in flight (_order_preloop_mt0_by_first_reads).
        self._preloopDefersMt0 = False
        # True when the preloop's skip to NLL is only taken after a vmcnt(0) and
        # its barrier, so dropRedundantExitSyncs may carry that state into NLL.
        self._preloopNllSkipDrained = False
        # The entry scale reads the loop tail had no gap for: the next C0 and
        # the NGLL behind the loop take them.
        self._entryScaleSpill = None
        # Local-read drains the half schedulers relaxed in this kernel, for
        # dropRelaxedFencesThatRetireNothing.
        self._relaxedFences = []
        # Fused-store arm label (NGLL_C<n>_INIT, NLL_C<n>_FUSED) -> the modules
        # that arm runs, in order, for the exit checks.
        self._fusedExitArms = {}
        # The scale reads the bodies of this kernel issue for the epoch after
        # them, for checkScalePrefetchPaths.
        self._nextEpochScaleReads = []
        self._ngll_emitted: Optional[EmittedSchedule] = None
        self._ngll_first_emitted: Optional[EmittedSchedule] = None
        self._nll_emitted: Optional[EmittedSchedule] = None
        # The four-deep tail (see build_tail_merged) and the scheduler that
        # produced it; the latter owns the tile maps the emitter needs.
        self._tail_merged_emitted: Optional[EmittedSchedule] = None
        self._tail_own_peaks: Optional[dict] = None
        self._tail_prime_emitted: Optional[list] = None
        self._tail_merged_scheduler: Optional['LogicalScheduler'] = None
        # Second wait/barrier for the four-deep tail's in-flight unroll half,
        # and the slot it goes in front of. Both stay None unless the split
        # entry is on; see _tailUidSyncSlot.
        self._tail_uid_sync_slot: Optional[tuple] = None
        self._tail_uid_sync: Optional[dict] = None
        # Tail-loop tile bookkeeping. Tail loop only use a subset of tiles, so we track which tileIds are
        # unused or freed for reuse within the tail loop.
        self._tail_unused_tile_ids: Dict[str, set] = {'A': set(), 'B': set(),
                                                      'SA': set(), 'SB': set()}
        self._tail_freed_tile_ids: Dict[str, set] = {'A': set(), 'B': set(),
                                                     'SA': set(), 'SB': set()}
        self._kernel = None
        # "perm" / "modtile" scale tensors this schedule cannot serve (see
        # _attach_scale_fix_ops); such a schedule is not used.
        self.scaleSchemeUnserved: set = set()
        # the part of it that _attach_scale_fix_ops added (redone when the pass is)
        self._scaleFixUnserved: set = set()
        self._mainloopC0Schedule = None
        # The labels _emitLoop has emitted a region module under.
        self._regionLabels = set()
        # What emitTailLoop checks a direct-to-VGPR tail against, set by _resolveAndCheckDtvWaits:
        # the main loop's A registers and every path that runs into the tail.
        self._dtvMainARegisters = frozenset()
        self._dtvTailEntryPaths = []
        self._dtvTilesPerSet = {}
        self._tailOwnTileIds = None
        # id of each main-loop LR/GR instruction -> (label, kind, tensor,
        # mtIteration, tiles) of its placement, for checkMainLoopLdsOverwrites.
        self._mainLoopOrigins = {}
        # The A/B ds_reads emitted into _mainloopC0Schedule.
        self._mainloopC0DataReads = []
        # (tensor, atom tile start) -> half its GR issues in, or None without
        # a uniform epoch.  Set by place_LRs.
        self._halfLoadHalf: Optional[Dict[Tuple[str, int], int]] = None

    @property
    def halfDisjoint(self) -> bool:
        return self._halfLoadHalf is not None

    @staticmethod
    def _isSteadyBody(label) -> bool:
        """Mainloop copies and the NGLL copies: full bodies that run back to back.

        The NGLL is a mainloop body without its loads, so the body passes that
        place reads and trim waits apply to it as well.
        """
        return label.startswith("MAINLOOP") or (
            label.startswith("NGLL_C") and label[len("NGLL_C"):].isdigit())

    @staticmethod
    def _isNllBody(label) -> bool:
        return label.startswith("NLL_C") and label[len("NLL_C"):].isdigit()

    # ── Place LRs ─────────────────────────────────────────

    def _reg_tile(self, tensor: str, t: int) -> int:
        """The tile whose register tile t of `tensor` is read into and used from: the key registers are assigned by.

        A tensor is read at its granularity, one register per `mn` tiles.  A
        group-read scale tensor (odd tile count, "perm" / "modtile") keeps a
        granularity of one tile for the placement of its reads, but reads one
        dword per tile pair into one register: both tiles of a pair have the
        even tile's.  The exception is the odd tile that ends a piece of a
        "perm" dimension read in pieces: it has a register of its own, which
        takes the dword of the group behind the piece
        (MFMASchedulerConfig.scalePieceEndTiles).
        """
        cfg = self.config
        if tensor in cfg.scaleGroupReadTensors:
            return t if t in cfg.scalePieceEndTiles(tensor) else t - (t % SCALE_SUBTILES_PER_GROUP)
        mn = {'A': cfg.lrA, 'B': cfg.lrB, 'SA': cfg.lrSA, 'SB': cfg.lrSB}[tensor].mn
        return (t // mn) * mn

    def _partition_tile_range(self, pi: int) -> dict:
        """Return {'A': (start, end), 'B': (start, end)} for partition pi.

        Tile ranges are derived from prefix sums and the configured traversal
        order.  The default is M-major; N-major is used by the 2x2
        partition-directed path.
        """
        cfg = self.config
        piM, piN = cfg.partition_coords(pi)
        return {'A': (cfg._prefixM[piM], cfg._prefixM[piM + 1]),
                'B': (cfg._prefixN[piN], cfg._prefixN[piN + 1])}

    def _first_half_mfmas(self) -> int:
        """MFMAs one body issues in partitions [0, P/2)."""
        cfg = self.config
        total = 0
        for pi in range(cfg.numPartitions // 2):
            tiles = self._partition_tile_range(pi)
            total += ((tiles['A'][1] - tiles['A'][0])
                      * (tiles['B'][1] - tiles['B'][0])
                      * cfg.numSubIterK)
        return total

    @pipeline_pass(Pass.LR)
    def place_LRs(self) -> LogicalSchedule:
        """Place MFMAs and LRs based on read granularities.

        Returns a list of partitions, each containing a list of SubIterKSlots.

        Each LR prefetches data for the next subIterK group. Within-partition
        prefetches use current partition tiles; cross-partition prefetches
        (wrapping) use next partition tiles.

        Two tracking mechanisms:
        - loaded_ranges: tracks tile ranges in VGPR per side. Wrapping LRs
          are only placed when the next partition's tiles aren't already loaded.
        - placed: tracks (tensor, k-range, tile-range) of non-wrapping LRs
          placed so far across partitions. Skips redundant K-prefetch when
          the same data was already loaded by an earlier partition.
        """
        if self.config.lrLookahead == 0:
            return self._place_LRs_PLR0()

        cfg = self.config
        numP = cfg.numPartitions
        part_ranges = [self._partition_tile_range(pi) for pi in range(numP)]

        # Skipping a re-read is only sound for tensors whose registers still
        # hold the data when the next partition wants it; the rest reload.
        retained = self._lr_tensors_retained_across_partitions()
        side_retained = {
            side: all(t in retained for t, _ in self._lr_tensors()
                      if TENSOR_SIDE[t] == side)
            for side in ('A', 'B')}

        # Track which tile ranges are currently loaded in VGPR (for wrapping decisions).
        loaded_ranges = {'A': {part_ranges[0]['A']},
                         'B': {part_ranges[0]['B']}}

        # Track placed K-prefetch LRs across partitions (for dedup).
        placed = set()

        partitions = []
        for pi in range(numP):
            cur, nxt = part_ranges[pi], part_ranges[(pi + 1) % numP]
            is_last = (pi == numP - 1)

            load = {}
            for side in ('A', 'B'):
                load[side] = (is_last or not side_retained[side]
                              or nxt[side] not in loaded_ranges[side])

            next_pi = (pi + 1) % numP
            slots = self._place_LRs_for_partition(
                cur, nxt, is_last, load, placed, pi, next_pi, retained)
            for slot in slots:
                for lr in slot.lrs:
                    lr.partition = pi
            partitions.append(slots)

            for side in ('A', 'B'):
                if load[side]:
                    loaded_ranges[side] = {cur[side], nxt[side]}

        if cfg.dualPeriodScale:
            self._place_scale_LRs_epoch(partitions)

        self._balance_half_disjoint_reads(partitions)
        self._halfLoadHalf = self._plan_half_disjoint_loads(partitions)
        if self._halfLoadHalf is None and cfg.uniformPgrEpoch:
            failures = self._half_disjoint_gate_failures()
            raise HalfDisjointPlanRefused(
                "half-disjoint plan refused: "
                + ("config lacks " + ", ".join(failures) if failures else
                   f"partitions {cfg.partitionSizesM}x{cfg.partitionSizesN} "
                   f"({cfg.partitionOrder}) read an A/B tile outside one half"))

        self._partitions = partitions
        return partitions

    def _half_disjoint_gate_failures(self) -> List[str]:
        """The config terms that rule the half-disjoint plan out before any layout check."""
        cfg = self.config
        numP = cfg.numPartitions
        terms = (
            ("uniformPgrEpoch", cfg.uniformPgrEpoch),
            ("dualPeriodScale", cfg.dualPeriodScale),
            (f"numSubIterK == 1 (got {cfg.numSubIterK})", cfg.numSubIterK == 1),
            (f"an even partition count >= 2 (got {numP})", numP >= 2 and numP % 2 == 0),
            ("SPREAD GR placement", cfg.grPlacement == GRPlacementStrategy.SPREAD),
            ("single-DU data", not self._is_multi_du()),
        )
        return [name for name, ok in terms if not ok]

    def _balance_half_disjoint_reads(self, partitions):
        """Read late partition-0 A tiles in their own first half instead of the wrap prefetch.

        On the half-disjoint path a tile's load and its read sit in opposite halves: a tile the
        previous iteration's wrap prefetch reads (second half) loads in the first half, one read
        in its own first half loads in the second.  The first half therefore issues one load per
        wrap tile and the second one per own tile, whatever the MFMA split.  With an even split
        and more wrap tiles than own ones, moving k = (wrap - own) // 2 A tiles from the wrap
        prefetch to a read in partition 0 itself evens both: k loads move to the second half and
        2 * k reads per tile to the first.  The read stays legal there: its LDS data has been
        visible since the previous mid barrier, its registers are free after the previous
        iteration's last reader, and its overwriting load now issues after the mid barrier.
        Only A tiles with at least BALANCE_MIN_LEAD_MFMAS partition-0 MFMAs ahead of their first
        use move (partition MFMAs run A-outer, so A tile j of the partition first feeds MFMA
        j * nB).
        """
        cfg = self.config
        numP = cfg.numPartitions
        if self._half_disjoint_gate_failures():
            return
        half = numP // 2
        ranges = [self._partition_tile_range(pi) for pi in range(numP)]
        mfmas = [(r['A'][1] - r['A'][0]) * (r['B'][1] - r['B'][0]) for r in ranges]
        perTile = {t: max(1, int(cfg.grLoadsPerAtom.get(t, 1))) / g.mn
                   for t, g in (('A', cfg.grA), ('B', cfg.grB))}
        wrapTiles, ownTiles, wrapLoads, ownLoads, wrapA = 0, 0, 0, 0, None
        for pi, slots in enumerate(partitions):
            for slot in slots:
                for lr in slot.lrs:
                    if lr.tensor not in ('A', 'B'):
                        continue
                    n = lr.tiles.tileId_end - lr.tiles.tileId_start
                    if lr.mtIteration == 1 and pi >= half:
                        wrapTiles += n
                        wrapLoads += n * perTile[lr.tensor]
                        if lr.tensor == 'A':
                            wrapA = lr
                    elif lr.mtIteration == 0 and pi < half and lr.targetPartition != pi:
                        ownTiles += n
                        ownLoads += n * perTile[lr.tensor]
                    else:
                        return
        if wrapA is None:
            return
        moved = planHalfDisjointBalance(
            sum(mfmas[:half]), sum(mfmas[half:]), wrapTiles, ownTiles,
            (wrapA.tiles.tileId_start, wrapA.tiles.tileId_end),
            ranges[0]['B'][1] - ranges[0]['B'][0], cfg.grA.mn, cfg.lrA.mn,
            wrapLoads, ownLoads, perTile['A'])
        if moved is None:
            return
        ts, te = moved
        k = wrapA.tiles
        wrapA.tiles = MFMATileRange(k.subIterK_start, k.subIterK_end, k.tileId_start, ts)
        # Partition 0 runs first, so a rank in its MFMA order is the rank in
        # the body; the instruction scheduler never reorders MFMAs.
        from .InstructionEmitter import mfmaTilePairs
        consumer = next(
            rank for rank, (a, _b) in enumerate(mfmaTilePairs(
                list(range(*ranges[0]['A'])), list(range(*ranges[0]['B']))))
            if ts <= a < te)
        balanced = LRPlacement(
            tensor='A', mtIteration=0,
            tiles=MFMATileRange(k.subIterK_start, k.subIterK_end, ts, te),
            subIterK_slot=0, partition=0, targetPartition=0, balancedCurrentCell=True,
            consumerMfmaRank=consumer)
        partitions[0][0].lrs.insert(0, balanced)

    def _plan_half_disjoint_loads(self, partitions):
        """Return the load half of every A/B GR atom, or None.

        Partitions [0, P/2) are the first half and the rest the second.  A
        tile read only by the previous iteration's wrap prefetch, in the
        second half, loads in the first half.  A tile read only in the first
        half of its own iteration loads in the second.  Either way the read
        and the overwrite sit in different halves, and the load is three
        half barriers ahead of the next read of the tile.

        Any other read, a current-cell A/B read, an atom covering tiles of
        both kinds, or a tensor whose first load does not start at tile zero
        (where its SRD advance sits) returns None.
        """
        cfg = self.config
        numP = cfg.numPartitions
        if self._half_disjoint_gate_failures():
            return None
        half = numP // 2
        readHalf = {}
        for pi, slots in enumerate(partitions):
            for slot in slots:
                for lr in slot.lrs:
                    if lr.tensor not in ('A', 'B'):
                        continue
                    if (lr.mtIteration == 0 and pi < half
                            and (lr.targetPartition != pi or lr.balancedCurrentCell)):
                        loadHalf = 1
                    elif lr.mtIteration == 1 and pi >= half:
                        loadHalf = 0
                    else:
                        return None
                    for tile in lr.tiles.tileId_list:
                        if readHalf.setdefault((lr.tensor, tile), loadHalf) != loadHalf:
                            return None

        plan = {}
        for tensor, gran, numTiles in (('A', cfg.grA, cfg.numMFMATilesM),
                                       ('B', cfg.grB, cfg.numMFMATilesN)):
            for start in range(0, numTiles, gran.mn):
                halves = {readHalf.get((tensor, tile))
                          for tile in range(start, min(start + gran.mn, numTiles))}
                if len(halves) != 1 or None in halves:
                    return None
                plan[(tensor, start)] = halves.pop()
            if plan[(tensor, 0)] != min(
                    h for (t, _), h in plan.items() if t == tensor):
                return None
        return plan

    def _place_scale_LRs_epoch(self, partitions):
        """Place the per-epoch scale LRs for the dual-period MXFP8 path.

        Scales live on the 256-K epoch, not on the data subIterK axis, so the
        per-partition K-chunk placement never emits them (numSubIterK=1 while the
        scale LR spans k=0..lrS.k).  Instead, read every mn-group across the full
        free dimension exactly once per epoch: for MIWT 8x4 that is 4 scale-A
        groups + 2 scale-B groups = six packed ds_reads, each covering both K
        phases (k=0..lrS.k).  These VGPRs are then reused by every partition
        and both K phases of the epoch.

        A group goes at the epoch start (partition 0, slot 0, unroll body 0).
        When _entry_scales_qualify, the groups partition 0's own MFMAs consume
        (the entry scales) are instead prefetched like its A/B operands: in
        the last partition of the body ahead of the epoch, as a read of the
        next epoch (MT n+1), so their latency hides behind that body's last
        MFMAs.  Only the last unroll body precedes an epoch start, and the
        preloop seeds the first epoch (_make_entry_scale_seed_lrs).
        """
        cfg = self.config
        slot0 = partitions[0][0]
        entryUses = self._entry_scale_uses()
        lastSlot = partitions[-1][-1]
        # The scale LR physically reads a dword spanning both K phases of the
        # epoch, but the logical schedule has a single data subIterK slot: tie
        # the LR to that slot (k=0..numSubIterK) so MFMA->LR / GR->LR deps match.
        # K-phase 0/1 selection within the epoch is an ISA detail handled by the
        # MFMA scale-byte selector, not by a second subIterK slot.
        entries = []
        for tensor, gran, numTiles in (('SA', cfg.lrSA, cfg.numMFMATilesM),
                                       ('SB', cfg.lrSB, cfg.numMFMATilesN)):
            for g in range(0, numTiles, gran.mn):
                # The empty placement of a group-read pair's odd tile goes with its pair's read.
                use = entryUses.get((tensor, self._reg_tile(tensor, g)))
                lr = LRPlacement(
                    tensor=tensor,
                    mtIteration=0 if use is None else 1,
                    tiles=MFMATileRange(0, cfg.numSubIterK, g, g + gran.mn),
                    subIterK_slot=0 if use is None else lastSlot.subIterK,
                    targetPartition=0,
                    entryScale=use,
                    unrollBody=None if use is None else cfg.scaleReuse - 1,
                )
                if use is None:
                    lr.partition = 0
                    slot0.lrs.append(lr)
                else:
                    lr.partition = cfg.numPartitions - 1
                    entries.append(lr)
        # In first-use order, ScaleA first: the order the gaps are handed out.
        lastSlot.lrs.extend(sorted(entries, key=self._entry_scale_order))

    @staticmethod
    def _entry_scale_order(lr: LRPlacement) -> tuple:
        return (lr.entryScale.firstUse, LogicalScheduler._TENSOR_ORDER[lr.tensor])

    def _entry_scales_qualify(self) -> bool:
        """Can partition 0's scale reads leave C0 for the body ahead of it?

        Needs the half-disjoint dual-period schedule with both dimensions
        partitioned and one scale register per two MFMA tiles; each tensor
        then keeps a register that only a later partition reads.

        An even dimension reads a pair per placement, and partition 0 has to
        consume whole pairs.  A "modtile" dimension (odd MIWaveTile) places
        its reads per tile but still fills one register per pair
        (_reg_tile), and its pairs need no fix-up: only the mod tile's
        register is fixed, and the mod tile is the dimension's last tile,
        which a partitioned dimension never has in partition 0.  Its
        partition 0 may end inside a pair; the pair's register is then an
        entry scale that later partitions read as well
        (_entry_scale_uses ranks every reader).

        A "perm" dimension fixes every pair register in front of its first
        consumer, from the register behind it as read.  The fix-ups of the
        registers partition 0 uses sit in front of C0's first MFMA, so the
        entry scales of such a tensor are those registers and the one
        behind the last of them, which the last fix-up takes its upper
        bytes from (_perm_entry_end).  The fix-ups stay where they are, in
        C0; they now follow reads issued in the body before, an order
        checkScaleFixOrder does not see (it walks one region) and
        checkScalePrefetchPaths holds on every path.  A tensor whose
        registers would all be entry scales keeps the kernel on the
        unprefetched schedule: the epoch-start reads carry the tensor's
        one address swap per epoch, and none would be left in C0 (a
        "perm" dimension of 3 or 5 tiles).
        """
        cfg = self.config
        if not (cfg.dualPeriodScale
                and cfg.scaleReuse == 2
                and cfg.pgr == 2
                and cfg.prefetchNextPartition
                and cfg.uniformPgrEpoch
                and cfg.numSubIterK == 1
                and cfg.numPartitionsM > 1
                and cfg.numPartitionsN > 1):
            return False
        first = self._partition_tile_range(0)
        for tensor, gran in (('SA', cfg.lrSA), ('SB', cfg.lrSB)):
            start, end = first[TENSOR_SIDE[tensor]]
            if start != 0:
                return False
            if tensor in cfg.scaleModTensors:
                continue
            if tensor in cfg.scalePermTensors:
                numTiles = cfg.numMFMATilesM if tensor == 'SA' else cfg.numMFMATilesN
                if self._perm_entry_end(tensor, end) >= numTiles:
                    return False
                continue
            if gran.mn != SCALE_SUBTILES_PER_GROUP or (end - start) % gran.mn:
                return False
        return True

    def _perm_entry_end(self, tensor: str, end: int) -> int:
        """First tile behind the entry registers of a "perm" tensor whose partition 0 ends at tile `end`.

        The registers of partition 0's tiles are fixed in front of its first
        MFMA; the last of them takes its upper bytes from the register behind
        it, which is therefore read with them.
        """
        return self._reg_tile(tensor, end - 1) + 2 * SCALE_SUBTILES_PER_GROUP

    def _entry_scale_uses(self) -> Dict[Tuple[str, int], EntryScaleUse]:
        """(tensor, register tile) of each scale register partition 0 consumes -> its uses.

        The ranks come from the logical MFMA order: partitions in sequence,
        each issuing mfmaTilePairs, with the register each MFMA takes its
        scale from (_reg_tile).  A register partition 0 shares with a later
        partition (a "modtile" pair cut by the partition boundary) has that
        partition's MFMAs among its uses.  The last entry register of a
        "perm" tensor (_perm_entry_end) is one partition 0 need not use at
        all: its ranks are those of the later partition that does, and the
        fix-up that takes its bytes sits ahead of rank 0.
        The instruction scheduler never reorders MFMAs, so these are the
        ranks in the emitted body as well.  Empty unless _entry_scales_qualify.
        """
        if not self._entry_scales_qualify():
            return {}
        from .InstructionEmitter import mfmaTilePairs
        cfg = self.config
        ranks = {}
        rank = 0
        for pi in range(cfg.numPartitions):
            tiles = self._partition_tile_range(pi)
            # Dual-period kernels are gfx950-only: no WMMA zigzag order.
            pairs = mfmaTilePairs(list(range(*tiles['A'])), list(range(*tiles['B'])))
            for _ in range(cfg.numSubIterK):
                for a, b in pairs:
                    for key in (('SA', self._reg_tile('SA', a)),
                                ('SB', self._reg_tile('SB', b))):
                        ranks.setdefault(key, [rank, rank])[1] = rank
                    rank += 1
        first = self._partition_tile_range(0)
        entryEnd = {tensor: (self._perm_entry_end(tensor, first[TENSOR_SIDE[tensor]][1])
                             if tensor in cfg.scalePermTensors else first[TENSOR_SIDE[tensor]][1])
                    for tensor in ('SA', 'SB')}
        return {(tensor, group): EntryScaleUse(firstUse=firstUse, lastUse=lastUse)
                for (tensor, group), (firstUse, lastUse) in ranks.items()
                if group < entryEnd[tensor]}

    def _lr_tensors_retained_across_partitions(self) -> set:
        """Tensors a later partition may read out of registers, not from LDS.

        A partition re-reading what an earlier one already loaded is pure waste
        -- it is the whole reason partitioning costs LDS bandwidth -- but the
        read can only be skipped while the registers still hold the data.

        The deterministic allocator gives each tile group two register sets and
        puts k chunk c in set c % 2, so a tensor with more than two chunks per
        unroll iteration overwrites its own earliest chunks before the
        partition loop comes back around; one whose chunks fit in the two sets
        has the entire iteration live at once. That is the difference between
        MT128x128x512 (four chunks, must reload) and MT256x256x256 (two chunks,
        need not), and it is why sharing the dedup unconditionally computed the
        tail chunks twice and the first ones never.

        The free-list allocator retains everything instead: it frees a tile at
        its last read across the whole partition sequence, so carrying one from
        partition 0 to partition 3 just gives it a longer live range rather
        than letting something else land on it. PGR=0 retains nothing -- one
        set, no prefetch, nothing to carry.

        All of that applies only on the MXF4 subtile path. Elsewhere the
        distinction did not exist and the answer is unconditionally "all".
        """
        cfg = self.config
        grans = [(t, g) for t, g in self._lr_tensors() if g is not None]
        if not cfg.isMxf4Subtile:
            # Off the MXF4 subtile path, every tensor is treated as retained.
            # That is not a claim about register lifetimes -- it is what the
            # scheduler did before this distinction existed, where the skip
            # decision rested on the tile range alone and the dedup pool was
            # shared unconditionally. Narrowing the set here would change the
            # schedule for MX-scaled subtile kernels this PR does not target.
            return {t for t, _ in grans}
        if cfg.pgr == 0:
            return set()
        if self._use_free_list_vgpr_allocation():
            return {t for t, _ in grans}
        return {t for t, g in grans
                if (cfg.numSubIterK // g.k)
                <= self._lr_tile_set_count(cfg.numSubIterK // g.k, t)}

    def _span_ngll_merge_enabled(self) -> bool:
        """Does the tail run all four of a partition's k-subiterations?

        Register allocation and emission both ask, and they have to agree:
        allocating for a tail that is never emitted only wastes registers, but
        emitting one that allocation did not plan for aliases the two unroll
        iterations onto one set of tiles. This deliberately ignores the
        emission-side nll_ft condition; it is the conservative direction.

        Off by default while the four-deep tail (build_tail_merged) is being
        brought up. It costs A the registers to stay live across four k-steps,
        and several library tiles already sit within single digits of the 256
        cap, where an overflow is a hard build failure rather than a silent drop.
        """
        return self.config.spanNgllMerge

    def _lr_tile_set_count(self, num_k_groups: int = 1,
                           tensor: Optional[str] = None) -> int:
        """Register sets per tile group for a tensor with num_k_groups chunks.

        Two sets is one per k chunk of a single unroll iteration, which is all
        the mainloop ever needs at plr<=1: chunk c lands in set c % 2 and an
        iteration never collides with itself. A deeper lookahead d_t keeps
        d_t + 1 chunks live at once, hence d_t + 1 sets. The set index repeats every
        sets / gcd(num_k_groups, sets) unroll iterations.

        The merged tail breaks that assumption for a tensor every partition
        reads. It runs the NGLL's unroll iteration and the NLL's back to back
        into one accumulator block, so both iterations' chunks are live at once
        and two sets alias the NLL's onto the NGLL's -- partition 0's NLL then
        overwrites tiles partitions 1..3 have not read yet. Giving such a
        tensor twice its chunk count separates them: iteration i takes sets
        [0, nkg) and i+1 takes [nkg, 2*nkg).

        Scaling with nkg rather than pinning 4 keeps the set index's period in
        unroll_iter at exactly 2 for every tensor at plr=1. A flat 4 would give the
        nkg=1 scale tensors a period of 4 and force unroll_factor to 4, which
        emits four mainloop copies to buy separation they already had at 2.

        A tensor whose slice differs per partition is reloaded by each one, so
        nobody reads its iteration-i tiles after that partition's iteration-i
        MFMAs and the extra sets would only widen a live range that already
        ended. It keeps two.
        """
        if self.config.pgr == 0:
            return 1
        # plr=0 under pgr>0 still keeps two sets.
        lookahead = (self.config.lrLookahead if tensor is None
                     else self.config.lrLookaheadFor(tensor))
        sets = max(lookahead, 1) + 1
        if not self._span_ngll_merge_enabled():
            return sets
        if tensor is not None and self._varies_across_partitions(tensor):
            return sets
        return sets * num_k_groups

    def _varies_across_partitions(self, tensor: str) -> bool:
        """Does this tensor's slice change from one partition to the next?

        Only the side being split moves: under N-blocking every partition reads
        the identical A and scale-A, and a different B and scale-B.
        """
        cfg = self.config
        return (cfg.numPartitionsM > 1 if TENSOR_SIDE[tensor] == 'A'
                else cfg.numPartitionsN > 1)

    def _create_partition_slots(self, cur: dict) -> List[SubIterKSlot]:
        """Create SubIterKSlots with MFMAs placed for one partition."""
        numK = self.config.numSubIterK
        slots = [SubIterKSlot(subIterK=k) for k in range(numK)]
        for k in range(numK):
            slots[k].mfma = MFMAPlacement(
                subIterK=k,
                tileA=MFMATileRange(k, k + 1, cur['A'][0], cur['A'][1]),
                tileB=MFMATileRange(k, k + 1, cur['B'][0], cur['B'][1]),
            )
        return slots

    def _lr_tensors(self) -> list:
        """Return list of (tensor_name, ReadGranularity) for all LR tensors."""
        cfg = self.config
        tensors = [('A', cfg.lrA), ('B', cfg.lrB)]
        if cfg.hasScale:
            tensors.append(('SA', cfg.lrSA))
            tensors.append(('SB', cfg.lrSB))
        # A direct-to-VGPR tensor is filled by its global read, so it has no LR.
        return [(t, gran) for t, gran in tensors if t not in cfg.dtvTensors]

    def _place_LRs_PLR0(self) -> List[List[SubIterKSlot]]:
        """Place MFMAs and LRs for PLR=0: no prefetching.

        Each LR loads data for its own subIterK. All LRs have mtIteration=0.
        Single partition only (enforced by config validation).
        """
        cfg = self.config
        numK = cfg.numSubIterK
        cur = self._partition_tile_range(0)
        slots = self._create_partition_slots(cur)

        for tensor, gran in self._lr_tensors():
            side_key = 'A' if tensor in ('A', 'SA') else 'B'
            ts, te = cur[side_key]
            k_gran = gran.k
            num_chunks = numK // k_gran
            # Double-buffered tensors prefetch the NEXT MT iteration's data
            # (mtIteration=1) into the alternate operand set; single-set tensors
            # read the current iteration (mtIteration=0, blocking consume).
            lr_mt = 1 if tensor in cfg.doubleBufferTensors else 0
            for chunk_idx in range(num_chunks):
                lr_k_start = chunk_idx * k_gran
                lr_k_end = lr_k_start + k_gran
                slot_k = lr_k_start
                lr = LRPlacement(
                    tensor=tensor,
                    mtIteration=lr_mt,
                    tiles=MFMATileRange(lr_k_start, lr_k_end, ts, te),
                    subIterK_slot=slot_k,
                )
                slots[slot_k].lrs.append(lr)

        self._partitions = [slots]
        return self._partitions

    def _place_LRs_for_partition(self, cur: tuple, nxt: tuple,
                                  is_last: bool,
                                  load: dict,
                                  placed: set,
                                  current_pi: int,
                                  next_pi: int,
                                  retained: set = frozenset()) -> List[SubIterKSlot]:
        """Place MFMAs and LRs for one partition.

        Each LR prefetches lrLookahead chunks ahead of its consumer.
        """
        cfg = self.config
        numK = cfg.numSubIterK
        multi_part = cfg.numPartitions > 1

        # A tensor that does not survive the trip between partitions still
        # dedups against itself, just not against what an earlier partition read.
        placed_local = set()

        slots = self._create_partition_slots(cur)
        slot_mt = {}  # slot_k → lr_mt string, for MT-homogeneity enforcement

        all_tensors = self._lr_tensors()

        # Place LRs grouped by k_gran.
        # - Non-wrapping (K-prefetch): all tensors, deduped by placed set.
        # - Wrapping (cross-partition): only tensors whose side needs loading.
        for k_gran in sorted(set(g.k for _, g in all_tensors)):
            group_all = [(t, g) for t, g in all_tensors if g.k == k_gran]
            num_chunks = numK // k_gran
            # A tensor with fewer chunks than the distance reads the same chunk
            # of the next iteration, as the single-chunk tensors always have.
            lookahead = min(cfg.lrLookahead, num_chunks)
            for chunk_idx in range(num_chunks):
                target = chunk_idx + lookahead
                next_chunk = target % num_chunks
                is_wrap = target >= num_chunks
                lr_mt = 1 if is_last and is_wrap else 0
                lr_k_start = next_chunk * k_gran
                lr_k_end = lr_k_start + k_gran
                base_slot = chunk_idx * k_gran

                # For wrapping chunks, only include tensors whose side is
                # loading so that slot assignment reflects active tensors.
                # A and B always participate (their wrapping is gated inside
                # the loop) to keep slot indices stable for their k_gran group.
                if is_wrap and multi_part:
                    group = [(t, g) for t, g in group_all
                             if t in ('A', 'B') or load['A' if t in ('A', 'SA') else 'B']]
                else:
                    group = group_all

                # Group by side (A/SA together, B/SB together) for slot assignment
                sides = [[(t, g) for t, g in group if t in ('A', 'SA')],
                         [(t, g) for t, g in group if t in ('B', 'SB')]]
                sides = [s for s in sides if s]

                for side_idx, side in enumerate(sides):
                    slot_k = base_slot + (side_idx % k_gran)
                    # Redirect LRs away from slots committed to a different MT,
                    # keeping each slot MT-homogeneous.
                    # This reduce the number of wait_gr_sync needed as all LRs 
                    # in the same subIterK wait for the same MT iterration.
                    committed = slot_mt.get(slot_k)
                    if committed is not None and committed != lr_mt:
                        slot_k = numK - 1

                    for tensor, gran in side:
                        tile_range = nxt if (is_wrap or not multi_part) else cur
                        side_key = 'A' if tensor in ('A', 'SA') else 'B'
                        ts, te = tile_range[side_key]

                        # A scale read spans k_gran sub-k-iterations, so the
                        # chunk that feeds k=2 is placed at slot 0 -- two ahead
                        # of its consumer, and ahead of the only barrier that
                        # makes the other half's LDS writes visible. That is
                        # what pins the tail's entry wait at vmcnt(0). Hold it
                        # to one sub-k-iteration of lookahead so a second
                        # wait/barrier pair has somewhere to go. Only the tail
                        # sub-scheduler asks; the mainloop keeps its placement.
                        lr_slot = slot_k
                        if (tensor in ('SA', 'SB') and multi_part and not is_wrap
                                and cfg.spanTailOverride):
                            lr_slot = min(numK - 1, max(lr_slot, lr_k_start - 1))

                        # Wrapping: use load dict. Non-wrapping: use placed set.
                        if is_wrap and multi_part:
                            if not load[side_key]:
                                continue
                        else:
                            pool = placed if tensor in retained else placed_local
                            lr_key = (tensor, lr_k_start, lr_k_end, ts, te)
                            if lr_key in pool:
                                continue
                            pool.add(lr_key)

                        lr = LRPlacement(
                            tensor=tensor,
                            mtIteration=lr_mt,
                            tiles=MFMATileRange(lr_k_start, lr_k_end, ts, te),
                            subIterK_slot=lr_slot,
                            targetPartition=(next_pi if is_wrap else current_pi),
                        )
                        slots[lr_slot].lrs.append(lr)
                        slot_mt[lr_slot] = lr_mt

        return slots

    # ── Assign VGPR tile IDs ─────────────────────────────

    def _use_free_list_vgpr_allocation(self):
        """MX scaled multi-DU: subIterK slots are sequential uid slices.

        Lifetime-based free-list reuse keeps B peak at max_groups instead of
        2*max_groups from the deterministic double-buffer formula.
        """
        cfg = self.config
        if cfg.pgr == 0 or not cfg.hasScale:
            return False
        return self._is_multi_du()

    def _is_multi_du(self) -> bool:
        """True when A/B use numUnroll > 1 (MX multi-DU data path)."""
        cfg = self.config
        return bool(cfg.numUnroll) and SchedulerConfig._data_tensors_multi_du(cfg.numUnroll)

    @pipeline_pass(Pass.VGPR_TILES)
    def assign_vgpr_tiles(self):
        """Assign physical vgprTileIds to all placements (A, B, SA, SB)."""
        if self._use_free_list_vgpr_allocation():
            self._assign_vgpr_tiles_free_list()
        else:
            self._assign_vgpr_tiles_deterministic()

    def _assign_vgpr_tiles_free_list(self):
        """Lifetime-based free-list allocator (MX multi-DU path).

        Iterated until convergence (max 8 unroll iterations).  Sets
        self.tile_peaks, self.needs_unrolling, self.unroll_factor.

        Unequal data partitions draw different numbers of registers from the free list, so
        the assignment can drift by one register per iteration and not repeat within the
        limit.  When that happens the pass is repeated with every short partition padded to
        the largest one by idle registers, which makes each iteration draw the same number.
        """
        saved = [(slot,
                  {t: list(v) for t, v in slot.mfma.vgpr_tile_maps.items()} if slot.mfma else None,
                  [list(lr.vgpr_tile_map) for lr in slot.lrs])
                 for slots in self._partitions for slot in slots]
        savedUnsupported = set(self.scaleSchemeUnserved)
        if self._assign_vgpr_tiles_free_list_pass(pad_short_partitions=False):
            return
        # the abandoned attempt's marks go with its maps
        self.scaleSchemeUnserved = savedUnsupported
        for slot, mfma_maps, lr_maps in saved:
            if slot.mfma:
                slot.mfma.vgpr_tile_maps = mfma_maps
            for lr, m in zip(slot.lrs, lr_maps):
                lr.vgpr_tile_map = m
        if not self._assign_vgpr_tiles_free_list_pass(pad_short_partitions=True):
            raise ScheduleNotConverged("assign_vgpr_tiles did not converge after 8 unroll iterations")

    def _assign_vgpr_tiles_free_list_pass(self, pad_short_partitions: bool) -> bool:
        """One attempt of the free-list allocation; False when it does not converge."""

        cfg = self.config
        numK = cfg.numSubIterK

        lr_grans = {'A': cfg.lrA, 'B': cfg.lrB}
        if cfg.hasScale:
            lr_grans['SA'] = cfg.lrSA
            lr_grans['SB'] = cfg.lrSB

        # (tensor, group of a short partition's last tile) -> idle registers allocated and
        # released together with that tile.
        pad_for = {}
        if pad_short_partitions:
            for tensor, sizes in (('A', cfg._partitionSizesM), ('B', cfg._partitionSizesN)):
                if len(set(sizes)) > 1:
                    largest, start = max(sizes), 0
                    for size in sizes:
                        if size < largest:
                            mn = lr_grans[tensor].mn
                            pad_for[(tensor, ((start + size - 1) // mn) * mn)] = largest - size
                        start += size
            if not pad_for:
                return False

        # ── Phase 1: find last MFMA read for each key ──
        last_read = {}  # key -> flat position
        for pi, slots in enumerate(self._partitions):
            for slot in slots:
                if not slot.mfma:
                    continue
                pos = pi * numK + slot.subIterK
                k = slot.subIterK
                for tensor in self.tensors:
                    side = TENSOR_SIDE[tensor]
                    tileRange = slot.mfma.tileA if side == 'A' else slot.mfma.tileB
                    gran = lr_grans[tensor]
                    for t in tileRange.tileId_list:
                        group = self._reg_tile(tensor, t)
                        k_chunk = (k // gran.k) * gran.k
                        last_read[(tensor, group, k_chunk)] = pos

        # ── Phase 2: iterate until convergence ──
        from collections import deque

        class _FreeList:
            __slots__ = ('free', 'next_id', 'active_count', 'peak')
            def __init__(self):
                self.free = deque()
                self.next_id = 0
                self.active_count = 0
                self.peak = 0
            def alloc(self):
                if self.free:
                    vid = self.free.popleft()  # FIFO for convergence
                else:
                    vid = self.next_id
                    self.next_id += 1
                self.active_count += 1
                self.peak = max(self.peak, self.active_count)
                return vid
            def release(self, vid):
                self.free.append(vid)
                self.active_count -= 1

        max_peaks = {t: 0 for t in self.tensors}
        carry_active = {}
        all_next_iters = []

        pools = {t: _FreeList() for t in self.tensors}

        for unroll_iter in range(MAX_UNROLL):
            if unroll_iter == 0:
                active = {}
            else:
                active = dict(carry_active)
                for t in self.tensors:
                    pools[t].active_count = sum(
                        1 for key in active if key[0] == t)

            next_iter = {}

            for pi, slots in enumerate(self._partitions):
                for slot in slots:
                    pos = pi * numK + slot.subIterK
                    k = slot.subIterK

                    if slot.mfma:
                        for tensor in self.tensors:
                            side = TENSOR_SIDE[tensor]
                            tileRange = slot.mfma.tileA if side == 'A' else slot.mfma.tileB
                            gran = lr_grans[tensor]
                            tile_map = {}
                            for t in tileRange.tileId_list:
                                group = self._reg_tile(tensor, t)
                                k_chunk = (k // gran.k) * gran.k
                                key = (tensor, group, k_chunk)
                                if key not in active:
                                    active[key] = pools[tensor].alloc()
                                    for j in range(pad_for.get((tensor, group), 0)):
                                        pad_key = (tensor, ('pad', group, j), k_chunk)
                                        if pad_key not in active:
                                            active[pad_key] = pools[tensor].alloc()
                                tile_map[group] = active[key]
                            if tensor in cfg.scaleGroupReadTensors and any(
                                    t - (t % SCALE_SUBTILES_PER_GROUP) not in tileRange.tileId_list for t in tileRange.tileId_list):
                                # a pair split between two MFMA blocks: its register is assigned by one of them
                                self.scaleSchemeUnserved.add(tensor)
                            slot.mfma.vgpr_tile_maps.setdefault(tensor, []).append(tile_map)

                    for lr in slot.lrs:
                        tensor = lr.tensor
                        is_wrapping = lr.mtIteration != 0
                        target = next_iter if is_wrapping else active

                        gran = lr_grans[tensor]
                        tile_map = {}
                        seen_keys = set()
                        for t in lr.tiles.tileId_list:
                            group = self._reg_tile(tensor, t)
                            if group != t and tensor in cfg.scaleGroupReadTensors:
                                # the odd tile of a pair: its dword is the one the even tile's read fetches
                                continue
                            for lk in lr.tiles.subIterK_list:
                                k_chunk = (lk // gran.k) * gran.k
                                key = (tensor, group, k_chunk)
                                if key in seen_keys:
                                    continue
                                seen_keys.add(key)
                                if key in target:
                                    pools[tensor].release(target[key])
                                vid = pools[tensor].alloc()
                                target[key] = vid
                                tile_map[group] = vid
                                for j in range(pad_for.get((tensor, group), 0)):
                                    pad_key = (tensor, ('pad', group, j), k_chunk)
                                    if pad_key in target:
                                        pools[tensor].release(target[pad_key])
                                    target[pad_key] = pools[tensor].alloc()
                        lr.vgpr_tile_map.append(tile_map)

                    to_release = []
                    for key, lr_pos in last_read.items():
                        if lr_pos == pos and key in active:
                            to_release.append(key)
                            for j in range(pad_for.get((key[0], key[1]), 0)):
                                pad_key = (key[0], ('pad', key[1], j), key[2])
                                if pad_key in active:
                                    to_release.append(pad_key)
                    for key in to_release:
                        pools[key[0]].release(active[key])
                        del active[key]

            for t in self.tensors:
                max_peaks[t] = max(max_peaks[t], pools[t].peak)

            converged = False
            for prev_ni in all_next_iters:
                if next_iter == prev_ni:
                    for pi2, slots2 in enumerate(self._partitions):
                        for slot2 in slots2:
                            if slot2.mfma:
                                for tensor in self.tensors:
                                    if tensor in slot2.mfma.vgpr_tile_maps:
                                        slot2.mfma.vgpr_tile_maps[tensor].pop()
                            for lr2 in slot2.lrs:
                                lr2.vgpr_tile_map.pop()
                    converged = True
                    break
            if converged:
                break

            all_next_iters.append(next_iter)
            carry_active = next_iter
        else:
            return False

        self.unroll_factor = unroll_iter
        self.needs_unrolling = self.unroll_factor > 1
        self.tile_peaks = max_peaks
        self.compact_b_overlay = True
        return True


    def _assign_vgpr_tiles_deterministic(self):
        """Deterministic double-buffer allocator with partition-aware positions."""

        cfg = self.config
        numK = cfg.numSubIterK
        numP = cfg.numPartitions

        lr_grans = {'A': cfg.lrA, 'B': cfg.lrB}
        if cfg.hasScale:
            lr_grans['SA'] = cfg.lrSA
            lr_grans['SB'] = cfg.lrSB

        part_ranges = [self._partition_tile_range(pi) for pi in range(numP)]

        # Global positions give every partition its own set of tiles; local
        # positions share one set. A tensor with a single k chunk indexes its
        # set by unroll_iter alone, so nothing within an iteration separates
        # two partitions and it must go global -- and the verdict is normally
        # taken kernel-wide as soon as any tensor needs it.
        #
        # The merge doubles the set count, so it cannot afford that blanket;
        # each tensor answers for itself instead, which leaves B local. B then
        # needs the separation back some other way, because the partitions read
        # different N slices and one shared set lets the next partition's
        # prefetch land on the slice the current one is still multiplying.
        # Alternating by partition parity below supplies it, at two partitions'
        # worth of registers rather than all four.
        # Both questions below turn on the same fact: whether a tensor's slice
        # actually changes from one partition to the next. Only the side being
        # split does -- under N-blocking every partition reads the identical A
        # and scale-A, so keeping a copy per partition buys nothing.
        varies = {t: self._varies_across_partitions(t) for t in self.tensors}

        any_single_k_chunk = any(
            numK // lr_grans[t].k == 1 for t in self.tensors)
        if self._span_ngll_merge_enabled():
            use_global_pos = {t: varies[t] and numK // lr_grans[t].k == 1
                              for t in self.tensors}
        else:
            use_global_pos = {t: (numP > 1) and any_single_k_chunk
                              for t in self.tensors}

        # Partition-directed PLR forces per-partition LOCAL vgpr positions even
        # for the single-k-chunk case. Partitions then REUSE operand registers
        # (peak = one partition's footprint) instead of each getting distinct
        # positions. This is the register-saving path; correctness relies on
        # partition liveness not overlapping (WAR deps may be needed).
        forced_local_pos = False
        if cfg.prefetchNextPartition and any(use_global_pos.values()):
            forced_local_pos = True
            use_global_pos = {t: False for t in self.tensors}

        # Dual-period scales are read once per 256-K epoch (partition 0) and
        # reused by every partition and both K phases, so each scale group must
        # hold a DISTINCT VGPR position across the whole free dim (the six-read
        # set: 4 A + 2 B), independent of the data operands' partition-local
        # register reuse.  Give SA/SB global positions even when A/B are local.
        if cfg.dualPeriodScale:
            for t in ('SA', 'SB'):
                if t in use_global_pos:
                    use_global_pos[t] = True

        # A tensor that varies but separates itself by k chunk takes the
        # cheaper alternation instead of a full copy per partition.
        parity_double_buffer = {
            t: self._span_ngll_merge_enabled() and varies[t]
               and not use_global_pos[t]
            for t in self.tensors}

        group_to_pos = {t: {} for t in self.tensors}
        max_groups = {t: 0 for t in self.tensors}

        for pi in range(numP):
            for tensor in self.tensors:
                side = TENSOR_SIDE[tensor]
                start, end = part_ranges[pi][side]
                groups = sorted(set(self._reg_tile(tensor, t) for t in range(start, end)))
                if use_global_pos[tensor]:
                    for g in groups:
                        if g not in group_to_pos[tensor]:
                            group_to_pos[tensor][g] = max_groups[tensor]
                            max_groups[tensor] += 1
                else:
                    phase = ((pi % 2) * len(groups)
                             if parity_double_buffer[tensor] else 0)
                    local_pos = 0
                    for g in groups:
                        if g not in group_to_pos[tensor]:
                            group_to_pos[tensor][g] = local_pos + phase
                        local_pos += 1
                    max_groups[tensor] = max(max_groups[tensor],
                                             local_pos + phase)

        num_k_groups = {}
        for tensor in self.tensors:
            num_k_groups[tensor] = numK // lr_grans[tensor].k

        # Per-tensor operand-set count: a double-buffered tensor always gets 2
        # sets; otherwise plr drives it (plr=0 -> 1 set, plr=1 -> 2 sets).
        num_sets_for = {t: cfg._num_operand_sets(t) for t in self.tensors}
        plr0 = cfg.plr == 0

        # Multi-set tensors need loop unrolling until their operand set
        # assignment repeats across iterations.
        unroll_factor = self._unroll_for_sets(num_sets_for, num_k_groups)
        padded_sets = self._dtv_closing_sets(num_sets_for, num_k_groups) if unroll_factor > MAX_UNROLL else {}
        if padded_sets:
            num_sets_for.update(padded_sets)
            unroll_factor = self._unroll_for_sets(num_sets_for, num_k_groups)

        if self._span_ngll_merge_enabled():
            # A merging tensor holds sets [0, nkg) for one unroll iteration and
            # [nkg, 2*nkg) for the next, so the assignment only closes after two
            # iterations. Emitting one would leave the second half unwritten and
            # hand the NLL the NGLL's tiles again.
            unroll_factor = max(unroll_factor, 2)
        pgr0 = cfg.pgr == 0
        if pgr0:
            unroll_factor = 1
        if unroll_factor > MAX_UNROLL:
            raise UnschedulableKernelError(
                f"main loop needs {unroll_factor} copies, above the limit of {MAX_UNROLL} "
                f"(MFMA tiles {cfg.numMFMATilesM}x{cfg.numMFMATilesN}, pgr {cfg.pgr}, "
                f"plr {cfg.plr}, numSubIterK {numK})")

        # Partition-directed PLR keeps the operand-set count it was designed
        # against: 2 for the double-buffered data tensors, 1 for the
        # epoch-granular scales.  Every other kernel takes the span-merge-aware
        # count, which is what it had before this path existed.
        num_sets = {t: (num_sets_for[t] if cfg.prefetchNextPartition
                        else self._lr_tile_set_count(num_k_groups[t], t))
                    for t in self.tensors}
        # The load for iteration i + pgr lands while iteration i still reads its own
        # registers, so a direct-to-VGPR tensor holds one set per K chunk for each of
        # the pgr + 1 iterations in flight.  The unroll factor above already closes
        # that period: (pgr + 1) * nkg sets repeat every pgr + 1 iterations.
        for t in (*cfg.dtvTensors, *padded_sets):
            num_sets[t] = num_sets_for[t]

        # When partitions share LOCAL vgpr positions (B2 register-saving path),
        # color each tensor by its own partition-grid coordinate.  A follows
        # piM, B follows piN, so partitions sharing an operand range also share
        # its physical VGPR set.  This supports both one-dimensional splits and
        # a 2x2 traversal without inferring the consumer from tile ranges.
        # Scoped strictly to the forced_local_pos flip above: the natural
        # use_global_pos=False case (e.g. MXFP4 numSubIterK>=2) must keep the
        # original set formula untouched.
        partition_sets = forced_local_pos and (numP > 1)
        tensor_is_partitioned = {}
        for _t in self.tensors:
            _side = TENSOR_SIDE[_t]
            _ranges = set(tuple(part_ranges[_pi][_side]) for _pi in range(numP))
            tensor_is_partitioned[_t] = len(_ranges) > 1

        def _tile_set_idx(tensor, unroll_iter, k_chunk, gran, pi=0):
            # Single-set tensors always map to set 0 (no double buffer).
            if pgr0 or num_sets[tensor] == 1:
                return 0
            nkg = num_k_groups[tensor]
            part = 0
            mt = unroll_iter
            if partition_sets:
                piM, piN = cfg.partition_coords(pi)
                if tensor_is_partitioned[tensor]:
                    part = piM if TENSOR_SIDE[tensor] == 'A' else piN
                    mt = 0
            return (mt * nkg + k_chunk // gran.k + part) % num_sets[tensor]


        def _tile_id(tensor, set_idx, pos):
            return set_idx * max_groups[tensor] + pos

        # Where a direct-to-VGPR load puts each tile.  The GRs are placed after this
        # pass, so the tiles are keyed by the DepthU the load is for.
        self._dtv_operand_tiles = {}
        for tensor in cfg.dtvTensors:
            gran = lr_grans[tensor]
            for mt in range(unroll_factor + cfg.pgr):
                for k in range(0, numK, gran.k):
                    set_idx = _tile_set_idx(tensor, mt, k, gran)
                    self._dtv_operand_tiles[(tensor, mt, k)] = {
                        group: _tile_id(tensor, set_idx, pos)
                        for group, pos in group_to_pos[tensor].items()}

        for unroll_iter in range(unroll_factor):
            for pi, slots in enumerate(self._partitions):
                for slot in slots:
                    k = slot.subIterK

                    if slot.mfma:
                        for tensor in self.tensors:
                            gran = lr_grans[tensor]
                            set_idx = _tile_set_idx(tensor, unroll_iter, k, gran, pi)
                            side = TENSOR_SIDE[tensor]
                            tileRange = (slot.mfma.tileA if side == 'A'
                                         else slot.mfma.tileB)
                            tile_map = {}
                            for t in tileRange.tileId_list:
                                group = self._reg_tile(tensor, t)
                                pos = group_to_pos[tensor][group]
                                tile_map[group] = _tile_id(tensor, set_idx, pos)
                            if tensor in cfg.scaleGroupReadTensors and not use_global_pos[tensor] and any(
                                    t - (t % SCALE_SUBTILES_PER_GROUP) not in tileRange.tileId_list for t in tileRange.tileId_list):
                                # A group-read tile uses the register of its
                                # pair's even tile.  A partition boundary can
                                # put that tile outside this MFMA's own range,
                                # where partition-local positions do not reach.
                                self.scaleSchemeUnserved.add(tensor)
                            slot.mfma.vgpr_tile_maps.setdefault(
                                tensor, []).append(tile_map)

                    for lr in slot.lrs:
                        tensor = lr.tensor
                        gran = lr_grans[tensor]
                        target_mt = unroll_iter + lr.mtIteration
                        target_k = lr.tiles.subIterK_start
                        set_idx = _tile_set_idx(tensor, target_mt, target_k, gran,
                                                lr.targetPartition)

                        tile_map = {}
                        for t in lr.tiles.tileId_list:
                            group = self._reg_tile(tensor, t)
                            if group in tile_map:
                                continue
                            pos = group_to_pos[tensor][group]
                            tile_map[group] = _tile_id(tensor, set_idx, pos)
                        lr.vgpr_tile_map.append(tile_map)

        self.tile_peaks = {t: (1 if pgr0 else num_sets[t]) * max_groups[t]
                           for t in self.tensors}
        # The tiles of one operand set, the stride of a tile id (_tile_id) and of the tail's own sets.
        self._dtvTilesPerSet = {t: max_groups[t] for t in cfg.dtvTensors}
        self.compact_b_overlay = False
        self.unroll_factor = unroll_factor
        self.needs_unrolling = unroll_factor > 1


    @staticmethod
    def _unroll_for_sets(num_sets, num_k_groups) -> int:
        """Loop copies until every tensor's operand set assignment repeats."""
        unroll_factor = 1
        for tensor, sets in num_sets.items():
            unroll_factor = math.lcm(unroll_factor, sets // math.gcd(num_k_groups[tensor], sets))
        return unroll_factor

    def _dtv_closing_sets(self, num_sets, num_k_groups) -> dict:
        """Larger operand rings for the tensors beside a direct-to-VGPR one when theirs would need too many loop copies.

        A repeats every pgr + 1 DepthUs (pgr + 2 with the spare set; a late ring of R sets every R / gcd(nkg, R)),
        so a ring that divides the chunks of those DepthUs adds no copies of its own, where one that does not
        (3 sets over 4 chunks) multiplies them.  The ring grows to the next size that divides them, paid only when
        the plain ring would take the kernel past the unroll bound.  Returns {} when that does not bring the loop
        within it.
        """
        cfg = self.config
        if not cfg.dtvTensors:
            return {}
        padded = {}
        dtvPeriod = math.lcm(*(num_sets[t] // math.gcd(num_k_groups[t], num_sets[t]) for t in cfg.dtvTensors))
        for tensor, sets in num_sets.items():
            if tensor in cfg.dtvTensors or tensor in cfg.doubleBufferTensors:
                continue
            period = num_k_groups[tensor] * dtvPeriod
            if period % sets == 0:
                continue
            padded[tensor] = next(n for n in range(sets + 1, period + 1) if period % n == 0)
        if self._unroll_for_sets({**num_sets, **padded}, num_k_groups) > MAX_UNROLL:
            return {}
        return padded

    # ── Place GRs ─────────────────────────────────────────

    def _build_gr_list(self, part_ranges, offsetMT, offsetPartition, unrollId=0):
        """Phase 1: Build ordered GR list from placed MFMAs.

        For each partition × subIterK, derive target partition/MT from
        the MFMA and offsets. Add GRs (A, B, SA, SB) with tile and K
        ranges snapped to GR granularity. Dedup within same MT level,
        then remove n+1 entries that also appear at n+2 (cross-MT dedup).
        
        For each subIterK, we apply offsetMT on MT and offsetPartition on partition.

        Returns list of (tensor, mt_str, tile_start, tile_end,
                         k_start, k_end, gr_gran).
        """
        cfg = self.config
        numP = cfg.numPartitions

        seen = set()
        gr_list = []

        for pi in range(numP):
            partition_slots = self._partitions[pi]

            target_pi = (pi + offsetPartition) % numP
            wraps = (pi + offsetPartition) // numP
            ring_mt_val = offsetMT + wraps

            target_range = part_ranges[target_pi]

            for slot in partition_slots:
                k = slot.mfma.subIterK

                items = [('A', target_range['A'], cfg.grA),
                         ('B', target_range['B'], cfg.grB)]
                if cfg.hasScale:
                    items.append(('SA', target_range['A'], cfg.grSA))
                    items.append(('SB', target_range['B'], cfg.grSB))

                for tensor, (t_start, t_end), gr_gran in items:
                    mt_val = (self.config.pgr
                              if self.config.uniformPgrEpoch
                              and tensor in ('A', 'B')
                              else ring_mt_val)
                    def _valid_k_for_unroll(k, uid):
                        nu = cfg.numUnroll.get(tensor, 1)
                        if uid >= nu:
                            return False
                        if nu > 1:
                            return k < gr_gran.k
                        return k + uid * gr_gran.k < cfg.numSubIterK

                    if not _valid_k_for_unroll(k, unrollId):
                        continue
                    k_shifted = k + unrollId * gr_gran.k
                    tr = gr_gran.tile_range(k_shifted, t_start, t_end)

                    key = (tensor, mt_val, tr.tileId_start, tr.tileId_end,
                           tr.subIterK_start, tr.subIterK_end)
                    if key in seen:
                        continue
                    seen.add(key)
                    gr_list.append((tensor, mt_val, tr.tileId_start,
                                    tr.tileId_end, tr.subIterK_start,
                                    tr.subIterK_end, gr_gran))

        # Cross-MT dedup: if a tile/k range appears at both n+1 and n+2,
        # the n+1 load is redundant — the previous iteration's n+2 already
        # wrote the same data into LDS.  Remove the n+1 duplicate.
        base_mt = offsetMT
        n2_keys = {(t, ts, te, ks, ke)
                   for t, mt, ts, te, ks, ke, _ in gr_list
                   if mt != base_mt}
        gr_list = [entry for entry in gr_list
                   if entry[1] != base_mt or
                   (entry[0], entry[2], entry[3], entry[4], entry[5])
                   not in n2_keys]

        if cfg.uniformPgrEpoch:
            # A complete epoch is not a partition-ring stream.  Canonicalize
            # it so each tensor's tile-zero placement (and therefore GRInc)
            # precedes every later tile for that tensor.
            gr_list.sort(key=lambda entry: (
                self._TENSOR_ORDER[entry[0]],
                entry[1],
                entry[4],
                entry[2]))

        return gr_list

    def _build_gr_slot_bounds(self):
        """Build lower and upper slot bounds for GR placement.

        lower: tensor -> [(flat, t_start, t_end, k_start, k_end)] for LR(mt=0).
               GR(mt=2) writes the same LDS buffer as MT n, so it can't be
               placed at/before a flat slot where a later LR(mt=0) in *any*
               partition reads an overlapping tile/k-range (LDS conflict).
               Collisions span partitions: an LR(n) read for tensor B may sit
               in partition pi+1 while the GR(n+2) overwrite is emitted in
               partition pi, so the check must be in flat execution order.
        upper: (tensor, mt) -> first flat slot index with LR(tensor, mt).
               GR(tensor, mt) must be placed strictly before this slot.
        """
        numK = self.config.numSubIterK
        lower = {}
        upper = {}
        for pi, partition_slots in enumerate(self._partitions):
            for slot in partition_slots:
                flat = pi * numK + slot.subIterK
                for lr in slot.lrs:
                    if lr.mtIteration == 0:
                        lower.setdefault(lr.tensor, []).append(
                            (flat,
                             lr.tiles.tileId_start,
                             lr.tiles.tileId_end,
                             lr.tiles.subIterK_start,
                             lr.tiles.subIterK_end))
                    key = (lr.tensor, lr.mtIteration)
                    if key not in upper or flat < upper[key]:
                        upper[key] = flat
        return lower, upper

    def _has_lr_conflict(self, lr_lower, tensor, mt_val, flat,
                         gr_t_start, gr_t_end, gr_k_start, gr_k_end):
        """Return True if placing GR(mt_val) at flat slot conflicts.

        GR(MT n+B) writes the same LDS buffer as MT n for B LDS buffers, so it
        conflicts if a later LR(MT n) — in flat execution order across all
        partitions — still reads an overlapping tile/subIterK range from that
        buffer.
        """
        if mt_val != self.config.ldsBuffers:
            return False
        for lr_flat, lr_ts, lr_te, lr_ks, lr_ke in lr_lower.get(tensor, []):
            if (lr_flat > flat and
                    gr_t_start < lr_te and lr_ts < gr_t_end and
                    gr_k_start < lr_ke and lr_ks < gr_k_end):
                return True
        return False

    def _distribute_grs(self, gr_list, gr_slot_bounds, unrollId=0,
                        slot_start=0, slot_end=None, allowed_slots=None):
        """Phase 2: Distribute GR atoms across partition × subIterK slots.

        Explodes GR entries into atomic loads, distributes them into flat
        buckets respecting LDS conflict constraints and load balance,
        then remerges consecutive atoms and places them into partitions.

        slot_start/slot_end restrict distribution to [slot_start, slot_end)
        in the flat partition×subIterK index space.  Used by place_GRs to
        confine each unrollId to its own slot range in multi-DU configs.

        allowed_slots, when set, restricts placement to an explicit list of
        flat slot indices (e.g. all subIterK=1 slots for scale prefetch).
        A single allowed slot still runs the normal weighted distribution
        across the full [slot_start, slot_end) range, remerges per virtual
        slot, then places all resulting GRs into that one slot (multi-DU
        uid>0 under PGR=1).
        """
        cfg = self.config
        numK = cfg.numSubIterK
        numP = cfg.numPartitions
        numSlots = numP * numK
        if slot_end is None:
            slot_end = numSlots
        collapse_slot = None
        if allowed_slots is None:
            slots = list(range(slot_start, slot_end))
        else:
            slots = sorted(allowed_slots)
            if len(slots) == 1:
                collapse_slot = slots[0]
        if not slots:
            return
        dist_slots = (list(range(slot_start, slot_end))
                      if collapse_slot is not None else slots)
        lower, upper = gr_slot_bounds

        # 2a. Explode GR entries into atomic loads (1 load each)
        atoms = []
        for tensor, mt_val, t_start, t_end, k_start, k_end, gr_gran in gr_list:
            mn = gr_gran.mn
            last = max(dist_slots[0], min(upper.get((tensor, mt_val), numSlots) - 1,
                                          dist_slots[-1]))
            for pos in range(t_start, t_end, mn):
                atoms.append((tensor, mt_val, pos, pos + mn, k_start, k_end, last))

        # 2b. Place atoms across dist_slots weighted by partition MFMA
        #     count.  Each partition's slots get a share proportional to its
        #     MFMAs, so larger partitions receive more GR loads.
        nAtoms = len(atoms)
        buckets = [[] for _ in range(numSlots)]

        mfma_per_partition = []
        for pi in range(numP):
            piM, piN = cfg.partition_coords(pi)
            mfma_per_partition.append(cfg.partitionSizesM[piM] * cfg.partitionSizesN[piN])

        weight_prefix = [0]
        for s in dist_slots:
            weight_prefix.append(weight_prefix[-1] + mfma_per_partition[s // numK])
        total_weight = weight_prefix[-1]
        slot_boundaries = [p * nAtoms for p in weight_prefix[1:]]

        for i, (tensor, mt_val, ts, te, ks, ke, last) in enumerate(atoms):
            if cfg.grPlacement == GRPlacementStrategy.BUNCHED:
                # TDM: pin every GR atom to partition 0, subIterK 0.
                rel = 0
            else:
                rel = min(bisect_left(slot_boundaries, i * total_weight + 1),
                          len(dist_slots) - 1) if nAtoms else 0
            slot = dist_slots[rel]
            slot = min(slot, last)
            slot_idx = rel
            while (slot < last and
                   self._has_lr_conflict(lower, tensor, mt_val,
                                         slot, ts, te, ks, ke)):
                slot_idx += 1
                if slot_idx >= len(dist_slots):
                    break
                slot = dist_slots[slot_idx]
            if slot_idx >= len(dist_slots):
                slot = min(last, dist_slots[-1])
            dest = collapse_slot if collapse_slot is not None else slot
            entry = ((slot, tensor, mt_val, ts, te, ks, ke)
                     if collapse_slot is not None
                     else (tensor, mt_val, ts, te, ks, ke))
            buckets[dest].append(entry)

        # 2c. Remerge consecutive atoms and place into partitions
        for flat, bucket in enumerate(buckets):
            if not bucket:
                continue
            pi = flat // numK
            si = flat % numK
            target_slot = self._partitions[pi][si]
            uid = unrollId
            gr_list_for_uid = target_slot.grs_by_unroll.setdefault(uid, [])
            atom_groups = [bucket]
            if collapse_slot is not None:
                by_virtual = {}
                for virtual_slot, tensor, mt_val, ts, te, ks, ke in bucket:
                    by_virtual.setdefault(virtual_slot, []).append(
                        (tensor, mt_val, ts, te, ks, ke))
                atom_groups = [by_virtual[v] for v in sorted(by_virtual)]
            for group_idx, group in enumerate(atom_groups):
                for atom_idx, atom in enumerate(group):
                    tensor, mt_val, ts, te, ks, ke = atom
                    can_merge = (gr_list_for_uid and
                                 not (collapse_slot is not None
                                      and group_idx > 0 and atom_idx == 0))
                    if can_merge:
                        prev = gr_list_for_uid[-1]
                        if (prev.tensor == tensor and
                                prev.mtIteration == mt_val and
                                prev.tiles.subIterK_start == ks and
                                prev.tiles.subIterK_end == ke and
                                prev.tiles.tileId_end == ts):
                            prev.tiles = MFMATileRange(ks, ke, prev.tiles.tileId_start, te)
                            continue
                    gr_list_for_uid.append(GRPlacement(
                        tensor=tensor, mtIteration=mt_val,
                        tiles=MFMATileRange(ks, ke, ts, te),
                        subIterK_slot=si,
                        partition=pi,
                        unrollId=uid))

    def _distribute_grs_half_disjoint(self, gr_list, unrollId=0):
        """Place each GR atom in its planned half.

        Scale atoms lead the second half: they overwrite the scale buffer
        the first half reads.  A half's atoms then spread over its
        partitions by MFMA count, in buffer loads, keeping the epoch's
        tensor and tile order.  Consecutive atoms in one partition remerge.
        """
        cfg = self.config
        numP = cfg.numPartitions
        half = numP // 2
        mfmas = []
        for pi in range(numP):
            piM, piN = cfg.partition_coords(pi)
            mfmas.append(cfg.partitionSizesM[piM] * cfg.partitionSizesN[piN])

        streams = {0: [], 1: []}
        for tensor, mt_val, t_start, t_end, k_start, k_end, gr_gran in gr_list:
            for pos in range(t_start, t_end, gr_gran.mn):
                atom = (tensor, mt_val, pos, pos + gr_gran.mn, k_start, k_end)
                if tensor in ('SA', 'SB'):
                    streams[1].insert(
                        sum(a[0] in ('SA', 'SB') for a in streams[1]), atom)
                else:
                    streams[self._halfLoadHalf[(tensor, pos)]].append(atom)

        for h, parts in ((0, range(half)), (1, range(half, numP))):
            atoms = streams[h]
            weights = [max(1, int(cfg.grLoadsPerAtom.get(a[0], 1)))
                       for a in atoms]
            totalLoads = sum(weights)
            totalMfmas = sum(mfmas[pi] for pi in parts)
            bounds = []
            acc = 0
            for pi in parts:
                acc += mfmas[pi]
                bounds.append(acc)
            issued = 0
            for atom, weight in zip(atoms, weights):
                center = (2 * issued + weight) * totalMfmas
                rel = next(i for i, b in enumerate(bounds)
                           if center < 2 * b * totalLoads or i == len(bounds) - 1)
                issued += weight
                pi = parts[rel]
                tensor, mt_val, ts, te, ks, ke = atom
                grs = self._partitions[pi][0].grs_by_unroll.setdefault(unrollId, [])
                prev = grs[-1] if grs else None
                if (prev is not None and prev.tensor == tensor
                        and prev.mtIteration == mt_val
                        and prev.tiles.subIterK_start == ks
                        and prev.tiles.subIterK_end == ke
                        and prev.tiles.tileId_end == ts):
                    prev.tiles = MFMATileRange(ks, ke, prev.tiles.tileId_start, te)
                    continue
                grs.append(GRPlacement(
                    tensor=tensor, mtIteration=mt_val,
                    tiles=MFMATileRange(ks, ke, ts, te),
                    subIterK_slot=0, partition=pi, unrollId=unrollId))

    @pipeline_pass(Pass.GR)
    def place_GRs(self) -> PartitionSchedule:
        """Place Global Reads by iterating MFMAs across partitions.

        Phase 1: Build ordered GR list from partition traversal respecting gr granularities.
        Phase 2: Distribute evenly GR atoms across all (partition, subIterK) slots. GR atoms being the smallest load granularity for a specific tensor.

        This should give a sheduling respecting the following rules:
         - GR are in the order we expect them from the LR pov
         - we respect the GR granularities (can change the above rule a bit)
         - Overall loads are spread accross all subIterKs of all partitions.

        """

        part_ranges = [self._partition_tile_range(pi)
                       for pi in range(self.config.numPartitions)]

        pgr = self.config.pgr
        offsetMT = 0 if pgr == 0 else 1

        maxUnroll = max(self.config.numUnroll.values())
        gr_slot_bounds = self._build_gr_slot_bounds()
        numK = self.config.numSubIterK
        last_uid_slot = None
        if maxUnroll > 1 and pgr == 1:
            # Multi-DU shares one SRD: all uid=0 GRs must finish (and
            # GRInc(uid=0) fire) before any uid>0 GR.  Place uid>0 only in
            # the last subIterK slot of the last partition so _gr_sort_key and
            # group_lr_gr chain them after GRInc(uid=0); that slot has an MFMA
            # so the instruction scheduler can interleave uid>0 GRs with compute.
            last_pi = len(self._partitions) - 1
            last_si = len(self._partitions[last_pi]) - 1
            last_uid_slot = last_pi * numK + last_si

        for uid in range(maxUnroll):
            gr_list = self._build_gr_list(part_ranges, offsetMT,
                                          self.config.offsetPartition, unrollId=uid)
            if uid > 0 and last_uid_slot is not None:
                self._distribute_grs(gr_list, gr_slot_bounds, unrollId=uid,
                                      allowed_slots=[last_uid_slot])
            elif self.halfDisjoint:
                self._distribute_grs_half_disjoint(gr_list, unrollId=uid)
            else:
                self._distribute_grs(gr_list, gr_slot_bounds, unrollId=uid)

        if self.config.dtvRing:
            self._place_dtv_ring_grs()
        if self.config.dtvTensors:
            for slots in self._partitions:
                for slot in slots:
                    for gr in slot.grs:
                        if gr.tensor in self.config.dtvTensors:
                            gr.vgpr_tile_map = self._dtv_load_tile_maps(
                                gr.tensor, gr.mtIteration, gr.tiles)
            self._check_dtv_loads_avoid_live_operands()

        return self._partitions[0]

    def _dtv_ring_loads(self) -> List[DtvRingLoad]:
        """The late ring's loads (_dtv_ring_slot_plan) for this schedule's MFMA slots."""
        slots = self._partitions[0]
        assert all(slot.subIterK == k for k, slot in enumerate(slots)), "the late ring needs one slot per window"
        mfma = slots[0].mfma
        return _dtv_ring_slot_plan(self.config.dtvRing, len(slots), len(mfma.tileA.tileId_list),
                                   len(mfma.tileB.tileId_list))

    def _make_dtv_ring_placement(self, tensor: str, load: DtvRingLoad, mt: int, slot: int) -> GRPlacement:
        base = self._partitions[0][load.window].mfma.tileA.tileId_start
        return GRPlacement(tensor=tensor, mtIteration=mt,
                           tiles=MFMATileRange(load.window, load.window + 1,
                                               base + load.tile_start, base + load.tile_end),
                           subIterK_slot=slot)

    def _place_dtv_ring_grs(self):
        """Swap the loads the distribution spread for the direct-to-VGPR tensor for the late ring's.

        The distribution ran for every tensor, so the other tensors' slots are what a plain rotation
        gives them.
        """
        slots = self._partitions[0]
        for tensor in self.config.dtvTensors:
            for slot in slots:
                for grs in slot.grs_by_unroll.values():
                    grs[:] = [gr for gr in grs if gr.tensor != tensor]
            for load in self._dtv_ring_loads():
                slots[load.slot].grs_by_unroll.setdefault(0, []).append(
                    self._make_dtv_ring_placement(tensor, load, load.mt, load.slot))
        for slot in slots:
            for grs in slot.grs_by_unroll.values():
                grs.sort(key=self._gr_sort_key)

    def _dtv_load_tile_maps(self, tensor: str, mt_iteration: int,
                            tiles: MFMATileRange) -> List[dict]:
        """Destination tiles of a direct-to-VGPR load, one map per unroll iteration."""
        tile_maps = []
        for unroll_iter in range(self.unroll_factor):
            operand = self._dtv_operand_tiles[
                (tensor, unroll_iter + mt_iteration, tiles.subIterK_start)]
            tile_maps.append({t: operand[t] for t in tiles.tileId_list})
        return tile_maps

    def _check_dtv_loads_avoid_live_operands(self):
        """A direct-to-VGPR load must not land on registers an earlier MFMA still reads.

        The load is a plain VMEM write into MFMA source registers, so the register
        assignment alone keeps it off the operands being read and off those a load
        still in flight is filling:

        - a body's MFMAs read exactly the tiles of the DepthU they consume and its
          own loads write none of them;
        - any pgr + 1 consecutive DepthUs use pairwise disjoint tiles;
        - the assignment repeats every unroll_factor DepthUs, so the unrolled copies
          close into a loop;
        - every load is pgr DepthUs ahead of the MFMAs that read it.

        On top of that, DTV_MIN_MFMA_GAP MFMAs must issue between the last read of a
        register and the load that reuses it, around the loop back edge too.
        """
        distance = self.config.pgr
        uf = self.unroll_factor
        for tensor in self.config.dtvTensors:
            if self.config.dtvRing:
                slots = [slot for partition in self._partitions for slot in partition]
                self._check_dtv_ring_tiles(tensor, slots)
                self._check_dtv_mfma_gap(tensor, slots)
                continue
            ks = sorted(k for (t, mt, k) in self._dtv_operand_tiles if t == tensor and mt == 0)
            du_tiles = [[tid for k in ks for tid in self._dtv_operand_tiles[(tensor, mt, k)].values()]
                        for mt in range(uf + distance)]
            for mt in range(distance):
                assert set(du_tiles[mt]) == set(du_tiles[mt + uf]), \
                    f"direct-to-vgpr {tensor} tiles of DepthU {mt} and {mt + uf} differ, " \
                    f"the assignment is not periodic with the unroll factor {uf}"
            for first in range(uf):
                window = [tid for tiles in du_tiles[first:first + distance + 1] for tid in tiles]
                assert len(window) == len(set(window)), \
                    f"direct-to-vgpr {tensor} DepthUs {first}..{first + distance} share operand tiles"

            slots = [slot for partition in self._partitions for slot in partition]
            grs = [gr for slot in slots for gr in slot.grs if gr.tensor == tensor]
            assert all(gr.mtIteration == distance for gr in grs), \
                f"direct-to-vgpr {tensor} loads are not {distance} DepthUs ahead"
            for unroll_iter in range(uf):
                read = {tid for slot in slots
                        for tid in slot.mfma.vgpr_tile_maps[tensor][unroll_iter].values()}
                written = {tid for gr in grs for tid in gr.vgpr_tile_map[unroll_iter].values()}
                assert read <= set(du_tiles[unroll_iter]), \
                    f"direct-to-vgpr {tensor} MFMAs of body {unroll_iter} read tiles " \
                    f"outside DepthU {unroll_iter}'s set"
                assert not read & written, \
                    f"direct-to-vgpr {tensor} loads of body {unroll_iter} overwrite " \
                    f"operand tiles {sorted(read & written)} that the body still reads"
            self._check_dtv_mfma_gap(tensor, slots)

    def _check_dtv_ring_tiles(self, tensor: str, slots: List[SubIterKSlot]):
        """The late ring's version of the live operand check (_check_dtv_loads_avoid_live_operands).

        - any ring consecutive windows, across the DepthU boundary too, use pairwise disjoint tiles, and the
          assignment repeats every unroll_factor DepthUs;
        - every load is 1 to ring - 1 windows ahead of the window that reads it, so it issues after the previous
          reader of its set started and before its own reader does;
        - a body's MFMAs read exactly the tiles of their window, and no load issued before one of them writes those
          tiles unless it is the load of that very window or of a window before it;
        - every cell (tile, window) of a DepthU is loaded once per body.
        The DTV_MIN_MFMA_GAP between the previous reader and the load is _check_dtv_mfma_gap's.
        """
        ring, uf, nkg = self.config.dtvRing, self.unroll_factor, len(slots)
        for (t, depthU, k), tiles in self._dtv_operand_tiles.items():
            if t == tensor and depthU >= uf:
                assert tiles == self._dtv_operand_tiles[(tensor, depthU - uf, k)], \
                    f"direct-to-vgpr {tensor} tiles of DepthU {depthU} and {depthU - uf} differ, " \
                    f"the assignment is not periodic with the unroll factor {uf}"
        window_tiles = [set(self._dtv_operand_tiles[(tensor, (w // nkg) % uf, w % nkg)].values())
                        for w in range(uf * nkg + ring)]
        for first in range(uf * nkg):
            held = [tid for tiles in window_tiles[first:first + ring] for tid in tiles]
            assert len(held) == len(set(held)), \
                f"direct-to-vgpr {tensor} windows {first}..{first + ring - 1} share operand tiles"

        grs = [gr for slot in slots for gr in slot.grs if gr.tensor == tensor]
        loaded = []
        for gr in grs:
            for window in range(gr.tiles.subIterK_start, gr.tiles.subIterK_end):
                lead = gr.mtIteration * nkg + window - gr.subIterK_slot
                assert 1 <= lead <= ring - 1, \
                    f"direct-to-vgpr {tensor} load of window {window} is {lead} windows ahead, " \
                    f"outside 1..{ring - 1}"
                loaded.extend((tile, window) for tile in gr.tiles.tileId_list)
        mfma = slots[0].mfma
        cells = [(tile, window) for window in range(nkg) for tile in mfma.tileA.tileId_list]
        assert sorted(loaded) == sorted(cells), \
            f"direct-to-vgpr {tensor} does not load every tile of every window once per DepthU"
        for unroll_iter in range(uf):
            for k, slot in enumerate(slots):
                read = set(slot.mfma.vgpr_tile_maps[tensor][unroll_iter].values())
                assert read <= window_tiles[unroll_iter * nkg + k], \
                    f"direct-to-vgpr {tensor} MFMAs of window {k} of body {unroll_iter} read tiles " \
                    f"outside its window's set"
                for gr in grs:
                    written = set(gr.vgpr_tile_map[unroll_iter].values())
                    target = gr.mtIteration * nkg + gr.tiles.subIterK_start
                    assert not (read & written) or target <= k or gr.subIterK_slot > k, \
                        f"direct-to-vgpr {tensor} load of window {target} issued in slot {gr.subIterK_slot} " \
                        f"overwrites tiles the MFMAs of window {k} of body {unroll_iter} still read"

    def _check_dtv_mfma_gap(self, tensor: str, slots: List[SubIterKSlot]):
        """Walk the bodies twice in issue order, so the loop back edge is covered.

        The emitter spreads a slot's loads between its MFMAs and never ahead of the first one, so a load is
        counted as issued after the slot's first MFMA only.
        """
        uf = self.unroll_factor
        last_read = {}   # Tile id -> MFMAs issued up to and including its last reader.
        issued = 0
        for body in range(2 * uf):
            unroll_iter = body % uf
            for slot in slots:
                mfma = slot.mfma
                num_b = len(mfma.tileB.tileId_list)
                for a in mfma.tileA.tileId_list:
                    issued += num_b
                    last_read[mfma.vgpr_tile_maps[tensor][unroll_iter][a]] = issued
                load_at = issued - (len(mfma.tileA.tileId_list) * num_b - 1)
                for gr in sorted(slot.grs, key=self._gr_sort_key):
                    if gr.tensor != tensor:
                        continue
                    for tid in gr.vgpr_tile_map[unroll_iter].values():
                        if tid in last_read and load_at - last_read[tid] < DTV_MIN_MFMA_GAP:
                            raise DtvReuseGapError(
                                f"direct-to-vgpr {tensor} load at subIterK {slot.subIterK} of body "
                                f"{unroll_iter} overwrites tile {tid} only {load_at - last_read[tid]} "
                                f"MFMAs after its last read, below {DTV_MIN_MFMA_GAP}")

    # ── Annotate dependencies ─────────────────────────────

    @pipeline_pass(Pass.DEPS)
    def annotate_deps(self):
        """Annotate each placement with its raw before-dependencies.

        Populates the `before` field on MFMAPlacement, LRPlacement, and
        GRPlacement objects in self._partitions. Each lr_ref/gr_ref BaseOp
        is resolved to point at the specific placement it depends on.

        Iterates all partitions. Two-pass per partition:
        - Pass 1: build lookups from existing placements
        - Pass 2: populate .before on each placement

        Rules:
        - MFMA(subIterK=k) depends on all LRs that loaded subIterK=k data
          (cross-partition: LRs for a tensor may be in any partition)
        - LR depends on GR for same tensor (data must be in LDS)
        - GR depends on collision LR for same tensor (LDS double-buffer)
        """
        cfg = self.config
        numK = cfg.numSubIterK

        # Build global lr_by_data across all partitions (MFMA deps are cross-partition)
        # lr_by_data[data_k][tensor] → list of LRPlacements loading subIterK=data_k
        lr_by_data = [{} for _ in range(numK)]
        # gr_by_tensor[tensor] → list of all GRPlacements (LR→GR deps are cross-partition)
        gr_by_tensor = {}
        # lr_by_tensor[tensor] → list of all LRPlacements (GR→LR collision is cross-partition)
        lr_by_tensor = {}
        for slots in self._partitions:
            for slot in slots:
                for lr in slot.lrs:
                    for data_k in lr.tiles.subIterK_list:
                        lr_by_data[data_k].setdefault(lr.tensor, []).append(lr)
                    lr_by_tensor.setdefault(lr.tensor, []).append(lr)
                for gr in slot.grs:
                    gr_by_tensor.setdefault(gr.tensor, []).append(gr)

        for pi, slots in enumerate(self._partitions):
            self._annotate_deps_partition(pi, slots, cfg, lr_by_data,
                                          gr_by_tensor, lr_by_tensor)


    def _annotate_deps_partition(self, pi: int, slots: List[SubIterKSlot],
                                 cfg: SchedulerConfig, lr_by_data: list,
                                 gr_by_tensor: dict, lr_by_tensor: dict):
        """Annotate deps for a single partition (in-place on placements)."""
        numK = len(slots)

        # Clear any previous annotations (idempotent re-runs)
        for slot in slots:
            if slot.mfma:
                slot.mfma.deps.clear()
            for lr in slot.lrs:
                lr.deps.clear()
            for gr in slot.grs:
                gr.deps.clear()

        # ── Pass 1: build per-partition lookups ──
        # lr_by_slot[k][tensor] → LRPlacement at subIterK=k
        # gr_by_slot[k][tensor] → GRPlacement at subIterK=k
        # (lr_by_data, gr_by_tensor, lr_by_tensor are built globally in annotate_deps)
        lr_by_slot = [{} for _ in range(numK)]
        gr_by_slot = [{} for _ in range(numK)]

        for k, slot in enumerate(slots):
            for lr in slot.lrs:
                lr_by_slot[k][lr.tensor] = lr

            for gr in slot.grs:
                gr_by_slot[k][gr.tensor] = gr

        # ── Pass 2: populate deps on each placement ──
        # mt_offset: 0 = same MT, -1 = prev MT, -2 = two MTs back, etc.
        # Within one iteration, execution order per slot is MFMA → LR → GR,
        # and slots run in order 0, 1, 2, ...
        _order = {'MFMA': 0, 'LR': 1, 'GR': 2}

        def _slot_offset(consumer_partition, consumer_slot, consumer_type, producer):
            """Offset from partition+slot ordering: 0 if producer ran first, -1 otherwise."""
            prod_partition = producer.partition
            if prod_partition < consumer_partition:
                return 0
            if prod_partition > consumer_partition:
                return -1
            prod_slot = producer.subIterK_slot
            if prod_slot < consumer_slot:
                return 0
            if prod_slot > consumer_slot:
                return -1
            prod_type = 'LR' if isinstance(producer, LRPlacement) else 'GR'
            return -1 if _order[prod_type] >= _order[consumer_type] else 0

        def _mt_offset(consumer_partition, consumer_slot, consumer_type, producer, consumer=None):
            # MFMA→LR: MFMA always consumes mt=0 (current).
            if consumer_type == 'MFMA' and isinstance(producer, LRPlacement):
                return -producer.mtIteration
            # LR→GR: mt difference determines how many iterations back.
            if consumer_type == 'LR' and isinstance(producer, GRPlacement) and consumer:
                return consumer.mtIteration - producer.mtIteration
            # Fallback: partition+slot ordering decides.
            return _slot_offset(consumer_partition, consumer_slot, consumer_type, producer)

        def _tiles_overlap(mfma, lr_tensor, lr_tiles):
            """Check if LR tile range overlaps with MFMA's tile range for that tensor."""
            if lr_tensor in ('A', 'SA'):
                mfma_range = mfma.tileA
            else:
                mfma_range = mfma.tileB
            return (lr_tiles.tileId_start < mfma_range.tileId_end and
                    lr_tiles.tileId_end > mfma_range.tileId_start and
                    lr_tiles.subIterK_start < mfma_range.subIterK_end and
                    lr_tiles.subIterK_end > mfma_range.subIterK_start)

        def _range_overlaps(a: MFMATileRange, b: MFMATileRange) -> bool:
            """Check if two tile ranges overlap on both tile ids and subIterK."""
            return (a.tileId_start < b.tileId_end and
                    a.tileId_end > b.tileId_start and
                    a.subIterK_start < b.subIterK_end and
                    a.subIterK_end > b.subIterK_start)

        def _dedup_deps(deps):
            if len(deps) <= 1:
                return deps
            def _exec_order(dep):
                return (dep.mt_offset, dep.ref.partition, dep.ref.subIterK_slot)
            by_uid = {}
            for dep in deps:
                uid = getattr(dep.ref, 'unrollId', 0)
                if uid not in by_uid or _exec_order(dep) > _exec_order(by_uid[uid]):
                    by_uid[uid] = dep
            return list(by_uid.values())

        def _dtv_load_dep(mfma, tensor):
            """The last load, in issue order, of the operand tiles this MFMA reads.

            The tiles arrive without a local read, so the MFMA waits on the global
            read itself; the loads of one iteration complete in order, so the last
            one covers the rest.
            """
            feeding = [gr for gr in gr_by_tensor.get(tensor, [])
                       if _range_overlaps(gr.tiles, mfma.tileA)]
            assert feeding, f"no {tensor} load feeds the MFMA at subIterK {mfma.subIterK}"
            # A load for a later DepthU (mtIteration) is issued in an earlier body.
            last = max(feeding, key=lambda gr: (-gr.mtIteration, gr.partition, gr.subIterK_slot,
                                                self._gr_sort_key(gr)))
            return Dep(ref=last, mt_offset=-last.mtIteration)

        for k, slot in enumerate(slots):
            # MFMA: depends on the most recent LR per tensor (tile-overlapping).
            # Uses lr_by_tensor (all LRs across partitions) so that a more recent
            # LR loading a different subIterK still subsumes older data deps.
            if slot.mfma:
                for t in self.tensors:
                    if t in cfg.dtvTensors:
                        slot.mfma.deps.append(_dtv_load_dep(slot.mfma, t))
                        continue
                    deps_for_t = []
                    for lr in lr_by_tensor.get(t, []):
                        if not _tiles_overlap(slot.mfma, t, lr.tiles):
                            continue
                        # The instance of this LR that runs before the MFMA is
                        # _slot_offset iterations back and carries data
                        # mtIteration ahead; it only feeds the MFMA when those
                        # cancel. Without the check, a later partition
                        # re-reading the same tiles for the current MT scores as
                        # the most recent producer and the MFMA ends up waiting
                        # on an LR that has not run yet.
                        #
                        # PLR0 is exempt: it does not prefetch, so an LR sits in
                        # its own consumer's slot and feeds it directly, against
                        # the MFMA-before-LR order _slot_offset assumes.
                        if cfg.plr != 0 and \
                                _slot_offset(pi, k, 'MFMA', lr) + lr.mtIteration != 0:
                            continue
                        deps_for_t.append(Dep(
                            ref=lr, mt_offset=_mt_offset(pi, k, 'MFMA', lr)))
                    slot.mfma.deps.extend(_dedup_deps(deps_for_t))

            # LR: depends on GR (data must be in LDS before reading)
            # Cross-partition: the GR that loaded the matching tiles may be
            # in a different partition. Filter by tile overlap.
            for lr in slot.lrs:
                for gr in gr_by_tensor.get(lr.tensor, []):
                    if _range_overlaps(lr.tiles, gr.tiles):
                        lr.deps.append(Dep(
                            ref=gr, mt_offset=_mt_offset(pi, k, 'LR', gr, consumer=lr)))

            # GR: depends on collision LR (LDS multi-buffer)
            # GR(n+x) collides with LR(n+x-B) — same buffer, period B LDS buffers.
            for gr in slot.grs:
                if gr.tensor in cfg.dtvTensors:
                    # Registers, not LDS: no local read to collide with.
                    continue
                target_data = gr.mtIteration - cfg.ldsBuffers
                for lr in lr_by_tensor.get(gr.tensor, []):
                    if _range_overlaps(lr.tiles, gr.tiles):
                        mt_off = target_data - lr.mtIteration
                        gr.deps.append(Dep(ref=lr, mt_offset=mt_off))
                if not gr.deps:
                    raise ValueError(
                        f"GR {gr.tensor} mt={fmt_mt(gr.mtIteration)} at slot {k} "
                        f"has no overlapping LR(n) dependency")

        for slot in slots:
            for lr in slot.lrs:
                lr.deps = _dedup_deps(lr.deps)
            for gr in slot.grs:
                gr.deps = _dedup_deps(gr.deps)

    # ── Remove unnecessary GR deps ────────────────────────

    def _make_gr_dep_exec_order(self, tensor):
        """Return a key fn ordering deps by (mt_offset, partition, slot, intra-slot rank).

        Two GRs sharing a (mtIteration, partition, subIterK_slot) collapse to one
        (mt_offset, partition, slot) key, so an intra-slot rank (by _gr_sort_key,
        the order the wait emitter walks) is needed to keep them distinguishable:
        dropping a dep on the slot's last GR is unsafe even if a dep on an
        earlier-rank GR in the same slot is kept.
        """
        slot_members = {}
        for slots in self._partitions:
            for slot in slots:
                for gr in slot.grs:
                    if gr.tensor == tensor:
                        key = (gr.mtIteration, gr.partition, gr.subIterK_slot, gr.unrollId)
                        slot_members.setdefault(key, []).append(gr)

        gr_intra_rank = {}
        for grs in slot_members.values():
            for rank, gr in enumerate(sorted(grs, key=self._gr_sort_key)):
                gr_intra_rank[id(gr)] = rank

        def _dep_exec_order(dep):
            gr = dep.ref
            return (dep.mt_offset,
                    gr.partition,
                    gr.subIterK_slot,
                    gr_intra_rank[id(gr)])

        def _gr_schedule_order(gr: GRPlacement) -> tuple:
            return (gr.partition, gr.subIterK_slot, gr_intra_rank[id(gr)])

        return _dep_exec_order, _gr_schedule_order

    @staticmethod
    def _lr_schedule_order(lr: LRPlacement) -> tuple:
        return (lr.partition, lr.subIterK_slot)

    @pipeline_pass(Pass.REMOVE_GR_DEPS)
    def remove_unnecessary_gr_deps(self):
        """Remove GR deps on LRs that are already guaranteed by an earlier LR's wait.

        Per tensor, walks LR placements in execution order. If an earlier LR
        already waits for a GR with equal or higher exec_order, the later LR's
        dep is redundant and removed — but only when that earlier wait's GR
        completes before the current LR runs (same-partition / earlier-slot).
        Cross-partition deps on later partitions must not subsume earlier waits.

        Wraps around: the first LR's dep is compared against the last from the
        previous MT iteration (max dep exec_order shifted by mt_offset -1).
        """

        for tensor in self.tensors:
            _dep_exec_order, _gr_schedule_order = self._make_gr_dep_exec_order(tensor)

            lr_with_gr_deps = []
            for pi, slots in enumerate(self._partitions):
                for slot in slots:
                    for lr in slot.lrs:
                        if lr.tensor == tensor and lr.deps:
                            dep = lr.deps[0]
                            if isinstance(dep.ref, GRPlacement):
                                lr_with_gr_deps.append((lr, dep))

            if len(lr_with_gr_deps) <= 1:
                continue

            max_eo = max(_dep_exec_order(dep) for _, dep in lr_with_gr_deps)
            max_guaranteed = (max_eo[0] - 1, max_eo[1], max_eo[2], 0)

            if not self._is_multi_du():
                for lr, dep in lr_with_gr_deps:
                    eo = _dep_exec_order(dep)
                    if eo <= max_guaranteed:
                        lr.deps.clear()
                    else:
                        max_guaranteed = eo
                continue

            _, max_dep = max(lr_with_gr_deps, key=lambda item: _dep_exec_order(item[1]))
            guarantee_gr_order = _gr_schedule_order(max_dep.ref)
            use_wraparound = True

            for lr, dep in lr_with_gr_deps:
                eo = _dep_exec_order(dep)
                lr_order = self._lr_schedule_order(lr)
                if eo <= max_guaranteed and (use_wraparound
                                             or guarantee_gr_order < lr_order):
                    lr.deps.clear()
                else:
                    if eo > max_guaranteed:
                        max_guaranteed = eo
                        guarantee_gr_order = _gr_schedule_order(dep.ref)
                    use_wraparound = False


    # ── Remove unnecessary LR deps ────────────────────────

    @pipeline_pass(Pass.REMOVE_LR_DEPS)
    def remove_unnecessary_lr_deps(self):
        """Remove GR→LR collision deps already covered by an earlier sync.

        A slot is a sync point when it contains any GR-with-LR-dep or any
        LR-with-GR-deps. At a sync slot, the per-tensor last LR guaranteed
        is the max exec_order of:
          - the MFMA's LR deps at that slot
          - any GR-with-LR-dep's own LR dep at that slot

        For each LR dep on a GR (curLR), find the previous sync (in exec
        order, skipping the current slot) providing a last LR for the same
        tensor. If that last LR's exec_order >= curLR's, the dep is redundant.

        Exec order: (mt_offset, partition, subIterK_slot). On wrap-around
        the mt_offset is shifted by -1.
        """

        def _dep_exec_order(dep):
            return (dep.mt_offset, dep.ref.partition, dep.ref.subIterK_slot)

        # Step 1: collect one sync entry per sync slot.
        # Each entry: (pos, last_lr_by_tensor, [grs_to_check])
        sync_slots = []
        for pi, slots in enumerate(self._partitions):
            for slot in slots:
                grs_with_lr = [
                    gr for gr in slot.grs
                    if gr.deps and isinstance(gr.deps[0].ref, LRPlacement)]
                lr_with_gr_exists = any(
                    lr.deps and isinstance(lr.deps[0].ref, GRPlacement)
                    for lr in slot.lrs)
                if not grs_with_lr and not lr_with_gr_exists:
                    continue

                last_lr = {}
                if slot.mfma:
                    for d in slot.mfma.deps:
                        if isinstance(d.ref, LRPlacement):
                            t = d.ref.tensor
                            eo = _dep_exec_order(d)
                            if t not in last_lr or eo > last_lr[t]:
                                last_lr[t] = eo
                for gr in grs_with_lr:
                    dep = gr.deps[0]
                    t = dep.ref.tensor
                    eo = _dep_exec_order(dep)
                    if t not in last_lr or eo > last_lr[t]:
                        last_lr[t] = eo

                sync_slots.append(((pi, slot.subIterK), last_lr, grs_with_lr))

        if not sync_slots:
            return

        sync_slots.sort(key=lambda x: x[0])
        n = len(sync_slots)

        # Step 2 & 3: for each GR with LR dep, walk backward (with
        # wrap-around) to find the previous sync slot providing a last LR
        # for this tensor.
        for i in range(n):
            _, _, grs_to_check = sync_slots[i]
            for gr in grs_to_check:
                if not gr.deps:
                    continue
                dep = gr.deps[0]
                tensor = dep.ref.tensor
                cur_eo = _dep_exec_order(dep)

                prev_eo = None
                cur_pos = sync_slots[i][0]
                for j in range(1, n + 1):
                    idx = (i - j) % n
                    wrapped = j > i  # crossed iteration boundary
                    # Same-slot in same iteration is concurrent, skip.
                    if not wrapped and sync_slots[idx][0] == cur_pos:
                        continue
                    prev_last_lr = sync_slots[idx][1]
                    if tensor in prev_last_lr:
                        eo = prev_last_lr[tensor]
                        if wrapped:
                            eo = (eo[0] - 1, eo[1], eo[2])
                        prev_eo = eo
                        break

                if prev_eo is not None and prev_eo >= cur_eo:
                    gr.deps.clear()

    # ── Remove cross-subIterK deps ─────────────────────────

    def _gr_granularity(self, tensor: str) -> ReadGranularity:
        """Return GR granularity for a tensor."""
        return {'A': self.config.grA, 'B': self.config.grB,
                'SA': self.config.grSA, 'SB': self.config.grSB}[tensor]

    def _count_gr_atoms(self, gr: GRPlacement) -> int:
        """Count the number of atomic loads for a single GR placement."""
        gr_gran = self._gr_granularity(gr.tensor)
        tiles = gr.tiles
        n_tile = (tiles.tileId_end - tiles.tileId_start) // gr_gran.mn
        n_k = (tiles.subIterK_end - tiles.subIterK_start) // gr_gran.k
        return n_tile * n_k

    @staticmethod
    def _gr_precedes_lr(gr: GRPlacement, lr: LRPlacement) -> bool:
        """True if GR is issued before LR in global (partition, subIterK) order."""
        return (gr.partition, gr.subIterK_slot) < (lr.partition, lr.subIterK_slot)

    def _find_preceding_gr_dep(self, lr: LRPlacement, tensor: str,
                               unrollId: int) -> Optional[Dep]:
        """Nearest preceding GR for tensor/unrollId before lr in schedule order."""
        numK = len(self._partitions[0])
        lr_flat = lr.partition * numK + lr.subIterK_slot
        for pos in range(lr_flat - 1, -1, -1):
            pi = pos // numK
            slot_k = pos % numK
            slot = self._partitions[pi][slot_k]
            candidates = [
                g for g in slot.grs
                if g.tensor == tensor and g.unrollId == unrollId]
            if candidates:
                gr = max(candidates, key=self._gr_sort_key)
                return Dep(ref=gr, mt_offset=0)
        return None

    def _anchor_gr_in_slot(self, slot, tensor: str, unrollId: int) -> Optional[GRPlacement]:
        """Pick a GR in slot for re-anchoring (same tensor/unrollId preferred)."""
        pool = [g for g in slot.grs if g.tensor == tensor]
        if pool:
            same_uid = [g for g in pool if g.unrollId == unrollId]
            use = same_uid if same_uid else pool
        elif slot.grs:
            use = slot.grs
        else:
            return None
        return max(use, key=self._gr_sort_key)

    def _wait_gr_dep_for_lr(self, lr: LRPlacement, dep: Dep) -> Dep:
        """Re-anchor LR→GR deps for wait_gr inflight counting.

        Tile overlap can pick a GR at or after the consumer LR in schedule
        order.  The backward walk then wraps a full iteration and over-counts
        inflight loads, producing a too-weak vmcnt.

        subIterK==1: anchor on this partition's slot-0 GR (one-slot walk).
        subIterK==0: when the tile dep is still in the future, anchor on the
        immediately preceding schedule slot (typically previous partition sk=1,
        or sk=1 on the prior body-iter ring when pi=0 sk=0), not slot-0 GRs
        from the same subIterK (which leaves the producer tail in the inflight
        window).
        """
        numP = len(self._partitions)
        numK = len(self._partitions[0])
        gr = dep.ref
        if not isinstance(gr, GRPlacement):
            return dep

        if lr.subIterK_slot == 1:
            if numP <= 1:
                return dep
            slot0 = self._partitions[lr.partition][0]
            if gr.partition == lr.partition and gr.subIterK_slot == 0:
                anchor_gr = gr
            else:
                anchor_gr = self._anchor_gr_in_slot(slot0, gr.tensor, gr.unrollId)
            if anchor_gr is not None:
                return Dep(ref=anchor_gr, mt_offset=0)

        if numP <= 1 and numK > 1 and lr.subIterK_slot == 0:
            if not self._gr_precedes_lr(gr, lr):
                anchor_gr = self._anchor_gr_in_slot(
                    self._partitions[0][numK - 1], gr.tensor, gr.unrollId)
                if anchor_gr is not None:
                    return Dep(ref=anchor_gr, mt_offset=0)
            return dep

        if numP <= 1:
            return dep

        if self._gr_precedes_lr(gr, lr):
            return dep

        anchor = self._find_preceding_gr_dep(lr, gr.tensor, gr.unrollId)
        if anchor is not None:
            return anchor

        lr_flat = lr.partition * numK + lr.subIterK_slot
        prev_flat = lr_flat - 1 if lr_flat > 0 else (numP * numK - 1)
        prev_pi = prev_flat // numK
        prev_k = prev_flat % numK
        anchor_gr = self._anchor_gr_in_slot(
            self._partitions[prev_pi][prev_k], gr.tensor, gr.unrollId)
        if anchor_gr is not None:
            return Dep(ref=anchor_gr, mt_offset=0)

        slot0 = self._partitions[lr.partition][0]
        anchor_gr = self._anchor_gr_in_slot(slot0, gr.tensor, gr.unrollId)
        if anchor_gr is not None:
            return Dep(ref=anchor_gr, mt_offset=0)

        return dep

    def _compute_inflight_loads_legacy(self, consumer_pi: int, consumer_slot: int,
                                       tensor: str, dep_ref: Dep) -> WaitGRCounts:
        """Develop single-DU inflight walk (unchanged formula)."""
        numP = len(self._partitions)
        numK = len(self._partitions[0])
        flat_len = numP * numK

        consumer_flat = consumer_pi * numK + consumer_slot
        wraps_needed = abs(dep_ref.mt_offset)

        dep_flat = None
        for p_idx, pslots in enumerate(self._partitions):
            for k_idx, slot in enumerate(pslots):
                if any(gr is dep_ref.ref for gr in slot.grs):
                    dep_flat = p_idx * numK + k_idx
                    break
            if dep_flat is not None:
                break

        if dep_flat is None:
            return WaitGRCounts()

        total_steps = wraps_needed * flat_len + consumer_flat - dep_flat
        if total_steps <= 0:
            assert wraps_needed == 0, (
                f"_compute_inflight_loads: total_steps={total_steps} < 1 "
                f"(wraps_needed={wraps_needed}, consumer_flat={consumer_flat}, dep_flat={dep_flat}); "
                "unexpected negative total_steps with wraps_needed >= 1"
            )
            return WaitGRCounts()

        counts = WaitGRCounts()
        pos = consumer_flat
        for step in range(total_steps):
            pos = (pos - 1) % flat_len
            pi = pos // numK
            slot_k = pos % numK
            slot = self._partitions[pi][slot_k]

            is_final = (step == total_steps - 1)

            sorted_grs = sorted(slot.grs, key=self._gr_sort_key, reverse=True)
            for gr in sorted_grs:
                if is_final and gr.tensor == tensor and gr is dep_ref.ref:
                    return counts
                atoms = self._count_gr_atoms(gr)
                cur = getattr(counts, gr.tensor)
                setattr(counts, gr.tensor, cur + atoms)

        return counts

    def _compute_inflight_loads(self, consumer_pi: int, consumer_slot: int,
                                tensor: str, dep_ref: Dep) -> WaitGRCounts:
        """Count inflight GR atomic loads between a dep GR and the consumer.

        Walks backward through the flattened schedule (all partitions x subIterK)
        from the consumer position, counting atomic GR loads for all tensors.
        Stops when reaching the dependency GR (dep_ref.ref) after accounting
        for mt_offset wraps.

        Within a slot, GRs are walked in reverse _gr_sort_key order (matching
        hardware issue order: last emitted = most recent = walked first).
        GRs emitted after the dep in the same slot are still inflight but
        do not need to be waited for, so they are added to the count.

        Returns per-tensor inflight load counts.
        """
        if not self._is_multi_du():
            return self._compute_inflight_loads_legacy(
                consumer_pi, consumer_slot, tensor, dep_ref)

        numP = len(self._partitions)
        numK = len(self._partitions[0])
        flat_len = numP * numK

        consumer_flat = consumer_pi * numK + consumer_slot
        wraps_needed = abs(dep_ref.mt_offset)

        # Locate dep_flat: the flat position of the dependency GR in the schedule.
        dep_flat = None
        for p_idx, pslots in enumerate(self._partitions):
            for k_idx, slot in enumerate(pslots):
                if any(gr is dep_ref.ref for gr in slot.grs):
                    dep_flat = p_idx * numK + k_idx
                    break
            if dep_flat is not None:
                break

        if dep_flat is None:
            return WaitGRCounts()

        # Exact number of backward steps from consumer to dep's slot.
        # Forward distance from dep (exclusive) to consumer (inclusive) within
        # one mainloop sweep:
        #   - same sweep (consumer_flat > dep_flat): consumer_flat - dep_flat
        #   - wrapped (consumer_flat <= dep_flat) with mt prefetch offset:
        #       wraps_needed * flat_len + consumer_flat - dep_flat
        # mt_offset (-1, -2, …) marks MT prefetch distance on the dep GR. When the
        # consumer LR is later in flattened schedule order (forward_span>0), walk
        # only those slots for multi-partition configs. Single-partition rings
        # and true wrap-around (forward_span<=0) keep the full ring term.
        forward_span = consumer_flat - dep_flat
        if numP > 1 and wraps_needed > 0 and forward_span <= 0:
            # Tile dep still names a future slot after re-anchor; do not ring-wrap.
            return WaitGRCounts()
        if wraps_needed == 0:
            total_steps = forward_span
        elif forward_span <= 0:
            total_steps = wraps_needed * flat_len + forward_span
        elif numP == 1:
            # Single-partition ring: MT-prefetch dep still needs full wrap term.
            total_steps = wraps_needed * flat_len + forward_span
        else:
            # Multi-partition: consumer is later in schedule order than dep slot;
            # walk only the forward span (do not add wraps_needed*flat_len).
            total_steps = forward_span
        if total_steps <= 0:
            assert wraps_needed == 0, (
                f"_compute_inflight_loads: total_steps={total_steps} < 1 "
                f"(wraps_needed={wraps_needed}, consumer_flat={consumer_flat}, dep_flat={dep_flat}); "
                "unexpected negative total_steps with wraps_needed >= 1"
            )
            return WaitGRCounts()

        # sk=0 wrap consume at a body-iter boundary: the tile dep GR shares the
        # consumer's flat slot (mt_offset ring).  The backward walk counts GR
        # atoms issued after that dep in the slot as permissible inflight ops,
        # but they are the producer tail for the buffer the wrap-LR reads.
        if (numK > 1 and consumer_slot == 0 and wraps_needed > 0
                and dep_flat == consumer_flat):
            return WaitGRCounts()

        # sk=1 wrap-LR on A/B reads the same-partition sk=0 buffer; tail GR
        # loads there must fully drain before ds_read.
        if (numK > 1 and consumer_slot == 1 and total_steps == 1
                and tensor in ('A', 'B')
                and dep_flat is not None
                and consumer_flat == dep_flat + 1
                and dep_flat % numK == 0):
            slot0 = self._partitions[consumer_pi][0]
            same_tensor_grs = [gr for gr in slot0.grs if gr.tensor == tensor]
            # Multiple tail GRs for one tensor in sk=0 over-count inflight
            # loads in the one-step walk; assembly needs a full drain instead.
            if len(same_tensor_grs) > 1:
                return WaitGRCounts()
            if (numP > 1 and consumer_pi == 0):
                return WaitGRCounts()
            if (numP == 1 and self.config.numMFMATilesM > 2
                    and self.config.numMFMATilesN > 2):
                return WaitGRCounts()

        counts = WaitGRCounts()
        pos = consumer_flat
        for step in range(total_steps):
            pos = (pos - 1) % flat_len
            pi = pos // numK
            slot_k = pos % numK
            slot = self._partitions[pi][slot_k]

            # On the final step we are at dep's slot: stop when we reach the dep GR.
            # GRs emitted after the dep (encountered first in reverse order) are in-flight
            # and are counted before we hit the dep.
            is_final = (step == total_steps - 1)

            # Walk GRs in reverse emission order (most recently issued first)
            sorted_grs = sorted(slot.grs, key=self._gr_sort_key, reverse=True)
            for gr in sorted_grs:
                if is_final and (total_steps == 1 and consumer_slot == 1
                                 and numP > 1):
                    # sk=1 wait_gr: inflight = same-tensor A/B GR loads in the
                    # same-partition sk=0 slot (matches assembly buffer_load window).
                    # Other-tensor GRs in that slot are unrelated to this wrap-LR.
                    # SA/SB must drain before scale wrap-LR ds_reads.
                    if gr.tensor == tensor and gr.tensor in ('A', 'B'):
                        atoms = self._count_gr_atoms(gr)
                        cur = getattr(counts, gr.tensor)
                        setattr(counts, gr.tensor, cur + atoms)
                    continue
                if is_final and gr.tensor == tensor and gr is dep_ref.ref:
                    # Cross-subIterK: include the dep GR's loads when the backward
                    # walk did not already count same-tensor atoms after it (typical
                    # when the dep is the last GR for that tensor in the slot).
                    # Same-slot wrap-around (consumer_flat == dep_flat) keeps the
                    # legacy A=0 + other-tensor inflight behavior.
                    if consumer_flat != dep_flat:
                        cur = getattr(counts, gr.tensor)
                        if cur == 0 and len(self._partitions) > 1:
                            atoms = self._count_gr_atoms(gr)
                            setattr(counts, gr.tensor, cur + atoms)
                    return counts
                # sk=1 wrap-LR scale reads consume SA/SB from sk=0 tail GRs.
                if consumer_slot == 1 and gr.tensor in ('SA', 'SB'):
                    continue
                atoms = self._count_gr_atoms(gr)
                cur = getattr(counts, gr.tensor)
                setattr(counts, gr.tensor, cur + atoms)

        return counts

    @pipeline_pass(Pass.REMOVE_DEPS)
    def remove_cross_deps(self):
        """Replace cross-subIterK deps with wait preOps.

        For each placement, separates deps into same-subIterK (kept) and
        cross-subIterK (converted to preOps):
          - MFMA depending on LRs → single wait_lr
          - GR depending on LRs   → single wait_lr_sync
          - LR depending on GRs   → single wait_gr_sync with per-tensor inflight counts
        """

        for pi, slots in enumerate(self._partitions):
            for slot in slots:
                # ── MFMA ──
                if slot.mfma:
                    same, cross = self._split_deps(slot.mfma.deps, pi, slot.subIterK)
                    slot.mfma.deps = same
                    slot.mfma.preOps = []
                    has_lr_dep = any(
                        isinstance(d.ref, LRPlacement) for d in same + cross)
                    has_dtv_dep = any(
                        isinstance(d.ref, GRPlacement) and d.ref.tensor in self.config.dtvTensors
                        for d in same + cross)
                    # One wait per slot that reads the operand; SubtileVmcntWait counts it on the
                    # final stream.  A wait_gr links to what follows it, so it leads the chain,
                    # ahead of the wait_lr.
                    if has_dtv_dep:
                        slot.mfma.preOps.append(WaitGROp(wait_gr_counts=WaitGRCounts(),
                                                         adjustVmcnt=False, dtvA=True))
                    if has_lr_dep:
                        slot.mfma.preOps.append(WaitLROp(counted=self.config.lrLookahead >= 2))

                # ── LRs ──
                for lr in slot.lrs:
                    gr_deps = [d for d in lr.deps
                               if isinstance(d.ref, GRPlacement)]
                    same, cross = self._split_deps(lr.deps, pi, lr.subIterK_slot)
                    lr.deps = same
                    lr.preOps = []
                    if gr_deps:
                        dep = gr_deps[0]
                        if self._is_multi_du():
                            wait_dep = self._wait_gr_dep_for_lr(lr, dep)
                            is_cross = (wait_dep.ref.partition != pi
                                        or wait_dep.ref.subIterK_slot != lr.subIterK_slot)
                            counts = self._compute_inflight_loads(
                                pi, lr.subIterK_slot, wait_dep.ref.tensor, wait_dep)
                            # StreamK wrap-LR race fix (multi-DU only): wrap /
                            # cross-iter consumers read an LDS buffer across a
                            # body-iteration / MT-prefetch boundary. Under
                            # StreamK the number of global-read atoms between the
                            # producing buffer_load and the consumer is
                            # grid-dependent, so the static per-tensor inflight
                            # `counts` can be too weak -> stale LDS -> verify
                            # failures. For these wraps the minimal correct
                            # static wait is a full vmcnt(0) drain. Flag the op
                            # force_drain (rather than zeroing `counts`) so the
                            # precise estimate survives for diagnostics and so the
                            # _merge_preops min-count merge cannot silently weaken
                            # the drain back to a partial vmcnt.
                            any_wrap = (lr.mtIteration > 0
                                        or any(d.mt_offset != 0 for d in gr_deps))
                            force_drain = (self.config.pgr == 1 and any_wrap)
                            lr.preOps.append(WaitGROp(wait_gr_counts=counts,
                                                      has_sync=True,
                                                      adjustVmcnt=is_cross,
                                                      force_drain=force_drain))
                        else:
                            cross_set = set(id(d) for d in cross)
                            is_cross = id(dep) in cross_set
                            counts = self._compute_inflight_loads(
                                pi, lr.subIterK_slot, dep.ref.tensor, dep)
                            lr.preOps.append(WaitGROp(wait_gr_counts=counts,
                                                      has_sync=True,
                                                      adjustVmcnt=is_cross))

                # ── GRs ──
                for gr in slot.grs:
                    same, cross = self._split_deps(gr.deps, pi, gr.subIterK_slot)
                    gr.deps = same
                    has_lr_dep = any(
                        isinstance(d.ref, LRPlacement)
                        for d in same + cross)
                    counted = self.config.lrLookahead >= 2
                    collisions = ([d.ref for d in same + cross if isinstance(d.ref, LRPlacement)]
                                  if counted else [])
                    gr.preOps = ([WaitLROp(has_sync=True, counted=counted, collisions=collisions)]
                                 if has_lr_dep else [])

        if self.halfDisjoint:
            self._apply_half_disjoint_sync()

    def _half_loads(self, body: int, h: int) -> WaitGRCounts:
        """GR atoms one half of unroll body ``body`` issues."""
        cfg = self.config
        half = cfg.numPartitions // 2
        parts = range(half) if h == 0 else range(half, cfg.numPartitions)
        counts = WaitGRCounts()
        for pi in parts:
            for slot in self._partitions[pi]:
                for gr in slot.grs:
                    if gr.tensor in ('SA', 'SB') and body > 0:
                        continue
                    setattr(counts, gr.tensor,
                            getattr(counts, gr.tensor) + self._count_gr_atoms(gr))
        return counts

    def _half_loads_behind_scales(self, body: int, h: int) -> WaitGRCounts:
        """GR atoms one half of unroll body ``body`` issues after its last
        scale load; all of the half's when it loads no scale.

        Issue order is the logical one: partitions in sequence, each slot's
        GRs by _gr_sort_key.  checkScaleLoadsRetireBeforeEntryReads holds
        the scheduled bodies to the count this gives.
        """
        cfg = self.config
        half = cfg.numPartitions // 2
        parts = range(half) if h == 0 else range(half, cfg.numPartitions)
        counts = WaitGRCounts()
        for pi in parts:
            for slot in self._partitions[pi]:
                for gr in sorted(slot.grs, key=self._gr_sort_key):
                    if gr.tensor in ('SA', 'SB'):
                        if body == 0:
                            counts = WaitGRCounts()
                        continue
                    setattr(counts, gr.tensor,
                            getattr(counts, gr.tensor) + self._count_gr_atoms(gr))
        return counts

    def _entry_scale_bodies(self) -> set:
        """Unroll bodies whose second half reads the next epoch's entry scales."""
        return {lr.unrollBody
                for slot in self._partitions[-1] for lr in slot.lrs
                if lr.entryScale is not None}

    def _apply_half_disjoint_sync(self):
        """Open each half with one VMEM wait, local-read drain, and barrier.

        No load writes a tile its own half reads, so the per-request
        read-before-overwrite barriers and per-read VMEM waits go.  The wait
        opening a half leaves the previous two halves' loads in flight;
        every older load wrote a tile this half reads.  Dual-period scale
        requests exist only in body 0, so each body keeps its own count.

        A second half that reads the next epoch's entry scales
        (_place_scale_LRs_epoch) reads what the previous half's scale loads
        wrote.  vmcnt is one in-order counter, so its wait leaves in flight
        only the loads issued behind the last of them.
        """
        cfg = self.config
        half = cfg.numPartitions // 2
        for partition_slots in self._partitions:
            for slot in partition_slots:
                for lr in slot.lrs:
                    lr.preOps = [op for op in lr.preOps
                                 if not isinstance(op, WaitGROp)]
                    lr.deps = [d for d in lr.deps
                               if not isinstance(d.ref, GRPlacement)]
                for gr in slot.grs:
                    gr.preOps = [op for op in gr.preOps
                                 if not isinstance(op, (WaitLROp, SyncOp))]
                    gr.deps = [d for d in gr.deps
                               if not isinstance(d.ref, LRPlacement)]

        def _sum(a, b):
            return WaitGRCounts(**{t: getattr(a, t) + getattr(b, t)
                                   for t in ('A', 'B', 'SA', 'SB')})

        num_bodies = cfg.scaleReuse
        entry_bodies = self._entry_scale_bodies()
        for h, opener in ((0, 0), (1, half)):
            by_unroll = []
            for body in range(num_bodies):
                prev = (body - 1) % num_bodies
                if h == 0:
                    by_unroll.append(_sum(self._half_loads(prev, 0),
                                          self._half_loads(prev, 1)))
                elif body in entry_bodies:
                    by_unroll.append(_sum(self._half_loads_behind_scales(prev, 1),
                                          self._half_loads(body, 0)))
                else:
                    by_unroll.append(_sum(self._half_loads(prev, 1),
                                          self._half_loads(body, 0)))
            slot = self._partitions[opener][0]
            if slot.lrs:
                target = slot.lrs[0]
            elif slot.grs:
                target = min(slot.grs, key=self._gr_sort_key)
            else:
                target = slot.mfma
            target.preOps[0:0] = [
                WaitGROp(wait_gr_counts=by_unroll[0],
                         wait_gr_counts_by_unroll=tuple(by_unroll),
                         has_sync=False, adjustVmcnt=True, halfOpener=h),
                WaitLROp(has_sync=True),
            ]

    def _per_uid_k(self, tensor: str) -> int:
        """Number of subIterK slots per unrollId for a tensor."""
        return self.config.numSubIterK // self.config.numUnroll.get(tensor, 1)

    def _is_dtv_ring_tensor(self, tensor: str) -> bool:
        return bool(self.config.dtvRing) and tensor in self.config.dtvTensors

    @pipeline_pass(Pass.GR_INC)
    def insert_gr_lr_inc(self):
        """Insert gr_inc/lr_inc preOps at MacroTile iteration transitions.

        Walks all LR and GR placements in global execution order
        (partition 0 slots → partition 1 slots → ..., within each slot: LR then GR).
        Tracks per-tensor the last-seen mtIteration. When a tensor's mtIteration
        changes, inserts a BaseOp into that placement's preOps:
          - lr_inc for LR placements
          - gr_inc for GR placements

        For multi-DU configs, also inserts lr_inc at uid boundaries so that
        each GRIncOp (which swaps the GR write buffer) has a matching LRIncOp
        (which swaps the LR read buffer), keeping the ping-pong in sync.
        """

        last_lr_mt = {}  # tensor -> mtIteration for LR only
        last_lr_uid = {}  # tensor -> effective uid for LR (derived from k range)
        last_gr_mt = {}  # (tensor, unrollId) -> mtIteration for GR only
        first_lr = {}  # tensor -> first LR placement seen
        last_lr = {}  # tensor -> last LR placement seen
        last_gr = {}  # (tensor, unrollId) -> globally last GR placement seen
        lr_inc_tensors = set()  # tensors that already received lr_inc via MT transition

        multiDU = self._is_multi_du() and self.config.pgr == 1
        previous_partition_last_gr = None

        for pi, slots in enumerate(self._partitions):
            this_partition_last_gr = None
            for slot in slots:
                for lr in slot.lrs:
                    # An entry scale reads the next epoch from the half the
                    # epoch-start reads already swapped to: their lr_inc
                    # (the postOp below) stays the one swap per epoch.
                    if lr.entryScale is not None:
                        continue
                    tensor = lr.tensor
                    mt = lr.mtIteration
                    per_uid_k = self._per_uid_k(tensor)
                    lr_uid = lr.tiles.subIterK_start // per_uid_k
                    if tensor not in first_lr:
                        first_lr[tensor] = lr
                    mt_changed = tensor in last_lr_mt and last_lr_mt[tensor] != mt
                    uid_changed = tensor in last_lr_uid and last_lr_uid[tensor] != lr_uid
                    if mt_changed and uid_changed:
                        lr.preOps.append(LRIncOp(tensor=tensor, isUnrollSwap=True, unrollId=lr_uid))
                        lr_inc_tensors.add(tensor)
                    elif mt_changed:
                        lr.preOps.append(LRIncOp(tensor=tensor, unrollId=lr_uid))
                        lr_inc_tensors.add(tensor)
                    elif uid_changed:
                        lr.preOps.append(LRIncOp(tensor=tensor, isUnrollSwap=True, unrollId=lr_uid))
                    last_lr[tensor] = lr
                    last_lr_mt[tensor] = mt
                    last_lr_uid[tensor] = lr_uid
                for gr in slot.grs:
                    tensor = gr.tensor
                    uid = gr.unrollId
                    mt = gr.mtIteration
                    key = (tensor, uid)
                    last_gr[key] = gr
                    if not multiDU and not self._is_dtv_ring_tensor(tensor):
                        if key in last_gr_mt:
                            prev_mt = last_gr_mt[key]
                        else:
                            prev_mt = 0
                        if prev_mt != mt:
                            if gr.tiles.tileId_start == 0:
                                inc = GRIncOp(tensor=tensor, unrollId=uid)
                                if (self.config.uniformPgrEpoch
                                        and previous_partition_last_gr is not None):
                                    previous_partition_last_gr.postOps.append(inc)
                                else:
                                    gr.preOps.append(inc)
                    last_gr_mt[key] = mt
                    this_partition_last_gr = gr
            if this_partition_last_gr is not None:
                previous_partition_last_gr = this_partition_last_gr

        if multiDU:
            for (tensor, uid), gr in last_gr.items():
                gr.postOps.append(GRIncOp(tensor=tensor, unrollId=uid))

        # The late ring reads DepthU u + mtIteration through a byte offset from the SRD of DepthU u, so its one
        # advance per body comes after every load of the body.
        for tensor in self.config.dtvTensors if self.config.dtvRing else ():
            last = max((gr for slot in self._partitions[0] for gr in slot.grs if gr.tensor == tensor),
                       key=lambda gr: (gr.subIterK_slot, self._gr_sort_key(gr)))
            last.postOps.append(GRIncOp(tensor=tensor, unrollId=last.unrollId))

        # ---- LR buffer-swap placement (keyed off plr, NOT pgr) ----
        # plr==0 (single operand set): the read has no double buffer, so the
        #   LDS-read-offset swap must happen AFTER the read (postOp on the last
        #   LR). Each iteration reads its own buffer, consumes it via MFMA, then
        #   advances the read pointer for the next iteration.
        # plr>=1 (double-buffered reads): the swap happens BEFORE the read
        #   (preOp on the first LR) so the read prefetches the next buffer while
        #   MFMA consumes the operands read in the previous iteration.
        if self.config.lrLookahead == 0:
            for tensor in self._LR_GR_ORDER:
                if tensor not in last_lr or tensor not in last_lr_mt:
                    continue
                if tensor in self.config.doubleBufferTensors:
                    # Double-buffered tensor: swap the LDS read offset BEFORE the
                    # read (preOp on the first LR) so this iteration prefetches
                    # the next buffer while MFMA consumes the previous set.
                    lr = first_lr[tensor]
                    first_uid = lr.tiles.subIterK_start // self._per_uid_k(tensor)
                    lr.preOps.append(LRIncOp(tensor=tensor, unrollId=first_uid))
                else:
                    # Single operand set: swap AFTER the read (postOp).
                    last_lr[tensor].postOps.append(
                        LRIncOp(tensor=tensor, unrollId=last_lr_uid.get(tensor, 0)))
        else:
            for tensor, lr in first_lr.items():
                if tensor not in lr_inc_tensors:
                    # Dual-period MXFP8 scales use a SINGLE operand set read
                    # synchronously (read epoch N, compute, then advance), so the
                    # LDS read-offset swap must come AFTER the read — a postOp on
                    # the last scale LR — exactly like the plr==0 single-set path.
                    # Putting it before the read (preOp) would toggle the read
                    # pointer to the next epoch's LDS half before consuming the
                    # current epoch, reading one epoch too early.
                    if self.config.dualPeriodScale and tensor in ('SA', 'SB'):
                        last = last_lr[tensor]
                        last.postOps.append(
                            LRIncOp(tensor=tensor,
                                    unrollId=last_lr_uid.get(tensor, 0)))
                    else:
                        first_uid = lr.tiles.subIterK_start // self._per_uid_k(tensor)
                        lr.preOps.append(LRIncOp(tensor=tensor, unrollId=first_uid))

            if self._is_multi_du():
                for tensor, lr in first_lr.items():
                    per_uid_k = self._per_uid_k(tensor)
                    first_uid = lr.tiles.subIterK_start // per_uid_k
                    if first_uid != 0:
                        lr.preOps.insert(0, LRIncOp(tensor=tensor, isUnrollSwap=True, unrollId=first_uid))

        # ---- GR buffer-swap placement (keyed off pgr) ----
        # PGR=0 (no prefetch): the global load happens in-loop, so the GR write
        #   buffer swap is a postOp on the last GR.  PGR>=1 handles gr_inc via
        #   the MT-transition walk above (and the multiDU postOp path).
        if self.config.pgr == 0:
            last_gr_per_key = {}
            for slots in self._partitions:
                for slot in slots:
                    for gr in slot.grs:
                        last_gr_per_key[(gr.tensor, gr.unrollId)] = gr
            for (tensor, uid), gr in last_gr_per_key.items():
                if (tensor, uid) in last_gr_mt:
                    gr.postOps.append(GRIncOp(tensor=tensor, unrollId=uid))

        # GL2 prefetch: append increment + load ops after the last GR in
        # the schedule so they fire once per iteration after all GR_INCs.
        if self.config.pgl > 0:
            last_gr = None
            for slots in self._partitions:
                for slot in slots:
                    for gr in slot.grs:
                        last_gr = gr
            if last_gr is not None:
                last_gr.postOps.append(GL2PrefetchIncOp())
                last_gr.postOps.append(GL2PrefetchOp())

    # ── Group LR/GR chains ─────────────────────────────────────

    _TENSOR_ORDER = {'A': 0, 'B': 1, 'SA': 2, 'SB': 3}
    _LR_GR_ORDER = ['A', 'B', 'SA', 'SB']

    @staticmethod
    def _gr_sort_key(gr: GRPlacement) -> tuple:
        """Sort key for deterministic GR ordering within a subIterK slot.

        Priority (most significant first):
          1. MT iteration      — earlier MT loads first (n+1 before n+2)
          2. subIterK start    — lower min K first
          3. Tensor            — A, B, SA, SB (hardcoded order)
          4. Unroll id         — lower uid first
          5. Tile id start     — lower tile range first
        """
        return (gr.mtIteration,
                gr.tiles.subIterK_start,
                LogicalScheduler._TENSOR_ORDER[gr.tensor],
                gr.unrollId,
                gr.tiles.tileId_start)

    @staticmethod
    def _merge_preops(all_preops: List[List['BaseOp']],
                      lr_tensors: Optional[List[str]] = None) -> List['BaseOp']:
        """Merge preOps from multiple placements.

        Combines wait_gr/wait_gr_sync counts into a single BaseOp, deduplicates barrier ops
        (wait_lr_sync, wait_lr), and collects the rest.

        wait_gr merge: per tensor, take the strictest (min) count among ops that
        report a non-zero count for that tensor.  Zero on an LR's own tensor
        means "not waiting on this tensor" and must not erase another LR's
        non-zero requirement (e.g. LR A wait_gr B=8 must survive LR B B=0).
        Lower emitted vlcnt is a stricter drain (vmcnt(0) waits for all loads).
        """
        wait_gr_by_lr = []
        has_wait_gr_sync = False
        seen_wait_lr = False
        others = []
        for idx, preops in enumerate(all_preops):
            lr_tensor = lr_tensors[idx] if lr_tensors else None
            for op in preops:
                if isinstance(op, WaitGROp) and op.wait_gr_counts:
                    if op.has_sync:
                        has_wait_gr_sync = True
                    wait_gr_by_lr.append((op, lr_tensor))
                elif isinstance(op, WaitLROp):
                    if not seen_wait_lr:
                        seen_wait_lr = True
                        others.append(op)
                else:
                    others.append(op)
        result = []
        if wait_gr_by_lr:
            merged_counts = WaitGRCounts()
            if lr_tensors is None:
                wait_gr_ops_full = [op for op, _ in wait_gr_by_lr]
                for t in ('A', 'B', 'SA', 'SB'):
                    setattr(merged_counts, t,
                            min(getattr(op.wait_gr_counts, t) for op in wait_gr_ops_full))
                adjust = all(op.adjustVmcnt for op in wait_gr_ops_full)
            else:
                for t in ('A', 'B', 'SA', 'SB'):
                    vals = [
                        getattr(op.wait_gr_counts, t)
                        for op, _ in wait_gr_by_lr
                        if getattr(op.wait_gr_counts, t) > 0]
                    setattr(merged_counts, t, min(vals) if vals else 0)
                adjust = all(op.adjustVmcnt for op, _ in wait_gr_by_lr)
            # A full drain is the strictest possible wait, so if any merged LR
            # requested force_drain the merged op must also drain (otherwise the
            # min-count merge above would silently weaken it back to a partial
            # vmcnt and re-introduce the wrap-LR race).
            merged_force_drain = any(
                getattr(op, 'force_drain', False) for op, _ in wait_gr_by_lr)
            dynamic_ops = [
                op for op, _ in wait_gr_by_lr
                if op.wait_gr_counts_by_unroll is not None
            ]
            if len(dynamic_ops) > 1:
                raise ValueError(
                    "cannot merge multiple body-specific wait_gr frontiers")
            # The emitter reads the body-specific counts, so the merged wait
            # is still that frontier's.
            result.append(WaitGROp(wait_gr_counts=merged_counts,
                                   wait_gr_counts_by_unroll=(
                                       dynamic_ops[0].wait_gr_counts_by_unroll
                                       if dynamic_ops else None),
                                   has_sync=has_wait_gr_sync,
                                   adjustVmcnt=adjust,
                                   force_drain=merged_force_drain,
                                   halfOpener=(dynamic_ops[0].halfOpener
                                               if dynamic_ops else None)))
        result.extend(others)
        return result

    @pipeline_pass(Pass.GROUP_LR_GR)
    def group_lr_gr(self):
        """Group LR and GR placements into chains within each subIterK.

        Phase 1 — LR chain:
          Sort LRs by tensor order (A, B, SA, SB).  Build a dep chain so each
          LR depends on the previous one.  Merge all preOps onto the first LR
          (wait_gr counts are combined, other preOps are collected).

        Phase 2 — GR chain:
          Sort GRs by tensor order (A, B, SA, SB).  Build a dep chain.  If any
          GR originally had same-subIterK deps, replace the first GR's deps with
          a single dep on the last LR of the phase-1 chain.  Each GR keeps its
          own preOps; only redundant wait_lr_sync ops are removed (keep the
          first occurrence only).

        Phase 3 — Cross-group merge:
          If any LR has a dep on a GR in the same slot, merge the two chains
          into one: GR chain → LR chain (first LR points to last GR, LR's
          original GR dep is removed).  This avoids two nodes sharing the
          same parent.
        """

        order = self._LR_GR_ORDER

        for pi, slots in enumerate(self._partitions):
            for slot in slots:
                # ── Phase 1: LR chain ──
                ordered_lrs = sorted(
                    slot.lrs,
                    key=lambda lr: order.index(lr.tensor))

                if len(ordered_lrs) > 1:
                    # Merge preOps onto first LR
                    lr_tensors = ([lr.tensor for lr in ordered_lrs]
                                  if self._is_multi_du() else None)
                    merged = self._merge_preops(
                        [lr.preOps for lr in ordered_lrs],
                        lr_tensors)
                    ordered_lrs[0].preOps = merged
                    for lr in ordered_lrs[1:]:
                        lr.preOps = []

                    # Build chain: each LR depends on the previous
                    for i in range(1, len(ordered_lrs)):
                        ordered_lrs[i].deps = [
                            Dep(ref=ordered_lrs[i - 1], mt_offset=0)]

                last_lr = ordered_lrs[-1] if ordered_lrs else None

                # ── Phase 2: GR chain ──
                ordered_grs = sorted(
                    slot.grs,
                    key=self._gr_sort_key)

                if len(ordered_grs) > 1:
                    # Check if any GR has same-subIterK deps
                    any_deps = any(gr.deps for gr in ordered_grs)

                    # Remove redundant wait_lr_sync (keep only the first)
                    kept_wait = None
                    for gr in ordered_grs:
                        waits = [op for op in gr.preOps if isinstance(op, WaitLROp) and op.has_sync]
                        if not waits:
                            continue
                        if kept_wait is None:
                            kept_wait = waits[0]
                            continue
                        # The kept wait stands for the dropped one too.
                        known = {id(lr) for lr in kept_wait.collisions}
                        kept_wait.collisions += [lr for lr in waits[0].collisions if id(lr) not in known]
                        gr.preOps = [op for op in gr.preOps if op is not waits[0]]

                    # First GR: if any GR had deps, point to last LR
                    if any_deps and last_lr is not None:
                        ordered_grs[0].deps = [
                            Dep(ref=last_lr, mt_offset=0)]
                    else:
                        ordered_grs[0].deps = []

                    # Build chain: each GR depends on the previous
                    for i in range(1, len(ordered_grs)):
                        ordered_grs[i].deps = [
                            Dep(ref=ordered_grs[i - 1], mt_offset=0)]
                elif len(ordered_grs) == 1:
                    # Single GR: still consolidate dep to last LR if it had deps
                    if ordered_grs[0].deps and last_lr is not None:
                        ordered_grs[0].deps = [
                            Dep(ref=last_lr, mt_offset=0)]

                # ── Phase 3: Cross-group merge ──
                # If any LR depends on a GR in this slot, merge into one
                # chain: GR_group → LR_group to avoid shared parents.
                if ordered_grs and ordered_lrs:
                    slot_gr_set = set(id(gr) for gr in ordered_grs)
                    lr_has_gr_dep = any(
                        any(id(d.ref) in slot_gr_set for d in lr.deps)
                        for lr in ordered_lrs if lr.deps)
                    if lr_has_gr_dep:
                        last_gr = ordered_grs[-1]
                        # Clear LR deps that point to GRs in this slot
                        for lr in ordered_lrs:
                            lr.deps = [d for d in lr.deps
                                       if id(d.ref) not in slot_gr_set]
                        # First LR points to last GR
                        ordered_lrs[0].deps = [
                            Dep(ref=last_gr, mt_offset=0)]

                # ── Phase 4: Consolidate MFMA deps ──
                # After chaining, MFMA only needs the tail of its dep chain.
                if slot.mfma and last_lr is not None:
                    slot_lr_set = set(id(lr) for lr in ordered_lrs)
                    lr_deps = [d for d in slot.mfma.deps
                               if id(d.ref) in slot_lr_set]
                    if len(lr_deps) > 1:
                        other_deps = [d for d in slot.mfma.deps
                                      if id(d.ref) not in slot_lr_set]
                        slot.mfma.deps = other_deps + [
                            Dep(ref=last_lr, mt_offset=lr_deps[0].mt_offset)]


    @pipeline_pass(Pass.REMOVE_WAIT_LR_SYNC)
    def remove_unnecessary_wait_lr_sync(self):
        """Remove redundant wait_lr_sync from GRs after grouping.
        Given that we always use wait_lr cnt=0, grouping can guarantee future wait_lr_sync.

        A GR's wait_lr_sync is unnecessary when:
          1. The GR has no same-subIterK deps (deps is empty after grouping)
          2. The previous subIterK's GRs already have a wait_lr_sync
          3. That previous wait_lr_sync is ordered after all LRs in the
             previous subIterK (the GR has deps on the LR chain)

        In that case, all prior LR reads were already synced by the previous
        subIterK's barrier, and the current GR doesn't conflict with any LRs
        in its own subIterK, so the second wait_lr_sync is redundant.

        Finally, any remaining wait_lr_sync on a GR with no deps is downgraded
        to just sync — the wait_lr is already guaranteed by the MFMA op in the
        same subIterK. A half opener that sits on a local read is downgraded
        the same way when the slot's MFMA waits itself and reads nothing the
        slot issues.
        """

        if self.config.lrLookahead >= 2:
            # A counted wait only covers the reads it names, so a barrier an
            # earlier GR passed says nothing about this GR's collision, and a
            # GR keeps its own full wait.  An earlier wait lgkmcnt(c1) and its
            # barrier do cover a later lgkmcnt(c2) when c2 >= c1 plus the LDS reads
            # issued in between, but the slot placer, not this pass, fixes where the
            # wait, the barrier and those reads land, so that cannot be shown here.
            return
        for pi, slots in enumerate(self._partitions):
            for si, slot in enumerate(slots):
                if not slot.grs:
                    continue
                first_gr = slot.grs[0]
                has_wait_lr_sync = any(
                    isinstance(op, WaitLROp) and op.has_sync for op in first_gr.preOps)
                if not has_wait_lr_sync:
                    continue
                has_deps = bool(first_gr.deps)
                if has_deps:
                    continue
                # Check previous subIterK in the same partition
                if si == 0:
                    continue
                prev_slot = slots[si - 1]
                if not prev_slot.grs:
                    continue
                prev_first_gr = prev_slot.grs[0]
                prev_has_wait_lr_sync = any(
                    isinstance(op, WaitLROp) and op.has_sync for op in prev_first_gr.preOps)
                prev_deps_on_lrs = bool(prev_first_gr.deps)
                if prev_has_wait_lr_sync and prev_deps_on_lrs:
                    first_gr.preOps = [
                        op for op in first_gr.preOps
                        if not (isinstance(op, WaitLROp) and op.has_sync)]

        # Downgrade remaining wait_lr_sync → sync on GRs with no LR deps.
        # The MFMA in the same subIterK already ensures wait_lr.
        for pi, slots in enumerate(self._partitions):
            for slot in slots:
                for gr in slot.grs:
                    if not any(isinstance(op, WaitLROp) and op.has_sync for op in gr.preOps):
                        continue
                    has_lr_dep = False
                    node = gr
                    while node and node.deps:
                        ref = node.deps[0].ref
                        if isinstance(ref, LRPlacement):
                            has_lr_dep = True
                            break
                        node = ref
                    if has_lr_dep:
                        continue
                    gr.preOps = [
                        SyncOp() if (isinstance(op, WaitLROp) and op.has_sync) else op
                        for op in gr.preOps]

        # The same for a half opener that sits on a local read: its drain goes
        # when the slot's MFMA waits for the local reads itself and reads
        # nothing this slot issues. The half scheduler puts the opener behind
        # that MFMA, so the MFMA's wait has already retired every read ahead
        # of the barrier. An MFMA that reads one of the slot's own reads
        # waits behind the opener instead, and the drain stays.
        for slots in self._partitions:
            for slot in slots:
                host = slot.lrs[0] if slot.lrs else None
                if host is None or not any(
                        isinstance(op, WaitGROp) and op.halfOpener is not None
                        for op in host.preOps):
                    continue
                mfma = slot.mfma
                if mfma is None or not any(
                        isinstance(op, WaitLROp) for op in mfma.preOps):
                    continue
                if any(isinstance(d.ref, LRPlacement) for d in mfma.deps):
                    continue
                host.preOps = [
                    SyncOp() if (isinstance(op, WaitLROp) and op.has_sync) else op
                    for op in host.preOps]


    @pipeline_pass(Pass.REMOVE_WAIT_GR_SYNC)
    def remove_unnecessary_wait_gr_sync(self):
        """Remove redundant wait_gr_sync on interior partition subIterK=1 slots.

        In multi-partition configs, inflight GR from partition pi's s1 is
        drained by partition (pi+1)'s s0 wait_gr before that partition's
        ds_reads.  Baseline kernels only retain wait_gr at s1 on the last
        partition (wrap to the next MacroTile iteration).
        """

        if not self._is_multi_du() or self.config.numPartitions <= 1:
            return

        last_pi = self.config.numPartitions - 1
        for pi, slots in enumerate(self._partitions):
            for si, slot in enumerate(slots):
                if si == 0 or pi == last_pi:
                    continue
                for lr in slot.lrs:
                    lr.preOps = [
                        op for op in lr.preOps
                        if not isinstance(op, WaitGROp)]


    def _split_deps(self, deps: List[Dep], consumer_pi: int,
                    consumer_slot: int) -> Tuple[List[Dep], List[Dep]]:
        """Split deps into same-subIterK and cross-subIterK lists.

        A dep is "same subIterK" if mt_offset == 0 AND the producer is in the
        same partition and same subIterK slot as the consumer.
        """
        same, cross = [], []
        for dep in deps:
            if (dep.mt_offset == 0 and
                    dep.ref.partition == consumer_pi and
                    dep.ref.subIterK_slot == consumer_slot):
                same.append(dep)
            else:
                cross.append(dep)
        return same, cross

    @pipeline_pass(Pass.EMIT)
    def emit(self) -> EmittedSchedule:
        """Convert placements into EmittedModule chains per partition per subIterK.

        Returns [partition][subIterK][EmittedModule].

        Each subIterK list contains:
          - Primary modules (MFMA, LRs, GRs)
          - Dependency modules (wait_gr, wait_lr, sync, lr_inc, gr_inc)
            emitted from preOps, chained via before-links

        The before-link topology:
          - wait_gr is standalone (no incoming before-link), but later deps chain from it
          - WaitGROp with has_sync expands to two modules: wait_gr then sync
          - WaitLROp with has_sync expands to two modules: wait_lr then sync
          - Same-subIterK Dep deps become ordering constraints (no new module)
        """

        self._attach_scale_fix_ops()

        all_partitions = []
        for pi, slots in enumerate(self._partitions):
            partition_emitted = []
            for slot in slots:
                emitted: List[EmittedModule] = []
                placement_to_id = {}

                def add(source: Emittable) -> int:
                    mid = len(emitted)
                    emitted.append(EmittedModule(moduleId=mid, source=source))
                    return mid

                def setBefore(moduleId: int, beforeId: int) -> None:
                    if beforeId is None or beforeId == moduleId:
                        return
                    cur = emitted[moduleId].before
                    if cur is None:
                        emitted[moduleId].before = beforeId
                        return
                    assert cur == beforeId, \
                        f"EmittedModule {moduleId} has multiple before deps: {cur} and {beforeId}"

                # Step 1: emit primary modules
                placements = []
                if slot.mfma:
                    placements.append(slot.mfma)
                for lr in slot.lrs:
                    placements.append(lr)
                for gr in slot.grs:
                    placements.append(gr)

                placement_tail_id = {}
                for placement in placements:
                    mid = add(placement)
                    placement_to_id[id(placement)] = mid
                    placement_tail_id[id(placement)] = mid

                # Step 1b: add postOps and update tail ids so that
                # deps on a placement with postOps resolve to the last postOp.
                for placement in placements:
                    if not placement.postOps:
                        continue
                    curId = placement_to_id[id(placement)]
                    postPrevId = curId
                    for postOp in placement.postOps:
                        postId = add(postOp)
                        setBefore(postId, postPrevId)
                        postPrevId = postId
                    placement_tail_id[id(placement)] = postPrevId

                # Step 2: wire before-chains from preOps + deps
                for placement in placements:
                    curId = placement_to_id[id(placement)]
                    prevId = None
                    lastDepId = None
                    firstPreOpId = None

                    # preOps
                    for preOp in placement.preOps:
                        if isinstance(preOp, WaitGROp):
                            depId = add(preOp)
                            prevId = depId
                            if firstPreOpId is None:
                                firstPreOpId = depId
                            if preOp.has_sync:
                                depId = add(SyncOp())
                                setBefore(depId, prevId)
                                prevId = depId
                                lastDepId = depId
                            continue
                        elif isinstance(preOp, WaitLROp) and preOp.has_sync:
                            depId = add(WaitLROp(counted=preOp.counted, collisions=preOp.collisions))
                            setBefore(depId, prevId)
                            prevId = depId
                            lastDepId = depId
                            if firstPreOpId is None:
                                firstPreOpId = depId
                            depId = add(SyncOp())
                            setBefore(depId, prevId)
                            prevId = depId
                            lastDepId = depId
                            continue
                        else:
                            depId = add(preOp)
                            setBefore(depId, prevId)
                            prevId = depId
                            lastDepId = depId
                            if firstPreOpId is None:
                                firstPreOpId = depId

                    # deps (same-subIterK Deps — ordering constraints)
                    # Wire dep refs as roots of the preOp chain so the
                    # dependency is not lost when preOps are present.
                    for dep in placement.deps:
                        ref_id = placement_tail_id.get(id(dep.ref))
                        if ref_id is not None:
                            if firstPreOpId is not None:
                                setBefore(firstPreOpId, ref_id)
                            else:
                                prevId = ref_id

                    # Final link: primary module points to last dep
                    if lastDepId is not None:
                        setBefore(curId, lastDepId)
                    elif prevId is not None:
                        setBefore(curId, prevId)

                partition_emitted.append(emitted)
            all_partitions.append(partition_emitted)

        self._emitted = all_partitions
        return all_partitions

    def _attach_scale_fix_ops(self):
        """Put the fix-up of every group-read scale register in front of the first MFMA that uses it.

        A read event is every local read of one scale tensor issued in one slot
        for one macro-tile iteration.  It covers the whole dimension or, for
        "perm" on a dimension the schedule reads in pieces, one piece that
        starts at an even tile.  A schedule whose events are anything else is
        recorded in scaleSchemeUnserved and gets no op.
        """
        cfg = self.config
        for slots in self._partitions:
            for slot in slots:
                if slot.mfma:
                    slot.mfma.preOps = [op for op in slot.mfma.preOps
                                        if not isinstance(op, ScaleFixOp)]
        # The marks of an earlier run of this pass go with its ops; those of the
        # register assignment stay.
        self.scaleSchemeUnserved -= self._scaleFixUnserved
        self._scaleFixUnserved = set()
        if not cfg.scaleGroupReadTensors:
            return
        marked = set(self.scaleSchemeUnserved)
        fixes = {}       # (pi, slot index) -> {tensor: [fix-ups per unroll]} (see ScaleFixOp.fixes)
        waitAt = set()   # first consumer of each event with a fix-up
        if cfg.tailOwnTiles or cfg.spanNgllMerge:
            # The four-deep tail primes its registers from a separate read pass.
            self.scaleSchemeUnserved.update(cfg.scaleGroupReadTensors)
        else:
            events = self._scale_read_events()
            if cfg.dualPeriodScale:
                # A "perm" tensor that prefetches its entry scales reads one epoch in two
                # events: the entry registers in the body before (mtIteration 1) and the
                # rest at the epoch start.  The fix-ups chain through all of its registers,
                # so the two are one event, placed from the epoch start.
                merged = {}
                for event, lrs in events.items():
                    if event[0] in cfg.scalePermTensors:
                        merged.setdefault(event[0], []).append((event, lrs))
                for tensor, parts in merged.items():
                    if len(parts) > 1:
                        for event, _ in parts:
                            del events[event]
                        start = [event for event, _ in parts if event[3] == 0]
                        if len(start) == 1:
                            events[start[0]] = [lr for _, lrs in parts for lr in lrs]
            for event, lrs in events.items():
                if not self._place_scale_event_fixes(event, lrs, fixes, waitAt):
                    self.scaleSchemeUnserved.add(event[0])
            self.scaleSchemeUnserved.update(set(cfg.scaleGroupReadTensors) - {event[0] for event in events})
        self._scaleFixUnserved = self.scaleSchemeUnserved - marked
        if self.scaleSchemeUnserved:
            return
        for pi, si in sorted(waitAt):
            mfma = self._partitions[pi][si].mfma
            if not any(isinstance(op, WaitLROp) for op in mfma.preOps):
                mfma.preOps.append(WaitLROp(counted=cfg.lrLookahead >= 2))
        for (pi, si), tensorFixes in fixes.items():
            self._partitions[pi][si].mfma.preOps.append(ScaleFixOp(fixes=tensorFixes))

    def _scale_read_events(self) -> dict:
        """{(tensor, partition, slot, mtIteration, k start, k end): [the event's LR placements]} of the group-read scale tensors."""
        events = {}
        for slots in self._partitions:
            for slot in slots:
                for lr in slot.lrs:
                    if lr.tensor in self.config.scaleGroupReadTensors:
                        key = (lr.tensor, lr.partition, lr.subIterK_slot, lr.mtIteration,
                               lr.tiles.subIterK_start, lr.tiles.subIterK_end)
                        events.setdefault(key, []).append(lr)
        return events

    def _scale_event_piece(self, tensor, covered, numTiles):
        """What an event that reads tiles `covered` fixes up: (anything?, end of its piece or None), or None when the schedule does not serve it.

        "modtile": the pairs need no fix-up and never cross a partition (even
        partition sizes); only the event that reads the mod tile is fixed up.
        "perm" on a dimension read in pieces: a piece is a run of tiles that
        starts at an even tile.  The last piece (odd, it ends the dimension) is
        fixed up like a whole dimension.  Every other piece ends at an even
        tile, and for a wave that starts mid-group its last tile sits in the
        dword of the group behind the piece: the piece's reads fetch that
        dword as well, into the register of its last (odd) tile
        (MFMASchedulerConfig.scalePieceEndTiles), and the fix-up of the last
        pair register takes it from there.
        """
        cfg = self.config
        whole = set(range(numTiles))
        if covered == whole:
            return True, None
        if tensor in cfg.scaleModTensors:
            if any(t % SCALE_SUBTILES_PER_GROUP and t - 1 not in covered for t in covered):
                return None
            return numTiles - 1 in covered, None
        lo, hi = min(covered), max(covered) + 1
        if covered != set(range(lo, hi)) or lo % SCALE_SUBTILES_PER_GROUP \
                or (hi < numTiles and (hi % SCALE_SUBTILES_PER_GROUP or hi - lo < SCALE_SUBTILES_PER_GROUP)):
            return None
        if hi < numTiles and hi - 1 not in cfg.scalePieceEndTiles(tensor):
            return None
        return True, hi

    def _scale_event_consumers(self, event) -> list:
        """Positions (partition, slot) of the MFMA blocks an event feeds, in body order.

        Found from the placements rather than from the MFMA deps, which keep
        one producer per tensor only.  An event for the current iteration
        (mtIteration 0) is consumed from its own slot on (plr=0: a read sits in
        its consumer's slot) or from the next slot on (plr=1: slot order is
        MFMA, LR); an event for the next iteration is consumed from the top of
        the next body, so its ops land in that body and the copies derived from
        it (NGLL, NLL) keep them.
        """
        _, epi, eslot, mt, k0, k1 = event
        # The plr==0 / plr==1 rule below is the lookahead d=0 / d=1 case.
        plr = self.config.plr
        consumers = []
        for pi, slots in enumerate(self._partitions):
            for si, slot in enumerate(slots):
                if slot.mfma is None or not (k0 <= slot.mfma.subIterK < k1):
                    continue
                pos, epos = (pi, si), (epi, eslot)
                if mt == 0:
                    feeds = pos >= epos if plr == 0 else pos > epos
                else:
                    feeds = True if plr == 0 else pos <= epos
                if feeds:
                    consumers.append(pos)
        return sorted(consumers)

    def _place_scale_event_fixes(self, event, lrs, fixes, waitAt) -> bool:
        """Add the fix-ups of one read event to `fixes` and its first consumer to `waitAt`; False when the schedule does not serve the event."""
        cfg = self.config
        tensor, _, _, mt, _, _ = event
        # the epoch-start event of a "perm" tensor, joined with its entry scales (_attach_scale_fix_ops)
        prefetched = cfg.dualPeriodScale and any(lr.mtIteration != mt for lr in lrs)
        numTiles = cfg.numMFMATilesM if tensor == 'SA' else cfg.numMFMATilesN
        covered = set()
        for lr in lrs:
            covered.update(lr.tiles.tileId_list)
        piece = self._scale_event_piece(tensor, covered, numTiles)
        if piece is None:
            return False
        fixesAny, pieceEnd = piece
        if not fixesAny:
            return True
        if mt not in (0, 1) or (cfg.dualPeriodScale and mt != 0):
            return False
        consumers = self._scale_event_consumers(event)
        if not consumers:
            return False

        def tilesOf(pos):
            mfma = self._partitions[pos[0]][pos[1]].mfma
            return set((mfma.tileA if tensor == 'SA' else mfma.tileB).tileId_list)

        numUnroll = len(lrs[0].vgpr_tile_map)
        regsPerUnroll = []
        for ui in range(numUnroll):
            regs = {}
            for lr in lrs:
                regs.update(lr.vgpr_tile_map[(ui - lr.mtIteration) % numUnroll])
            regsPerUnroll.append(regs)
        srcOnly = pieceEnd is not None and pieceEnd < numTiles
        # The pair registers of the event, by their even tile, in tile order.
        evens = [t for t in range(0, numTiles, SCALE_SUBTILES_PER_GROUP) if t in regsPerUnroll[0]]
        if any([t for t in range(0, numTiles, SCALE_SUBTILES_PER_GROUP) if t in regs] != evens for regs in regsPerUnroll) \
                or (srcOnly and any(pieceEnd - 1 not in regs for regs in regsPerUnroll)):
            return False
        if tensor in cfg.scaleModTensors:
            # only the mod tile (the last one) has a parity to resolve
            fixed = [(len(evens) - 1, evens[-1], evens[-1])]
        else:
            # (index, even tile of the register, tile whose register is the source)
            fixed = [(i, t, evens[i + 1] if i + 1 < len(evens) else (pieceEnd - 1 if srcOnly else t))
                     for i, t in enumerate(evens)]
        # Each register is fixed at the first MFMA that uses one of its two
        # tiles.  Its source is the next register as read, so it also has to
        # come no later than that one's fix-up: walk the pairs from the last
        # one down.
        #
        # No wait is added there.  Every read of the event is issued before the
        # wait of the event's first consumer (which has a WaitLROp or gets one,
        # see waitAt) and that wait is for all local reads in flight, so from
        # that MFMA on the dwords are in their registers; every other consumer
        # comes after it in the body.  (An event joined with its entry scales
        # is the exception; see `prefetched` below.)
        where = {}
        for i, t, _ in reversed(fixed):
            use = next((pos for pos in consumers if tilesOf(pos) & {t, t + 1}), None)
            if use is None:
                return False
            # The MFMAs must read the registers the event wrote.
            useMap = self._partitions[use[0]][use[1]].mfma.vgpr_tile_maps[tensor]
            if any(useMap[ui].get(t, regs[t]) != regs[t] for ui, regs in enumerate(regsPerUnroll)):
                return False
            where[i] = min(use, where[i + 1]) if i + 1 in where else use
        placed = {}
        for i, t, src in fixed:
            placed.setdefault(where[i], []).append((i, t, src))
        if any(tensor in fixes.get(pos, {}) for pos in placed):
            # Two events of one tensor landing on the same MFMA would have to
            # be told apart by register set; not needed by any schedule.
            return False
        for pos, group in placed.items():
            fixes.setdefault(pos, {})[tensor] = [[(i, regs[t], regs[src]) for i, t, src in group]
                                                 for regs in regsPerUnroll]
        waitAt.add(consumers[0])
        if prefetched:
            # The epoch-start reads are no longer all ahead of the first consumer's wait:
            # they take MFMA gaps behind it, so every MFMA with a fix-up waits.
            waitAt.update(placed)
        return True

    def build(self, *, stop_after: Optional[Pass] = None) -> Union[
            LogicalSchedule, AnnotatedSchedule, AugmentedSchedule, EmittedSchedule]:
        """Execute the full scheduling pipeline sequentially.

        Args:
            stop_after: If given, stop after the named pass and return early.
                Used by tests to run the pipeline up to a specific stage.
        """
        if stop_after is not None and stop_after not in Pass.pipeline():
            raise ValueError(f"invalid stop_after: {stop_after!r}")
        for pass_enum in Pass.pipeline():
            getattr(self, self._PASS_METHODS[pass_enum])()
            if stop_after == pass_enum:
                if pass_enum == Pass.EMIT:
                    return self._emitted
                return self._partitions
        return self._emitted

    # ── Loop variant derivation ────────────────────────────

    @staticmethod
    def _rewire_before(emitted: List[EmittedModule],
                       removed_ids: set) -> List[EmittedModule]:
        """Rewire before-links that point to removed modules.

        If em.before points to a removed module, follow that module's own
        before link until we find a non-removed module (or None).
        """
        id_to_em = {em.moduleId: em for em in emitted}
        for em in emitted:
            if em.moduleId in removed_ids:
                continue
            b = em.before
            while b is not None and b in removed_ids:
                b = id_to_em[b].before
            em.before = b
        return [em for em in emitted if em.moduleId not in removed_ids]

    def build_ngll(self, first: bool = False) -> EmittedSchedule:
        """NGLL (No Global Load Loop): mainloop without GR(n+pgr), GR_INC.

        WaitGR inflight counts are zeroed since the NGLL issues no GRs, except
        a half-disjoint body's first-half opener (_keepsNgllOpenerCount).

        With PGR=3 the loop ends in two such bodies.  The first still has the
        next macro tile's loads in flight when it reads, so its waits let one
        macro tile of loads stay outstanding, and it leaves the GR_INC to the
        second, which is the only one that has to take the SRD and the LDS
        write to where the tail expects them.  ``first`` selects that first
        body; ``build_ngll()`` is the one body of PGR=2 and the last of PGR=3.
        """
        assert self._emitted is not None, "call build() first"
        pgr = self.config.pgr
        assert pgr == 3 or not first, "only PGR=3 has two NGLL bodies"

        if pgr in (0, 1):
            self._ngll_emitted = [[[]]]
            return self._ngll_emitted

        keepOpener = self._keepsNgllOpenerCount()
        ngll = []
        for partition_emitted in self._emitted:
            part_ngll = []
            for emitted in partition_emitted:
                new_emitted = copy.deepcopy(emitted)
                removed = set()
                for em in new_emitted:
                    src = em.source
                    if em.opType == 'gr' and src.mtIteration == pgr:
                        removed.add(em.moduleId)
                    elif em.opType in ('gl2_prefetch', 'gl2_prefetch_inc'):
                        removed.add(em.moduleId)
                    elif em.opType == 'gr_inc' and first and not self._is_dtv_ring_tensor(src.tensor):
                        removed.add(em.moduleId)
                    elif em.opType == 'wait_gr':
                        if keepOpener and getattr(src, 'halfOpener', None) == 0:
                            continue
                        if src.wait_gr_counts is not None:
                            src.wait_gr_counts = (WaitGRCounts(use_num_gr_total=True) if first
                                                  else WaitGRCounts())
                            src.wait_gr_counts_by_unroll = None
                part_ngll.append(self._rewire_before(new_emitted, removed))
            ngll.append(part_ngll)

        if first:
            self._ngll_first_emitted = ngll
        else:
            self._ngll_emitted = ngll
        return ngll

    def _reanchor_dtv_ring_inc(self, emitted: List[EmittedModule], removed: set):
        """Keep the late ring's SRD advance behind the last load of its tensor that is left in the body.

        The advance follows the body's last load, which the NLL drops with the next DepthU's loads, and the
        loads of this DepthU that remain must still read the SRD before it moves.
        """
        for em in emitted:
            if em.opType != 'gr_inc' or not self._is_dtv_ring_tensor(em.source.tensor) or em.before not in removed:
                continue
            left = [other for other in emitted if other.opType == 'gr' and other.source.tensor == em.source.tensor
                    and other.moduleId not in removed]
            if left:
                em.before = max(left, key=lambda other: self._gr_sort_key(other.source)).moduleId

    def _keepsNgllOpenerCount(self) -> bool:
        """True when the NGLL can open its first half with the mainloop's count.

        That count leaves the previous body's GRs in flight: they fill the NLL's
        tile, which the NGLL first reads behind its second-half opener, and that
        opener still drains. NGLL_C{ui} is populated at the unroll the body after
        mainloop copy ui uses, so each exit path sees its own copy's loads. The
        preloop's skip to NGLL enters at unroll 0 with the MT1 loads in flight;
        the count must not exceed them, or an MT0 load could stay outstanding.
        """
        if not self.halfDisjoint:
            return False
        bound = self._preloopNgllInflight
        if bound is None:
            return False
        openers = [em.source
                   for partition_emitted in self._emitted
                   for emitted in partition_emitted
                   for em in emitted
                   if em.opType == 'wait_gr'
                   and getattr(em.source, 'halfOpener', None) == 0]
        if len(openers) != 1 or openers[0].force_drain:
            return False
        opener = openers[0]
        counts = (opener.wait_gr_counts_by_unroll[0]
                  if opener.wait_gr_counts_by_unroll else opener.wait_gr_counts)
        if counts is None or counts.use_num_gr_total or counts.use_gr_placement_counts:
            return False
        return all(getattr(counts, t) <= getattr(bound, t)
                   for t in ('A', 'B', 'SA', 'SB'))

    def build_nll(self, dropRedundantSync: bool = False,
                  keepLastSync: bool = True) -> EmittedSchedule:
        """NLL (No Load Loop): mainloop without GR, LR(n+1), GR_INC, LR_INC,
        WaitGR(n+1)+Sync. Keeps LR(n), MFMAs, WaitGR(n). WaitGR counts are
        zeroed only when no LR(n) remains in the last subIterK slot.

        ``dropRedundantSync`` drops the barriers that survive on those zeroed
        WaitGRs, keeping only the last one in the body. A WaitGR carries a
        barrier because an LR reading LDS needs every *other* wave's loads to
        have landed, which vmcnt cannot say. Strip the GRs and that hazard goes
        with them: the counts are zeroed right below precisely because nothing
        is in flight any more, and the body issues no load that could refill a
        buffer. The barrier is then asserting a fact already established before
        the body was entered.

        The last one stays. It is not doing the WaitGR's job -- it is the only
        thing standing between this body's final LDS read and the next macro
        tile's global reads, which overwrite that buffer. The preloop cannot
        cover that: its barrier sits after its GRs, not before them.

        ``keepLastSync=False`` drops that one too, for the caller who can show
        another barrier already sits between the body and the re-entry. It is
        the caller's obligation to show it, not this function's.

        Off by default. The split NLL reaches its barriers with the NGLL's
        loads still in flight behind it, so the same argument needs checking
        there separately; only the four-deep tail asks for this today.
        """
        assert self._emitted is not None, "call build() first"

        if self.config.pgr == 0:
            self._nll_emitted = [[[]]]
            return self._nll_emitted

        # (partition index, new_emitted, removed) in emission order, so the
        # "keep the last barrier" decision below can see the whole body.
        pending: List[Tuple[int, list, set]] = []
        numK = self.config.numSubIterK
        for pi, partition_emitted in enumerate(self._emitted):
            for k, emitted in enumerate(partition_emitted):
                new_emitted = copy.deepcopy(emitted)
                removed = set()

                for em in new_emitted:
                    src = em.source
                    if em.opType == 'gr':
                        # The late ring still fills the windows of this DepthU, but not the next one's.
                        if not (self._is_dtv_ring_tensor(src.tensor) and src.mtIteration == 0):
                            removed.add(em.moduleId)
                    elif em.opType == 'lr' and src.mtIteration == 1:
                        removed.add(em.moduleId)
                    elif (em.opType == 'gr_inc' and self.config.pgr >= 2
                          and not self._is_dtv_ring_tensor(src.tensor)):
                        # PGR>=2: NGLL already swapped LW via its kept gr_inc,
                        # so NLL must drop gr_inc to avoid swapping it back.
                        # PGR=1: keep gr_inc — it advances SRD + swaps LW for
                        # tail entry (PRELOOP's single GR did neither).
                        removed.add(em.moduleId)
                    elif (em.opType == 'lr_inc' and not src.isUnrollSwap
                          and self._is_multi_du()):
                        # Only multi-DU drops the MT-transition lr_inc in the NLL;
                        # single-DU PGR=2 keeps lr_inc (gr_inc is still dropped).
                        removed.add(em.moduleId)
                    elif em.opType in ('gl2_prefetch', 'gl2_prefetch_inc'):
                        removed.add(em.moduleId)

                self._reanchor_dtv_ring_inc(new_emitted, removed)
                has_lr = any(em.opType == 'lr' and em.moduleId not in removed
                             for em in new_emitted)

                # GR path is removed in NLL — no new global loads are in flight.
                for em in new_emitted:
                    if em.opType == 'wait_gr' and em.moduleId not in removed:
                        em.source.wait_gr_counts = WaitGRCounts()
                        em.source.wait_gr_counts_by_unroll = None

                # Find Sync modules paired with removed wait_gr
                for em in new_emitted:
                    if em.opType == 'sync' and em.before is not None \
                            and em.before in removed:
                        removed.add(em.moduleId)

                # Remove WaitLR if no LR remains in this subIterK
                # but keep WaitLR ops that non-removed modules depend on
                # (e.g. MFMAs waiting for LRs issued in a previous subIterK)
                if not has_lr:
                    depended_on = {em.before for em in new_emitted
                                   if em.moduleId not in removed
                                   and em.before is not None}
                    for em in new_emitted:
                        if em.opType == 'wait_lr' \
                                and em.moduleId not in depended_on:
                            removed.add(em.moduleId)

                pending.append((pi, new_emitted, removed))

        if dropRedundantSync:
            survivors = [
                (idx, em)
                for idx, (_, new_emitted, removed) in enumerate(pending)
                for em in new_emitted
                if em.opType == 'sync' and em.moduleId not in removed
            ]
            for idx, em in (survivors if not keepLastSync else survivors[:-1]):
                pending[idx][2].add(em.moduleId)

        nll: EmittedSchedule = []
        for pi, new_emitted, removed in pending:
            while len(nll) <= pi:
                nll.append([])
            nll[pi].append(self._rewire_before(new_emitted, removed))

        self._nll_emitted = nll
        return nll

    def _tailLastSyncIsCovered(self) -> bool:
        """Is the four-deep body's last barrier already covered by a later one?

        build_nll keeps that barrier to separate the body's final LDS read from
        the next macro tile's global reads. When the body is followed by the
        fused store, GlobalWriteBatch.emit's own barrier at the end of the arm
        separates the same two things a whole store later, and every path out
        crosses it, so keeping both is a redundant drain.

        The conditions below are the ones GlobalWriteBatch.emit tests, minus
        the bias disjunct: it keys on states.useBias, which is not derivable
        here, whereas UseScaleAlphaVec is read from ProblemType by both. A
        bias-only kernel therefore keeps its barrier rather than guessing.
        """
        k = self._kernel
        if not k or not k.get("UseSubtileImpl") or not k.get("PostLoopStoreInNll"):
            return False
        if not k["ProblemType"].get("UseScaleAlphaVec", 0):
            return False
        # Held to the same tiles as the rest of the block-scheduled store, so a
        # geometry whose arm has not been traced keeps both barriers.
        if not plsinBlockSchedTile(k):
            return False
        return True

    def build_tail_merged(self) -> Optional[EmittedSchedule]:
        """Schedule the last two DepthU as one body, four k-subiterations deep.

        The tail is the one place a partition can run more than one DepthU: by
        then the global loads have stopped, so both halves of the double buffer
        are readable at once and together hold four k-steps of data that is
        already resident. Running them back to back is what lets partition p
        reach its final accumulator early enough for its store to drain
        underneath partition p+1's MFMAs.

        Splicing the NGLL and NLL schedules to get there does not work, and the
        reason generalises: place_LRs places each read one partition ahead of
        the MFMAs that consume it, so a schedule carries a skew measured against
        the body it was built for. Two bodies of length two cannot be joined
        into one of length four without invalidating both skews -- 48 of the 64
        accumulators ended up reading a different LDS offset. So this schedules
        the four-deep body outright and takes its NLL, which is already "no
        global loads, no reads for the next macro tile" -- exactly the tail.

        Doubling numSubIterK alone would describe one 512-deep buffer. Pinning
        numUnroll to 2 is what makes it two 256-deep ones: it halves _per_uid_k,
        so insert_gr_lr_inc emits its unroll-swap LRInc at the k1/k2 boundary
        and the body switches buffers in its middle, which is the physical
        layout we actually have. The scales need the same pin even though
        multi-DU proper leaves them at 1 -- multi-DU gets a scale region that is
        genuinely twice as deep, whereas here the region is the one the
        surrounding kernel reserved and the second half has to cross over.
        """
        assert self._emitted is not None, "call build() first"
        ownTiles = self.config.tailOwnTiles
        if self.config.pgr < 2 or not (self._span_ngll_merge_enabled() or ownTiles):
            self._tail_merged_emitted = None
            self._tail_prime_emitted = None
            return None

        cfg = copy.deepcopy(self.config)
        cfg.numSubIterK = self.config.numSubIterK * 2
        if ownTiles:
            # The parent is unpartitioned so its mainloop stays baseline; the
            # split lives here, where it is what keeps B narrow enough for the
            # four-deep body's doubled A to fit.
            cfg.spanTailOverride = True
            cfg.partitionSizeM = self.config.tailPartitionSizeM or self.config.numMFMATilesM
            cfg.partitionSizeN = self.config.tailPartitionSizeN
            # The partition sizes above are inputs to the derived per-partition
            # lists, and deepcopy carries the parent's derivation rather than
            # redoing it, so the split only takes effect once post-init reruns.
            # Post-init also rewrites numUnroll, so the pin has to follow it.
            cfg.__post_init__()
        cfg.numUnroll = {t: 2 for t in self.config.numUnroll}

        sub = LogicalScheduler(cfg)
        sub.build()
        # The fact these barriers assert is established on entry either way:
        # the partitioned mainloop does it implicitly, and under tailOwnTiles
        # the FourDeepTailEntry sequence does it explicitly with its own waitcnt
        # and barrier. The body itself issues no global read, so nothing inside
        # can recreate the hazard.
        sub.build_nll(dropRedundantSync=True,
                      keepLastSync=not self._tailLastSyncIsCovered())

        self._tail_merged_scheduler = sub
        self._tail_merged_emitted = sub._nll_emitted
        self._tail_prime_emitted = sub._build_tail_prime() if ownTiles else None
        # Both bodies index the same physical tile lists, so the allocation has
        # to cover whichever of them needs more. The four-deep body trades here
        # rather than simply costing more: A doubles because it stays live
        # across all four k-steps, while B's peak drops, because a partition now
        # consumes its whole B slice in one go instead of holding it across the
        # round robin.
        if ownTiles:
            self._tail_own_peaks = dict(sub.tile_peaks)
        else:
            for tensor, peak in sub.tile_peaks.items():
                self.tile_peaks[tensor] = max(self.tile_peaks.get(tensor, 0), peak)
        return self._tail_merged_emitted

    def _build_tail_prime(self) -> List[EmittedModule]:
        """Prime this body's local-read pipeline the way the preloop primes the
        mainloop's.

        At plr=1 a body's opening MFMA consumes operands read by whatever ran
        before it -- the mainloop's last iteration, out of the tile registers
        the two bodies share. The four-deep tail under tailOwnTiles shares
        neither: it reallocates at entry, so those registers are not the ones
        the mainloop wrote. Reading them here instead makes the body depend on
        LDS alone, which is what lets the mainloop stay unpartitioned.

        This is the same set build_preloop issues before the mainloop, against
        this scheduler's own partition 0, and _make_lr_all_tensors already
        carries the right semantic: tiles for the first MFMA rather than for
        the next subIterK.

        Switching the body to plr=0 would also remove the dependency, but it
        costs the cross-partition retention that keeps A read once instead of
        once per partition -- 512 ds_reads against 260 for this tile.
        """
        cfg = self.config
        part0 = self._partition_tile_range(0)
        lr_tiles = {
            'A': MFMATileRange(0, cfg.lrA.k, *part0['A']),
            'B': MFMATileRange(0, cfg.lrB.k, *part0['B']),
        }
        if cfg.hasScale:
            lr_tiles['SA'] = MFMATileRange(0, cfg.lrSA.k, *part0['A'])
            lr_tiles['SB'] = MFMATileRange(0, cfg.lrSB.k, *part0['B'])
        return self._to_emitted([
            *self._make_lr_all_tensors(lr_tiles),
            WaitLROp(),
        ])

    def _tailEntryInflightBound(self) -> int:
        """How many mainloop loads may still be in flight when the tail starts.

        The mainloop issues one batch of loads per DepthU and the four-deep
        tail reads the last two batches, so at entry the data it is about to
        read is partly still on the wire. Which part decides the count.

        Reads are hoisted ahead of the MFMAs that consume them, and the scales
        are hoisted furthest: ``LR SA k[2,3]`` sits in the tail's very first
        slot, four k-steps ahead of its consumer. So the entry wait has to
        cover the scale loads of the *second* batch, and with them everything
        issued before. What it does not have to cover is whatever the mainloop
        issues after those scales -- the trailing slices of B, which no read
        reaches until partition 1, behind a wait the scheduler placed itself.

        That trailing count is the bound. For MT256x256 fp4 it is 6 of the
        batch's 18 loads, which the verify sweep agrees with: 8 fails, 4 (an
        earlier guess) passes only because it is stricter than 6.

        Returns 0 -- wait for everything, always safe -- when the schedule does
        not look like the one this argument is about.
        """
        import math
        emitter = self._emitter
        if emitter is None or self._emitted is None:
            return 0

        grs = [em.source for partition in self._emitted
               for slot in partition for em in slot if em.opType == 'gr']
        scaleIdx = [i for i, gr in enumerate(grs) if gr.tensor in ('SA', 'SB')]
        if not scaleIdx:
            return 0

        def _loads(gr):
            info = emitter.tileInfoMap.get(gr.tensor)
            if info is None:
                return 0
            if gr.tensor in ('SA', 'SB'):
                return info.numGRTotal
            span = gr.tiles.tileId_end - gr.tiles.tileId_start
            ratio = getattr(info, 'loadRatioGR', 1.0) or 1.0
            return max(1, math.ceil(span / ratio))

        # The per-tensor totals are the batch size stated independently of the
        # GR list, so disagreement means _loads does not model this geometry
        # and the derived count would be a guess.
        expected = sum(info.numGRTotal
                       for info in emitter.tileInfoMap.values() if info)
        if sum(_loads(gr) for gr in grs) != expected:
            return 0

        return sum(_loads(gr) for gr in grs[max(scaleIdx) + 1:])

    def _tailEntryResidentBound(self) -> int:
        """Entry bound once a second barrier covers the in-flight half.

        With the second wait and barrier sitting in front of the first read of
        the in-flight half, the entry wait only has to make the *resident* half
        visible. One DepthU's worth of loads may still be outstanding, so the
        bound is that batch size -- 18 for MT256x256 fp4.

        Returns 0, which waits for everything, when the batch size is not
        derivable; the caller then keeps the shipped behaviour.
        """
        emitter = self._emitter
        if emitter is None:
            return 0
        total = sum(info.numGRTotal
                    for info in emitter.tileInfoMap.values() if info)
        return int(total) if total > 0 else 0

    def _tailUidSyncSlot(self, emitted_3d) -> Optional[tuple]:
        """Where the in-flight unroll half is first read, or None.

        The four-deep body reads two unroll halves. The first is resident by
        the time the entry barrier retires; the second may still be on the
        wire, so the earliest read of it is the only place a second wait and
        barrier can go and still be worth anything.

        An LR does not carry its half directly -- it is the read's k range over
        the per-half k span, which is how the tail dump prints it. Returns the
        (partition, subIterK) of the earliest such read, or None when the body
        does not split into halves at all.
        """
        sub = self._tail_merged_scheduler
        if sub is None or emitted_3d is None:
            return None
        perUid = {}
        for tensor, numUnroll in (sub.config.numUnroll or {}).items():
            if not numUnroll:
                return None
            perUid[tensor] = sub.config.numSubIterK // numUnroll
        if not perUid:
            return None
        for pi, partition in enumerate(emitted_3d):
            for k, em_list in enumerate(partition):
                for em in em_list:
                    if em.opType != 'lr':
                        continue
                    src = em.source
                    span = perUid.get(src.tensor)
                    if not span:
                        continue
                    if src.tiles.subIterK_start // span >= 1:
                        return (pi, k)
        return None

    def build_tailloop_pgr0(self) -> List[List[List[EmittedModule]]]:
        """Template for Tailloop based on PGR0 schedule.

        Returns [partition][groups] where each group has at most one MFMA.

        The tail loop runs flat (no partitioning): per subIterK we emit one
        LR pass covering every unique (tensor, tile_range), one boundary
        mask, then every partition's MFMAs back-to-back. This requires the
        flat tile-id layout from _compute_flat_tail_tile_state (and the
        matching vgpr realloc in _realloc_tail_tiles_flat) so each unique
        partition group has its own vgpr range — the mainloop's per-
        partition tile budget multiplexes vgprs across pi and cannot hold
        all partitions' tiles live at once.
        """
        cfg = self.config
        numK = cfg.numSubIterK

        # Flat tile layout: every unique (tensor, partition_group) gets its
        # own vgpr tile id. _compute_tail_tile_state's old per-partition
        # tile_maps would reuse vgprs across pi and break a flat loop.
        tile_maps, self._flat_tail_peaks = self._compute_flat_tail_tile_state()
        # Legacy unused-tile bookkeeping: in the flat path we replace the
        # vgpr tiles wholesale at tail entry, so nothing here.
        self._tail_unused_tile_ids = {'A': set(), 'B': set(),
                                      'SA': set(), 'SB': set()}

        preamble = []

        # GRs entire MT at once for all tensors.
        all_tiles = {
            'A': MFMATileRange(0, numK, 0, cfg.numMFMATilesM),
            'B': MFMATileRange(0, numK, 0, cfg.numMFMATilesN),
        }
        # A multi-DU tensor splits its K across numUnroll LDS buffers, and both
        # the buffer a GR writes and the global offset it reads come from
        # pointers that GRIncOp advances. Without one between the uids, every
        # uid re-reads the first K-slice into the first buffer, and the later
        # K-steps below then read that same slice back.
        dtv_grs = []
        # A K tail is a whole number of matrix-instruction K windows below DepthU (the gate requires it), so the
        # last window never holds valid K: with a direct-to-VGPR tensor it is neither loaded nor run.
        tailWindows = self._tailWindows() if cfg.dtvTensors else numK
        for gr in self._make_gr_all_tensors(0, all_tiles):
            if gr.tensor in cfg.dtvTensors:
                dtv_grs.append(gr)
                continue
            if gr.unrollId > 0 and cfg.numUnroll.get(gr.tensor, 1) > 1:
                preamble.append(GRIncOp(tensor=gr.tensor, unrollId=gr.unrollId,
                                        tightenLimit=True))
            preamble.append(gr)
        # The direct-to-VGPR loads follow the LDS-DMA loads, which then start first.
        # Every window that can hold valid K is loaded here, and the drain below retires them all.
        for gr in dtv_grs:
            window = gr.tiles.subIterK_start
            if window >= tailWindows:
                continue
            gr.vgpr_tile_map = [self._tail_window_tile_map(gr.tensor, tile_maps[0][gr.tensor][0], window)]
            preamble.append(gr)
        # bf16-only: an OOB dwordx4 load can corrupt the trailing 16-bit
        # element at the K-boundary (buffer instructions enforce dword
        # granularity on OOB). We patch it with a 16-bit DTL load. Wider
        # dtypes (e.g. fp4 read at K=32 granularity) don't have this issue,
        # so we skip emission entirely for them.
        # TDM uses tensor_load_to_lds, not buffer instructions, so the
        # dword-granularity OOB corruption does not apply.
        hasTDM = self._kernel.get("enableTDMA") and self._kernel.get("enableTDMB")
        if self._kernel["ProblemType"]["DataTypeA"].isBFloat16() and not hasTDM:
            # We need to wait for other SIMD before placing the DTL load
            # (as we'll write twice to this address : OOB Zero then fixup load)
            preamble.append(SyncOp())
            preamble.append(InlineModuleOp(
                build=lambda em: em.writer.tailLoopBoundaryDtlLoadAB(
                    em.kernel,
                    em.tensorParametersMap['A'],
                    em.tensorParametersMap['B']),
                label="tail_boundary_ab"))
        preamble.append(WaitGROp(wait_gr_counts=WaitGRCounts()))
        preamble.append(SyncOp())


        # Flat per-subIterK emission. The K-boundary mask depends only on k,
        # and with flat tile ids the per-partition tile_maps reference
        # disjoint vgpr ranges per (tensor, group). So per k we can:
        #   1. emit each unique (tensor, tile_range) LR exactly once
        #   2. wait + mask once (single VAnd per unique flat vgpr)
        #   3. run every partition's MFMA back-to-back
        # The returned shape is still [partition][group][ops]; we use a
        # single outer "partition" holding all per-k groups.
        miK = int(self._kernel["MatrixInstK"])
        groups = [self._to_emitted(preamble)]

        # Build a merged tile_map covering every partition's tiles, used by
        # MaskKOp to enumerate the live flat vgpr ids.
        merged_tile_map: dict = {}
        for pi in range(cfg.numPartitions):
            for tensor in ('A', 'B', 'SA', 'SB'):
                src = tile_maps[pi].get(tensor)
                # The fp8 data mask is skipped and a swizzled K is a multiple of the
                # matrix instruction K, so a direct-to-VGPR tensor needs no K mask.
                if not src or tensor in cfg.dtvTensors:
                    continue
                dst = merged_tile_map.setdefault(tensor, [{}])
                while len(dst) < len(src):
                    dst.append({})
                for ui, m in enumerate(src):
                    dst[ui].update(m)

        last_lr_uid: dict = {}
        for k in range(tailWindows):
            ops = []
            # Dedup LRs across partitions by tileId range — with flat tile
            # ids, same range ⇒ same vgprs, so one LR populates all readers.
            seen_lr = set()
            for pi in range(cfg.numPartitions):
                cur = self._partition_tile_range(pi)
                for tensor, gran in self._lr_tensors():
                    if k % gran.k != 0:
                        continue
                    side_key = 'A' if tensor in ('A', 'SA') else 'B'
                    tiles = gran.tile_range(k, *cur[side_key])
                    lr_key = (tensor,
                              tiles.tileId_start, tiles.tileId_end,
                              tiles.subIterK_start, tiles.subIterK_end)
                    if lr_key in seen_lr:
                        continue
                    seen_lr.add(lr_key)
                    lr = LRPlacement(tensor=tensor, mtIteration=0,
                                     tiles=tiles,
                                     subIterK_slot=k, partition=pi)
                    lr.vgpr_tile_map = copy.deepcopy(tile_maps[pi].get(tensor, []))
                    # Follow the write pointer across the uid boundary, so the
                    # read lands in the buffer this K-step's GR filled.
                    if cfg.numUnroll.get(tensor, 1) > 1:
                        uid = tiles.subIterK_start // self._per_uid_k(tensor)
                        if last_lr_uid.get(tensor, uid) != uid:
                            ops.append(LRIncOp(tensor=tensor,
                                               isUnrollSwap=True,
                                               unrollId=uid))
                        last_lr_uid[tensor] = uid
                    ops.append(lr)
            ops.append(WaitLROp())
            # "perm" scales read in this K-step: fix the bytes before the mask
            # (which also shifts the dword to the tail's K phase) and the MFMAs.
            fixIds = {}
            for tensor, gran in self._lr_tensors():
                if tensor in cfg.scalePermTensors + cfg.scaleModTensors and k % gran.k == 0:
                    m = merged_tile_map[tensor][0]
                    ids = [m[t] for t in sorted(m) if t % SCALE_SUBTILES_PER_GROUP == 0]
                    pairs = [(i, r, ids[i + 1] if i + 1 < len(ids) else r) for i, r in enumerate(ids)]
                    if tensor in cfg.scaleModTensors:
                        pairs = [(len(ids) - 1, ids[-1], ids[-1])]
                    fixIds[tensor] = [pairs]
            if fixIds:
                ops.append(ScaleFixOp(fixes=fixIds))
            ops.append(MaskKOp(subIterK=k,
                               vgpr_tile_map=copy.deepcopy(merged_tile_map)))
            # All partitions' MFMAs for this k, back-to-back.
            for pi in range(cfg.numPartitions):
                cur = self._partition_tile_range(pi)
                mfma_tileA = MFMATileRange(k, k + 1, *cur['A'])
                mfma_tileB = MFMATileRange(k, k + 1, *cur['B'])
                mfma = MFMAPlacement(subIterK=k, tileA=mfma_tileA, tileB=mfma_tileB)
                mfma.vgpr_tile_maps = copy.deepcopy(tile_maps[pi])
                for tensor in cfg.dtvTensors:
                    mfma.vgpr_tile_maps[tensor] = [
                        self._tail_window_tile_map(tensor, tile_maps[pi][tensor][0], k)]
                ops.append(mfma)
            # Early-exit: after subIterK=k completes for every partition,
            # skip ahead if no more valid K remains. Omit on the last k.
            if k != tailWindows - 1:
                ops.append(SkipOp(
                    compare='LE', value=miK * (k + 1),
                    target='SkipTailLoopL', rawLabel=True,
                    branchComment=f"early-exit tail after subIterK={k} (no valid K left)"))
            groups.append(self._to_emitted(ops))

        self._tailloop_emitted = [groups]
        return self._tailloop_emitted

    @staticmethod
    def _to_emitted(ops) -> List[EmittedModule]:
        """Wrap Emittable objects (Placements / BaseOps) into EmittedModules."""
        return [EmittedModule(moduleId=mid, source=op) for mid, op in enumerate(ops)]

    def _make_preloop_gr_placements(self, tensor: str, mt: int,
                                    tiles: MFMATileRange, uid: int) -> List[GRPlacement]:
        """Build preloop GR placements."""
        return [
            GRPlacement(tensor=tensor, mtIteration=mt, tiles=tiles,
                        subIterK_slot=tiles.subIterK_start,
                        unrollId=uid)
        ]

    def _gr1_wait_counts(self, gr1_ops) -> 'WaitGRCounts':
        """Compute WaitGRCounts for MT1 GR ops hoisted before WaitGR.

        For single-partition kernels uses use_num_gr_total (fast path: exact
        buffer_load count from tileInfo, avoids the grMap formula which
        miscounts when loadRatioGR >= 1).  For multi-partition kernels counts
        GRPlacement atoms per tensor and uses use_gr_placement_counts so the
        emitter converts via ceil(count / loadRatioGR).

        Mirrors _mt1_wait_gr_counts from plsin-mt1-clustered-reads.
        """
        if self.config.numPartitions == 1:
            return WaitGRCounts(use_num_gr_total=True)
        counts = {'A': 0, 'B': 0, 'SA': 0, 'SB': 0}
        for op in gr1_ops:
            if isinstance(op, GRPlacement):
                counts[op.tensor] = counts.get(op.tensor, 0) + 1
        return WaitGRCounts(
            use_gr_placement_counts=True,
            A=counts['A'], B=counts['B'], SA=counts['SA'], SB=counts['SB'],
        )

    def _make_gr_all_tensors(self, mt: int, tiles: dict, ringPreloop: bool = False) -> List[GRPlacement]:
        """Create GR placements for all tensors and uids at the given MT iteration.

        tiles: {'A': MFMATileRange, 'B': MFMATileRange}
        ringPreloop: a late A ring loads only what the body before the first one would have loaded of DepthU 0.

        For multi-DU tensors (numUnroll > 1), each uid gets its own K-slice
        so that uid u loads k=[u*grGran.k, (u+1)*grGran.k).
        """
        cfg = self.config
        result = []
        for tensor in self.tensors:
            tile = tiles['A' if tensor in ('A', 'SA') else 'B']
            if tensor in cfg.dtvTensors:
                if ringPreloop and cfg.dtvRing:
                    result.extend(self._make_dtv_ring_preloop_placements(tensor))
                else:
                    result.extend(self._make_dtv_gr_placements(tensor, mt, tile))
                continue
            gr = {'A': cfg.grA, 'B': cfg.grB,
                  'SA': cfg.grSA, 'SB': cfg.grSB}.get(tensor, cfg.grA)
            nUnroll = cfg.numUnroll.get(tensor, 1)
            for uid in range(nUnroll):
                if nUnroll > 1:
                    k_start = uid * gr.k
                    k_end = (uid + 1) * gr.k
                    uid_tile = MFMATileRange(k_start, k_end,
                                             tile.tileId_start, tile.tileId_end)
                else:
                    uid_tile = tile
                result.extend(self._make_preloop_gr_placements(
                    tensor, mt, uid_tile, uid))
        return result

    def _make_dtv_ring_preloop_placements(self, tensor: str) -> List[GRPlacement]:
        """The late ring's loads of DepthU 0 that a body before the first one would issue, in its issue order.

        They are the ring placements for the next DepthU (mtIteration 1), labelled as DepthU 0 loads: the
        preloop's SRD is at DepthU 0, so they need no byte offset.  The windows the first body loads itself
        are not among them.
        """
        placements = []
        for load in sorted((load for load in self._dtv_ring_loads() if load.mt == 1),
                           key=lambda load: (load.slot, load.window, load.tile_start)):
            gr = self._make_dtv_ring_placement(tensor, load, 0, load.window)
            gr.vgpr_tile_map = self._dtv_load_tile_maps(tensor, 0, gr.tiles)
            placements.append(gr)
        return placements

    def _make_dtv_ring_reissue(self) -> List[GRPlacement]:
        """The late ring's preloop loads once more, to end the last batch of loads before the loop is entered.

        The loop's counted waits for B and the scales assume the A loads of the previous body are younger than
        the B load they wait for.  Entered from the preloop those would be older, issued with the first batch,
        and the count too weak.  The loads are identical, same registers and same DepthU, so a repeat is safe
        and the vmcnt resolver counts the latest one.
        """
        return [gr for tensor in self.config.dtvTensors if self.config.dtvRing
                for gr in self._make_dtv_ring_preloop_placements(tensor)]

    def _make_dtv_gr_placements(self, tensor: str, mt: int,
                                tile: MFMATileRange) -> List[GRPlacement]:
        """Per-K-window loads of a direct-to-VGPR tensor.

        Each window lands in its own register set, so it needs a placement of its
        own to carry that set.
        """
        windows = [MFMATileRange(k, k + 1, tile.tileId_start, tile.tileId_end)
                   for k in range(tile.subIterK_start, tile.subIterK_end)]
        return [GRPlacement(tensor=tensor, mtIteration=mt, tiles=window,
                            subIterK_slot=window.subIterK_start,
                            vgpr_tile_map=self._dtv_load_tile_maps(tensor, mt, window))
                for window in windows]

    def _make_lr_all_tensors(self, tiles: dict) -> List[LRPlacement]:
        """Create LR placements for first partition, then the entry-scale seeds.

        tiles: per-tensor MFMATileRange, e.g. {'A': MFMATileRange(0, k, mn0, mn1), ...}
        A tensor omitted from `tiles` gets no placement, which is how the caller
        keeps a tensor out of the pre-loop entirely.
        """
        return self._make_lr_placements(
            [(tensor, tiles[tensor]) for tensor in self.tensors if tensor in tiles])

    def _make_lr_placements(self, ranges: list) -> List[LRPlacement]:
        """Create LR placements for first partition from (tensor, MFMATileRange) pairs.

        Uses the vgpr tile maps of the MFMA that consumes each range (the
        preloop loads data consumed by the loop's first MFMAs, not the next
        subIterK like mainloop LRs).
        """
        placements = []
        for tensor, tiles in ranges:
            lr = LRPlacement(
                tensor=tensor, mtIteration=0,
                tiles=tiles,
                subIterK_slot=0, partition=0)
            consumer = self._partitions[0][tiles.subIterK_start].mfma
            if tensor in consumer.vgpr_tile_maps:
                lr.vgpr_tile_map = copy.deepcopy(consumer.vgpr_tile_maps[tensor])
            placements.append(lr)
        return placements + self._make_entry_scale_seed_lrs()

    def _make_entry_scale_seed_lrs(self) -> List[LRPlacement]:
        """Reads of the entry scales for the first epoch.

        In the loop the last unroll body reads them for the epoch that
        follows it (_place_scale_LRs_epoch).  No body precedes the first
        epoch, nor the exit bodies the preloop skips to, so the preloop
        reads the epoch it loaded.  Nothing swaps the scale LR offset
        between here and those reads' place in the loop, so each seed is
        the loop's placement at the current MT.
        """
        seeds = []
        for lr in self._partitions[-1][-1].lrs:
            if lr.entryScale is None:
                continue
            seed = copy.copy(lr)
            seed.mtIteration = 0
            seed.subIterK_slot = 0
            seed.partition = 0
            seed.unrollBody = None
            # A seed is an ordinary preloop read: no scheduled body may take
            # it for an entry read to re-place (_takeEntryScaleReads).
            seed.entryScale = None
            seed.deps, seed.preOps, seed.postOps = [], [], []
            seed.vgpr_tile_map = copy.deepcopy(lr.vgpr_tile_map)
            seeds.append(seed)
        return seeds

    def _make_preloop_lrs(self, lr_tiles: dict) -> List[LRPlacement]:
        """The reads that prime the mainloop: chunk 0 of each tensor, or at a lookahead of two or more every chunk the loop reads ahead.

        The loop's reads for the next iteration, in issue order, are exactly
        the chunks its first iteration consumes without having read them, so
        the preloop issues them in that order to leave the loop's counted
        local-read waits the same number of reads behind each producer.
        """
        if self.config.lrLookahead < 2:
            return self._make_lr_all_tensors(lr_tiles)
        order = self._LR_GR_ORDER
        return self._make_lr_placements(
            [(lr.tensor, lr.tiles) for slot in self._partitions[0]
             for lr in sorted(slot.lrs, key=lambda lr: order.index(lr.tensor))
             if lr.mtIteration == 1])

    def _progressive_first_wait_applies(self) -> bool:
        """Whether the PGR=1 pre-loop may issue in loop order and wait for a prefix.

        One slot walk gives the loop's issue order only for a single partition
        and a single DU, and the scale loads must be one placement each (no
        dual period, no uniform epoch).
        """
        cfg = self.config
        # Left off for a direct-to-VGPR operand: the loop's counted B and scale waits are sized on the
        # logical issue order, which the pre-loop's loop-order loads would have to reproduce after the
        # scheduler interleaves them, and no check sees the pre-loop's loads.  The A waits are exact
        # regardless, as they are counted on the final pre-loop stream.
        return (cfg.progressiveFirstWait and cfg.pgr == 1 and cfg.hasScale
                and not cfg.dtvTensors
                and not self._is_multi_du() and cfg.numPartitions == 1
                and not cfg.uniformPgrEpoch and not cfg.dualPeriodScale)

    def _make_preloop_loop_order_grs(self) -> Optional[List[GRPlacement]]:
        """The pre-loop prefetch as MT0 placements in the loop's own issue order.

        vmcnt retires in issue order, so a counted wait in the loop sees the same
        suffix of loads on its first iteration as in steady state only if the
        pre-loop issued them in the loop's order. Returns None, keeping the
        tensor-major legacy list, when the loop's placements do not cover exactly
        the legacy loads.
        """
        loop_grs = [gr for pslots in self._partitions for slot in pslots
                    for gr in sorted(slot.grs, key=self._gr_sort_key)]
        if len({gr.mtIteration for gr in loop_grs}) != 1:
            return None
        ordered = [GRPlacement(tensor=gr.tensor, mtIteration=0, tiles=gr.tiles,
                               subIterK_slot=gr.subIterK_slot, partition=gr.partition,
                               unrollId=gr.unrollId)
                   for gr in loop_grs]
        numK = self.config.numSubIterK
        legacy = self._make_gr_all_tensors(0, {
            'A': MFMATileRange(0, numK, 0, self.config.numMFMATilesM),
            'B': MFMATileRange(0, numK, 0, self.config.numMFMATilesN)})
        def atoms(grs, tensor):
            return sum(self._count_gr_atoms(g) for g in grs if g.tensor == tensor)
        if any(atoms(ordered, t) != atoms(legacy, t) for t in self.tensors):
            return None
        for tensor in ('SA', 'SB'):
            if sum(1 for g in ordered if g.tensor == tensor) != 1:
                return None
        return ordered

    @staticmethod
    def _tile_ranges_overlap(a: MFMATileRange, b: MFMATileRange) -> bool:
        return (a.tileId_start < b.tileId_end and b.tileId_start < a.tileId_end
                and a.subIterK_start < b.subIterK_end and b.subIterK_start < a.subIterK_end)

    def _first_wait_counts(self, grs: List[GRPlacement],
                           lrs: List[LRPlacement]) -> WaitGRCounts:
        """Loads that may stay in flight at the first wait: those issued after the last one the pre-loop reads need.

        No overlapping read means nothing to rely on, so the wait drains fully.

        Atom counts convert to buffer_loads with the same factors the loop's
        counted waits use, which never exceed the loads an atom really issues, so
        the wait can only be stricter than needed.
        """
        last = -1
        for i, gr in enumerate(grs):
            if any(lr.tensor == gr.tensor and self._tile_ranges_overlap(lr.tiles, gr.tiles)
                   for lr in lrs):
                last = i
        if last < 0:
            return WaitGRCounts()
        counts = {'A': 0, 'B': 0, 'SA': 0, 'SB': 0}
        for gr in grs[last + 1:]:
            counts[gr.tensor] += self._count_gr_atoms(gr)
        return WaitGRCounts(**counts)

    def _make_depops_all_tensors(self, cls, holdOnLastIter=False,
                                 skipScale=False) -> List[BaseOp]:
        """Create a BaseOp subclass instance for each tensor (and uid for GRIncOp)."""
        tensors = [t for t in self.tensors
                   if not (skipScale and t in ('SA', 'SB'))]
        if cls is GRIncOp:
            # The late ring's SRD stays at DepthU 0 until the first body.
            tensors = [t for t in tensors if not self._is_dtv_ring_tensor(t)]
            return [GRIncOp(tensor=t, unrollId=uid, holdOnLastIter=holdOnLastIter)
                    for t in tensors
                    for uid in range(self.config.numUnroll.get(t, 1))]
        return [cls(tensor=tensor) for tensor in tensors]

    def _make_gr_all_tensors_uid(self, mt: int, tiles: dict, uid: int) -> List[GRPlacement]:
        """Create GR placements for a single uid across all tensors.

        Only emits for tensors where uid < numUnroll[tensor]. Each uid gets
        its own K-slice: k=[uid*grGran.k, (uid+1)*grGran.k).
        """
        cfg = self.config
        result = []
        for tensor in self.tensors:
            nUnroll = cfg.numUnroll.get(tensor, 1)
            if uid >= nUnroll:
                continue
            tile = tiles['A' if tensor in ('A', 'SA') else 'B']
            gr = {'A': cfg.grA, 'B': cfg.grB,
                  'SA': cfg.grSA, 'SB': cfg.grSB}.get(tensor, cfg.grA)
            if nUnroll > 1:
                k_start = uid * gr.k
                k_end = (uid + 1) * gr.k
                uid_tile = MFMATileRange(k_start, k_end,
                                         tile.tileId_start, tile.tileId_end)
            else:
                uid_tile = tile
            result.extend(self._make_preloop_gr_placements(
                tensor, mt, uid_tile, uid))
        return result

    def _make_depops_uid(self, cls, uid: int, holdOnLastIter=False,
                         skipScale=False) -> List[BaseOp]:
        """Create a BaseOp subclass instance for a single uid across all tensors.

        Only emits for tensors where uid < numUnroll[tensor].
        """
        result = []
        for tensor in self.tensors:
            nUnroll = self.config.numUnroll.get(tensor, 1)
            if uid >= nUnroll:
                continue
            if skipScale and tensor in ('SA', 'SB'):
                continue
            if cls is GRIncOp:
                result.append(GRIncOp(tensor=tensor, unrollId=uid,
                                      holdOnLastIter=holdOnLastIter))
            else:
                result.append(cls(tensor=tensor))
        return result

    def _preloop_mt1_drops_scale(self, tensor: str, pi: int) -> bool:
        """Is this preloop MT1 scale placement redundant?

        A dual-period epoch already covers the MT1 data iteration, so seeding
        a second epoch here buys nothing and leaves the scale stream a full
        epoch ahead of the data it belongs to for the rest of the kernel --
        every later epoch load inherits the extra SRD advance that came with
        it.  Single-period scales carry one epoch per data iteration and do
        need the MT1 copy.
        """
        return tensor in ('SA', 'SB') and self.config.dualPeriodScale

    def _make_preloop_mt1_grs(self, mt: int = 1) -> List[GRPlacement]:
        """Create MT1 GRs for the PGR=2 preloop, ordered to match the mainloop.

        mt labels the macro tile the batch loads: the PGR=3 preloop issues the
        same single-partition batch for macro tiles 1 and 2.

        Covers partitions 0..offsetPartition-1 in legacy mode.  Uniform PGR
        epoch mode covers every partition for A/B and, being dual-period,
        drops the scale copy.
        Each unique (tensor, uid, tile-range, k-range) appears exactly once.

        For multi-DU data tensors (numUnroll > 1), each uid only emits GRs
        for the K slots that belong to it (uid u → k in [u*grGran.k, (u+1)*grGran.k)).
        """
        assert self._partitions is not None, "call build() or place_LRs() first"
        cfg = self.config

        seen = set()
        result = []
        maxUnroll = max(cfg.numUnroll.values()) if cfg.numUnroll else 1
        preloop_partitions = (
            range(cfg.numPartitions)
            if cfg.uniformPgrEpoch
            else range(min(cfg.offsetPartition, cfg.numPartitions))
        )
        for uid in range(maxUnroll):
            for pi in preloop_partitions:
                target_range = self._partition_tile_range(pi)
                for slot in self._partitions[0]:
                    k = slot.mfma.subIterK
                    items = [('A', target_range['A'], cfg.grA),
                             ('B', target_range['B'], cfg.grB)]
                    if cfg.hasScale:
                        items.append(('SA', target_range['A'], cfg.grSA))
                        items.append(('SB', target_range['B'], cfg.grSB))
                    for tensor, (t_start, t_end), gr_gran in items:
                        if self._preloop_mt1_drops_scale(tensor, pi):
                            continue
                        if self._is_dtv_ring_tensor(tensor):
                            # The first body loads DepthU 1's windows of the ring.
                            continue
                        nUnroll = cfg.numUnroll.get(tensor, 1)
                        if uid >= nUnroll:
                            continue
                        if nUnroll > 1:
                            uid_k_start = uid * gr_gran.k
                            uid_k_end = (uid + 1) * gr_gran.k
                            if k < uid_k_start or k >= uid_k_end:
                                continue
                        tr = gr_gran.tile_range(k, t_start, t_end)
                        key = (tensor, uid, tr.tileId_start, tr.tileId_end,
                               tr.subIterK_start, tr.subIterK_end)
                        if key in seen:
                            continue
                        seen.add(key)
                        result.append(GRPlacement(
                            tensor=tensor,
                            mtIteration=mt,
                            tiles=tr,
                            subIterK_slot=k,
                            partition=pi,
                            unrollId=uid,
                            vgpr_tile_map=(self._dtv_load_tile_maps(tensor, mt, tr)
                                           if tensor in cfg.dtvTensors else []),
                        ))
        if self.halfDisjoint:
            result = self._order_preloop_mt1_by_half(result)
        return result

    def _order_preloop_mt1_by_half(self, grs: List[GRPlacement]) -> List[GRPlacement]:
        """Issue the first half's n+1 atoms, then the second half's.

        C0's second-half barrier leaves the youngest second-half load count
        of the preloop in flight, while C0's wrap reads need the first-half
        tiles of n+1.  Scales stay with the first half.
        """
        first, second = [], []
        for gr in grs:
            if gr.tensor in ('SA', 'SB'):
                first.append(gr)
                continue
            gran = self._gr_granularity(gr.tensor)
            for pos in range(gr.tiles.tileId_start, gr.tiles.tileId_end, gran.mn):
                atom = GRPlacement(
                    tensor=gr.tensor, mtIteration=gr.mtIteration,
                    tiles=MFMATileRange(gr.tiles.subIterK_start,
                                        gr.tiles.subIterK_end,
                                        pos, pos + gran.mn),
                    subIterK_slot=gr.subIterK_slot,
                    partition=gr.partition, unrollId=gr.unrollId)
                if self._halfLoadHalf[(gr.tensor, pos)] == 0:
                    first.append(atom)
                else:
                    second.append(atom)
        return first + second

    def _defersPreloopMt0(self) -> bool:
        """May the preloop's MT1 arm leave MT0 loads its reads do not use in flight?

        The PAP preloop issues its MT0 loads in the previous tile, and the
        PostLoopStoreInNll exits change what follows SkipToNGLL, so both keep
        the full MT0 drain.
        """
        kernel = self._kernel
        if not (kernel and self.config.uniformPgrEpoch):
            return False
        pap = (kernel.get("UseSubtileImpl") and kernel.get("PrefetchAcrossPersistent")
               and hasStaticAssignment(kernel))
        return not pap and not kernel.get("PostLoopStoreInNll", False)

    def _c0ReadsBehindMt1Wait(self, mt1_counts: WaitGRCounts) -> bool:
        """Does every MT0 read of C0's first slot follow a barrier behind a
        WaitGR that leaves at most the MT1 loads in flight?

        _checkPreloopDeferredMt0 checks the emitted code again.
        """
        ems = self._emitted[0][0]
        byId = {em.moduleId: em for em in ems}

        def within(source):
            if getattr(source, 'force_drain', False):
                return True
            byUnroll = getattr(source, 'wait_gr_counts_by_unroll', None)
            counts = byUnroll[0] if byUnroll else source.wait_gr_counts
            if counts is None or counts.use_gr_placement_counts or counts.use_num_gr_total:
                return False
            return all(getattr(counts, t) <= getattr(mt1_counts, t)
                       for t in ('A', 'B', 'SA', 'SB'))

        def behind(em):
            synced = False
            while em.before is not None:
                em = byId.get(em.before)
                if em is None:
                    return False
                if em.opType == 'sync':
                    synced = True
                elif em.opType == 'wait_gr' and synced:
                    return within(em.source)
            return False

        reads = [em for em in ems if em.opType == 'lr'
                 and getattr(em.source, 'mtIteration', None) == 0]
        return bool(reads) and all(behind(em) for em in reads)

    def _order_preloop_mt0_by_first_reads(self, grs: List[GRPlacement],
                                          lr_tiles: dict):
        """Split the MT0 GRs into the atoms the preloop reads and the rest.

        The preloop reads partition 0's tiles and seeds the scales, so those
        atoms issue first and the MT1 arm's wait can leave the rest in flight
        behind them. MAINLOOP_C0 and the NGLL behind SkipToNGLL drain the rest
        before their first read (_checkPreloopDeferredMt0). Scale placements
        stay whole, since each emits a single request. -> (first, rest)
        """
        first, rest = [], []
        for gr in grs:
            read = lr_tiles.get(gr.tensor)
            if gr.tensor in ('SA', 'SB') or read is None:
                first.append(gr)
                continue
            gran = self._gr_granularity(gr.tensor)
            for pos in range(gr.tiles.tileId_start, gr.tiles.tileId_end, gran.mn):
                for k in range(gr.tiles.subIterK_start, gr.tiles.subIterK_end, gran.k):
                    atom = GRPlacement(
                        tensor=gr.tensor, mtIteration=gr.mtIteration,
                        tiles=MFMATileRange(k, k + gran.k, pos, pos + gran.mn),
                        subIterK_slot=k, partition=gr.partition,
                        unrollId=gr.unrollId)
                    used = (pos < read.tileId_end and read.tileId_start < pos + gran.mn
                            and k < read.subIterK_end and read.subIterK_start < k + gran.k)
                    (first if used else rest).append(atom)
        return first, rest

    def _make_preloop_mt1_grs_uid(self, uid: int) -> List[GRPlacement]:
        """Create MT1 GRs for a single uid in the PGR=2 preloop.

        Filters _make_preloop_mt1_grs logic to one uid, skipping tensors
        where uid >= numUnroll[tensor].
        """
        assert self._partitions is not None, "call build() or place_LRs() first"
        cfg = self.config

        seen = set()
        result = []
        preloop_partitions = (
            range(cfg.numPartitions)
            if cfg.uniformPgrEpoch
            else range(cfg.offsetPartition)
        )
        for pi in preloop_partitions:
            target_range = self._partition_tile_range(pi)
            for slot in self._partitions[0]:
                k = slot.mfma.subIterK
                items = [('A', target_range['A'], cfg.grA),
                         ('B', target_range['B'], cfg.grB)]
                if cfg.hasScale:
                    items.append(('SA', target_range['A'], cfg.grSA))
                    items.append(('SB', target_range['B'], cfg.grSB))
                for tensor, (t_start, t_end), gr_gran in items:
                    if self._preloop_mt1_drops_scale(tensor, pi):
                        continue
                    nUnroll = cfg.numUnroll.get(tensor, 1)
                    if uid >= nUnroll:
                        continue
                    if nUnroll > 1:
                        uid_k_start = uid * gr_gran.k
                        uid_k_end = (uid + 1) * gr_gran.k
                        if k < uid_k_start or k >= uid_k_end:
                            continue
                    tr = gr_gran.tile_range(k, t_start, t_end)
                    key = (tensor, uid, tr.tileId_start, tr.tileId_end,
                           tr.subIterK_start, tr.subIterK_end)
                    if key in seen:
                        continue
                    seen.add(key)
                    result.append(GRPlacement(
                        tensor=tensor,
                        mtIteration=1,
                        tiles=tr,
                        subIterK_slot=k,
                        partition=pi,
                        unrollId=uid,
                    ))
        return result

    def _make_initC_op(self) -> InlineModuleOp:
        """Create an InlineModuleOp that zeros accumulator registers (initC).

        For PGR>=1 the op is placed between GR issue and WaitGR in the preloop
        so the MFMA zeroing instructions execute while global reads are in
        flight, hiding their latency behind the memory access time. For PGR=0
        there are no global reads, so this op is the entire preloop and simply
        zeros the accumulators before the mainloop's first accumulating MFMA.
        """
        def _build_initC(emitter):
            from .Kernel import initVgprTilesToZero
            return initVgprTilesToZero(emitter.writer, emitter.kernel,
                                       emitter.dtileInfo)
        return InlineModuleOp(build=_build_initC, label="initC_overlap")

    def _interleave_preloop_filler(self, em_list, writer) -> bool:
        """Instruction-level filler interleave for the fast-path preloop.

        Replaces the fragile op-level clustering (_build_clustered_preloop_ops +
        _inject_lra_filler_into_clustered_preloop) with a single dependency-aware
        pass that rewrites the already-populated preloop `em_list` in place.

        It clusters the MT0 buffer_load atoms in groups of PRELOOP_GR_CLUSTER_SIZE and
        distributes GR-independent filler between clusters, respecting real deps:
          - LRA offset VALU (writer._deferredPreloopLraModules): fully free.
          - initD zeroing MFMAs: free once all seed (acc) writes precede them.
          - initD seed writes (all acc writes, incl. zero-source + output tiles) +
            hazard s_nop: ALL pinned to gap 0. Placing any v_accvgpr_write after a
            v_mfma contends for the acc write port and deterministically corrupts
            the accumulation result (hardware data hazard on CDNA).
          - SRD depops (per-tensor GRIncOp): windowed — placed after that tensor's
            last MT0 load and before its first MT1 load (staggered per tensor).

        Returns True if the interleave ran (caller must then skip the legacy LRA
        re-injection and use self._canonicalInitCInstrs for the slow-path copy).

        Single-DU only; caller gates on cluster_size>0 and max(numUnroll)==1.
        The canonical initC_overlap EmittedModule is left present but emptied on the
        fast path; the full initC instruction list is stashed on
        self._canonicalInitCInstrs for the slow-path duplicate.
        """
        from rocisa.instruction import (MFMAInstruction, MXMFMAInstruction,
                                         CommonInstruction, GlobalReadInstruction)

        if not (self._kernel and isMxf4SubtilePath(self._kernel)):
            return False
        cluster_size = PRELOOP_GR_CLUSTER_SIZE

        _is_mfma = lambda x: isinstance(x, (MFMAInstruction, MXMFMAInstruction))
        _is_m0 = lambda x: (isinstance(x, CommonInstruction) and hasattr(x, 'dst')
                            and getattr(x.dst, 'regType', None) == 'm')
        _is_load = lambda x: isinstance(x, GlobalReadInstruction)

        # ── Locate the clustered region: MT0 gr modules, gr_inc modules, initC ──
        mt0_idx, grinc_idx, initc_i = [], [], None
        for i, em in enumerate(em_list):
            lbl = getattr(em.source, 'label', None)
            if em.opType == 'gr' and getattr(em.source, 'mtIteration', None) == 0:
                mt0_idx.append(i)
            elif em.opType == 'gr_inc':
                grinc_idx.append(i)
            elif lbl == 'initC_overlap' and initc_i is None:
                initc_i = i
        if not mt0_idx or initc_i is None:
            return False
        region_start = mt0_idx[0]
        region_end = initc_i  # inclusive; MT1 grs follow at initc_i+1

        # ── Extract MT0 atoms (split each module at m0-update boundaries) ──
        def _atomize(instrs):
            atoms, cur = [], []
            for inst in instrs:
                if _is_m0(inst) and cur:
                    atoms.append(cur); cur = [inst]
                else:
                    cur.append(inst)
            if cur:
                atoms.append(cur)
            return atoms

        atoms = []  # list of (tensor, [instrs])
        for i in mt0_idx:
            t = getattr(em_list[i].source, 'tensor', '')
            for a in _atomize(list(em_list[i].instructions)):
                atoms.append((t, a))
        n_atoms = len(atoms)
        n_clusters = (n_atoms + cluster_size - 1) // cluster_size
        n_gaps = max(0, n_clusters - 1)

        # ── SRD depop pool, per tensor ──
        srd_by_tensor = {}
        for i in grinc_idx:
            t = getattr(em_list[i].source, 'tensor', '')
            srd_by_tensor.setdefault(t, []).extend(list(em_list[i].instructions))

        # ── initC split: pinned seed (all acc writes) vs free MFMA ──
        initc_full = list(em_list[initc_i].instructions)
        self._canonicalInitCInstrs = list(initc_full)
        # ALL seed (acc) writes are pinned to gap 0, ahead of every initD MFMA.
        # A v_accvgpr_write issued after an MFMA — even to a disjoint acc — contends
        # with the in-flight MFMA for the acc write port and deterministically
        # corrupts the accumulation (the codebase elsewhere guards the symmetric
        # MFMA->accvgpr_read latency window). Distributing seed-output writes into
        # post-MFMA gaps is therefore illegal, so nothing is ever collected for them.
        pinned, free_mfma = [], []
        for inst in initc_full:
            if _is_mfma(inst):
                free_mfma.append(inst)
            elif isinstance(inst, CommonInstruction) and hasattr(inst, 'dst') \
                    and getattr(inst.dst, 'regType', None) in ('v', 'acc'):
                pinned.append(inst)  # seed-source AND seed-output → before first MFMA
            else:
                # s_nop / s_wait_alu hazards, comments — keep with pinned lead
                pinned.append(inst)

        # ── LRA pool ──
        lra = list(getattr(writer, '_deferredPreloopLraModules', None) or [])

        # ── Per-tensor SRD windows: open at gap after tensor's last MT0 atom ──
        last_mt0_atom = {}
        for k, (t, _a) in enumerate(atoms):
            last_mt0_atom[t] = k
        # window_open[t] = index of the first inter-cluster gap that lies AFTER
        # tensor T's last MT0 load (= floor(last_atom / cluster_size)). NOT clamped:
        # if T's last MT0 load is in the final cluster, window_open >= n_gaps, meaning
        # no inter-cluster gap is legal — its SRD must go to the trailing block (after
        # all clusters, still before MT1), which srd_leftover handles.
        window_open = {t: last_mt0_atom[t] // cluster_size for t in last_mt0_atom}

        # ── Proportional fill ──
        gap_fill = [[] for _ in range(n_gaps)]
        # SRD: place each tensor's whole group in the earliest legal gap of its window.
        # Tensors whose window opens at/after n_gaps (last MT0 load in the final
        # cluster, e.g. the scale tensors) are left in srd_by_tensor and emitted in
        # the trailing block — placing them in any earlier gap would advance Srd{tc}
        # before that tensor's own MT0 load reads it (wrong-address load).
        for t in self.tensors:
            grp = srd_by_tensor.get(t)
            wo = window_open.get(t, 0)
            if grp and n_gaps > 0 and wo < n_gaps:
                gap_fill[wo].extend(grp)
                srd_by_tensor[t] = []
        # Pre-split free pools evenly across gaps so each gap gets a proportional
        # share of LRA *and* MFMAs rather than front-loading LRA into gap 0.
        # Each pool is split into n_gaps slices (floor/ceil); then within each gap
        # the gap's LRA slice is emitted first (covers HBM latency), MFMAs second.
        def _split(pool, n):
            """Return list of n slices, distributing remainder to early gaps."""
            base_n, rem_n = divmod(len(pool), n) if n else (0, 0)
            slices, i = [], 0
            for g in range(n):
                cnt = base_n + (1 if g < rem_n else 0)
                slices.append(pool[i:i + cnt])
                i += cnt
            return slices

        lra_slices  = _split(lra,       n_gaps) if n_gaps else []
        mfma_slices = _split(free_mfma, n_gaps) if n_gaps else []
        if n_gaps > 0:
            lra[:] = []        # consumed into slices; clear to avoid double-emit
            free_mfma[:] = []

        for g in range(n_gaps):
            if g == 0:
                gap_fill[g] = pinned + gap_fill[g]  # pinned lead precedes all MFMA
                pinned = []
            gap_fill[g].extend(lra_slices[g])
            gap_fill[g].extend(mfma_slices[g])

        # Leftovers (incl. the single-cluster n_gaps==0 case) → one trailing module
        # emitted before the (now empty) initC, still ahead of MT1 grs so any
        # unplaced SRD stays inside its window (window closes at first MT1 load).
        srd_leftover = [inst for t in self.tensors
                        for inst in (srd_by_tensor.get(t) or [])]
        trailing = pinned + srd_leftover + list(free_mfma) + list(lra)

        # ── Rebuild the region in place ──
        next_id = max((em.moduleId for em in em_list), default=-1) + 1
        new_region = []
        for c in range(n_clusters):
            chunk = atoms[c * cluster_size:(c + 1) * cluster_size]
            cluster_instrs = [inst for (_t, a) in chunk for inst in a]
            new_region.append(EmittedModule(moduleId=next_id,
                                            instructions=cluster_instrs, source=None))
            next_id += 1
            if c < n_gaps and gap_fill[c]:
                new_region.append(EmittedModule(moduleId=next_id,
                                                instructions=gap_fill[c], source=None))
                next_id += 1
        if trailing:
            new_region.append(EmittedModule(moduleId=next_id,
                                            instructions=trailing, source=None))
            next_id += 1
        # Keep the canonical initC_overlap module present (split asserts on it) but
        # emptied on the fast path; its full content lives in _canonicalInitCInstrs.
        initc_mod = em_list[initc_i]
        initc_mod.instructions = []
        new_region.append(initc_mod)

        em_list[region_start:region_end + 1] = new_region
        return True

    def _wait_gr_counts_for_ops(self, ops) -> WaitGRCounts:
        """Count GR atoms in an op sequence for a partial preloop wait."""
        counts = WaitGRCounts()
        for op in ops:
            if not isinstance(op, GRPlacement):
                continue
            tensor = op.tensor
            setattr(counts, tensor,
                    getattr(counts, tensor) + self._count_gr_atoms(op))
        return counts

    @staticmethod
    def _make_internal_label_op(name: str) -> InlineModuleOp:
        """Create a local label used to join guarded preloop paths."""
        def _build_label(_emitter):
            from rocisa.code import Label, Module
            module = Module()
            module.add(Label(name, ""))
            return module
        return InlineModuleOp(build=_build_label, label=name)

    @staticmethod
    def _make_internal_branch_op(target: str) -> InlineModuleOp:
        """Create an unconditional branch between guarded preloop paths."""
        def _build_branch(_emitter):
            from rocisa.code import Label, Module
            from rocisa.instruction import SBranch
            module = Module()
            module.add(SBranch(
                labelName=Label(target, "").getLabelName(),
                comment="join guarded preloop wait paths"))
            return module
        return InlineModuleOp(build=_build_branch,
                              label=f"branch_{target}")

    def build_preloop(self) -> EmittedSchedule:
        """Build preloop: pipeline initialization sequence before mainloop.

        PGR=0: initC only (no GR/LR pipeline, but accumulators must be zeroed
               before the first MFMA in the mainloop).

        PGR=1 sequence:
          GR(MT 0)    — all tensors, all tiles (× numUnroll if unrolled)
          initC       — accumulator zeroing, overlapped with in-flight GR
          WaitGR      — wait for global reads to land in LDS
          Sync        — barrier
          LR          — first partition, subIterK=0
          skip(LE 1, NLL)

        PGR=2 sequence:
          GR(MT 0)    — all tensors, all tiles (× numUnroll if unrolled)
          initC       — accumulator zeroing, overlapped with in-flight GR
          WaitGR      — wait for global reads to land in LDS
          Sync        — barrier
          LR          — first partition, subIterK=0
          skip(LE 1, NLL)
          GR(MT 1)    — first partition tiles (× numUnroll if unrolled)
          skip(LE 2, NGLL)

        PGR=3 sequence (one partition, one DepthU), each skip landing on the
        stage that still has that many macro tiles to consume:
          GR(MT 0), GRInc, initC, WaitGR, Sync, LR
          skip(LE 1, NLL)
          GR(MT 1)
          skip(LE 2, NGLL)       — the last of the two NGLL stages
          GRInc, GR(MT 2)
          skip(LE 3, NGLLFirst)  — the first of them

        Returns [1 partition][1 subIterK][EmittedModules] to match emit() shape.
        """
        self._preloopNgllInflight = None
        self._preloopNllSkipDrained = False
        self._preloopDefersMt0 = False
        if self.config.pgr == 0:
            # PGR=0 has no GR/LR pipeline, but the mainloop's first MFMA still
            # accumulates into D, so the accumulators must be zeroed first.
            # Emit an initC-only preloop (the PRELOOP itself is still emitted
            # unconditionally in emitMainAndExitLoops).
            self._preloop_emitted = [[self._to_emitted([self._make_initC_op()])]]
            return self._preloop_emitted

        cfg = self.config
        numK = cfg.numSubIterK
        part0 = self._partition_tile_range(0)
        all_tiles = {
            'A': MFMATileRange(0, numK, 0, cfg.numMFMATilesM),
            'B': MFMATileRange(0, numK, 0, cfg.numMFMATilesN),
        }
        lr_tiles = {
            'A':  MFMATileRange(0, cfg.lrA.k, *part0['A']),
            'B':  MFMATileRange(0, cfg.lrB.k, *part0['B']),
        }
        for tensor in cfg.dtvTensors:
            del lr_tiles[tensor]
        if cfg.hasScale and not cfg.prefetchNextPartition:
            # Scales are left out of the partition-directed prefetch.  Data local
            # reads are partition-granular, so the pre-loop's copies feed the
            # first partition's MFMAs and are genuinely live.  Scale local reads
            # are epoch-granular instead: every entry point re-reads the group
            # set before consuming it -- the mainloop at its C0 head, and the
            # NLL, NGLL and tail paths at theirs -- so a pre-loop copy would be
            # overwritten before use on every path out of here.  The exception
            # is the entry scales, which the loop reads in the body ahead of
            # the epoch: _make_lr_all_tensors seeds those.
            lr_tiles['SA'] = MFMATileRange(0, cfg.lrSA.k, *part0['A'])
            lr_tiles['SB'] = MFMATileRange(0, cfg.lrSB.k, *part0['B'])

        initC_op = self._make_initC_op()

        if cfg.pgr == 1:
            maxUnroll = max(cfg.numUnroll.values()) if cfg.numUnroll else 1
            if maxUnroll > 1:
                preloop_ops = []
                for uid in range(maxUnroll):
                    preloop_ops.extend(self._make_gr_all_tensors_uid(0, all_tiles, uid))
                    preloop_ops.extend(self._make_depops_uid(GRIncOp, uid))
                emitted = self._to_emitted([
                    *preloop_ops,
                    initC_op,
                    WaitGROp(wait_gr_counts=WaitGRCounts()),
                    SyncOp(),
                    *self._make_preloop_lrs(lr_tiles),
                    SkipOp(compare='LE', value=1, target='NLL'),
                ])
            else:
                grs = self._make_gr_all_tensors(0, all_tiles, ringPreloop=True)
                lrs = self._make_preloop_lrs(lr_tiles)
                wait_gr = WaitGROp(wait_gr_counts=WaitGRCounts())
                loop_order_grs = (self._make_preloop_loop_order_grs()
                                  if self._progressive_first_wait_applies() else None)
                if loop_order_grs is not None:
                    grs = loop_order_grs
                    wait_gr = WaitGROp(wait_gr_counts=self._first_wait_counts(grs, lrs),
                                       progressive=True)
                emitted = self._to_emitted([
                    *grs,
                    initC_op,
                    wait_gr,
                    SyncOp(),
                    *lrs,
                    SkipOp(compare='LE', value=1, target='NLL'),
                ])
        elif cfg.pgr == 3:
            # The GRInc after a batch advances the SRD to the next macro tile
            # and the LDS write to the next buffer.  The MT1 batch's own
            # increment sits behind the LE 2 skip, where it would otherwise
            # run once too often for the NGLL that keeps one itself.
            emitted = self._to_emitted([
                *self._make_gr_all_tensors(0, all_tiles, ringPreloop=True),
                *self._make_depops_all_tensors(GRIncOp),
                initC_op,
                WaitGROp(wait_gr_counts=WaitGRCounts()),
                SyncOp(),
                *self._make_preloop_lrs(lr_tiles),
                SkipOp(compare='LE', value=1, target='NLL'),
                *self._make_preloop_mt1_grs(1),
                SkipOp(compare='LE', value=2, target='NGLL'),
                *self._make_depops_all_tensors(GRIncOp),
                *self._make_preloop_mt1_grs(2),
                *self._make_dtv_ring_reissue(),
                SkipOp(compare='LE', value=3, target='NGLLFirst'),
            ])
        else:
            # The MT1 batch carries no scale load under a dual period (see
            # _preloop_mt1_drops_scale), so its MT0 increment has nothing left
            # to seed: leaving it in would advance the scale SRD past the epoch
            # the mainloop is about to load.
            skipScaleInc = cfg.dualPeriodScale
            gl2_preloop_ops = []
            if cfg.pgl > 0:
                gl2_preloop_ops.append(GL2PrefetchOp())
                if cfg.pgl == 2:
                    gl2_preloop_ops.append(GL2PrefetchIncOp())
                    gl2_preloop_ops.append(GL2PrefetchOp())
            maxUnroll = max(cfg.numUnroll.values()) if cfg.numUnroll else 1
            # GR reorder: hoist MT1 GRs before WaitGR with a partial
            # vmcnt(N_gr1) so both prefetch batches are in flight at once. This
            # is independent of the MT0 clustering above. Off outside MXF4 so
            # other subtile kernels keep develop's emission order.
            do_reorder = bool(self._kernel) and isMxf4SubtilePath(self._kernel)
            if maxUnroll > 1:
                preloop_ops = []
                for uid in range(maxUnroll):
                    preloop_ops.extend(self._make_gr_all_tensors_uid(0, all_tiles, uid))
                    preloop_ops.extend(self._make_depops_uid(GRIncOp, uid,
                                                             holdOnLastIter=True,
                                                             skipScale=skipScaleInc))
                mt1_ops = []
                mt1_grs_only = []
                for uid in range(maxUnroll):
                    uid_grs = self._make_preloop_mt1_grs_uid(uid)
                    mt1_grs_only.extend(uid_grs)
                    mt1_ops.extend(uid_grs)
                    mt1_ops.extend(self._make_depops_uid(GRIncOp, uid,
                                                         skipScale=skipScaleInc))
                if do_reorder:
                    # GR reorder (Experiment 3): MT1 GRs issued before WaitGR so both
                    # MT0 and MT1 prefetch batches are in-flight simultaneously.
                    # vmcnt is set to N_gr1 (not 0) so GR0 is drained while GR1 remains
                    # in-flight past the barrier, to be drained by the mainloop's own
                    # per-subIterK WaitGROp before ds_reads(MT1).
                    emitted = self._to_emitted([
                        *preloop_ops,
                        initC_op,
                        *mt1_ops,                              # ← moved before WaitGR
                        WaitGROp(wait_gr_counts=self._gr1_wait_counts(mt1_grs_only)),
                        SyncOp(),
                        *self._make_preloop_lrs(lr_tiles),
                        SkipOp(compare='LE', value=1, target='NLL'),
                        *gl2_preloop_ops,
                        SkipOp(compare='LE', value=2, target='NGLL'),
                    ])
                else:
                    self._preloopNgllInflight = self._wait_gr_counts_for_ops(mt1_ops)
                    # Both arms below reach skip(LE 1, NLL) only through a zero-count
                    # WaitGR and the barrier: the MT1 arm is entered on LoopCounter > 1.
                    self._preloopNllSkipDrained = True
                    if self.config.uniformPgrEpoch:
                        mt1_counts = self._wait_gr_counts_for_ops(mt1_ops)
                        no_mt1_label = "SubtilePreloopNoMT1"
                        wait_done_label = "SubtilePreloopWaitDone"
                        emitted = self._to_emitted([
                            *preloop_ops,
                            initC_op,
                            SkipOp(compare='LE', value=1, target=no_mt1_label,
                                   rawLabel=True,
                                   branchComment="skip MT1 prefetch on NLL path"),
                            *mt1_ops,
                            WaitGROp(wait_gr_counts=mt1_counts),
                            self._make_internal_branch_op(wait_done_label),
                            self._make_internal_label_op(no_mt1_label),
                            WaitGROp(wait_gr_counts=WaitGRCounts()),
                            self._make_internal_label_op(wait_done_label),
                            SyncOp(),
                            *self._make_preloop_lrs(lr_tiles),
                            SkipOp(compare='LE', value=1, target='NLL'),
                            *gl2_preloop_ops,
                            SkipOp(compare='LE', value=2, target='NGLL'),
                        ])
                    else:
                        # Reorder off: MT1 after the NLL skip, full vmcnt(0) drain.
                        emitted = self._to_emitted([
                            *preloop_ops,
                            initC_op,
                            WaitGROp(wait_gr_counts=WaitGRCounts()),
                            SyncOp(),
                            *self._make_preloop_lrs(lr_tiles),
                            SkipOp(compare='LE', value=1, target='NLL'),
                            *mt1_ops,
                            *gl2_preloop_ops,
                            SkipOp(compare='LE', value=2, target='NGLL'),
                        ])
            else:
                mt1_grs = self._make_preloop_mt1_grs()
                if do_reorder:
                    # Emit the clean, unclustered GR-reorder op list. On the
                    # single-DU MXF4 path, the post-populate pass
                    # _interleave_preloop_filler (called from emitMainAndExitLoops)
                    # rewrites this into clusters with distributed filler at the
                    # INSTRUCTION level, where it can respect per-tensor SRD windows and
                    # the initC seed→MFMA ordering that op-level clustering could not.
                    emitted = self._to_emitted([
                        *self._make_gr_all_tensors(0, all_tiles, ringPreloop=True),
                        *self._make_depops_all_tensors(GRIncOp, holdOnLastIter=True,
                                                       skipScale=skipScaleInc),
                        initC_op,
                        *mt1_grs,                              # ← moved before WaitGR
                        WaitGROp(wait_gr_counts=self._gr1_wait_counts(mt1_grs)),
                        SyncOp(),
                        *self._make_preloop_lrs(lr_tiles),
                        SkipOp(compare='LE', value=1, target='NLL'),
                        *gl2_preloop_ops,
                        SkipOp(compare='LE', value=2, target='NGLL'),
                    ])
                else:
                    self._preloopNgllInflight = self._wait_gr_counts_for_ops(mt1_grs)
                    # As above: skip(LE 1, NLL) is reached only through a zero-count
                    # WaitGR and the barrier.
                    self._preloopNllSkipDrained = True
                    if self.config.uniformPgrEpoch:
                        mt1_ops = self._make_preloop_mt1_grs()
                        mt0_grs = self._make_gr_all_tensors(0, all_tiles, ringPreloop=True)
                        deferred = []
                        if (self._defersPreloopMt0() and self._c0ReadsBehindMt1Wait(
                                self._wait_gr_counts_for_ops(mt1_ops))):
                            mt0_grs, deferred = self._order_preloop_mt0_by_first_reads(
                                mt0_grs, lr_tiles)
                            self._preloopDefersMt0 = bool(deferred)
                        mt1_counts = self._wait_gr_counts_for_ops([*deferred, *mt1_ops])
                        no_mt1_label = "SubtilePreloopNoMT1"
                        wait_done_label = "SubtilePreloopWaitDone"
                        emitted = self._to_emitted([
                            *mt0_grs,
                            *deferred,
                            *self._make_depops_all_tensors(GRIncOp,
                                                           skipScale=skipScaleInc),
                            initC_op,
                            SkipOp(compare='LE', value=1, target=no_mt1_label,
                                   rawLabel=True,
                                   branchComment="skip MT1 prefetch on NLL path"),
                            *mt1_ops,
                            WaitGROp(wait_gr_counts=mt1_counts),
                            self._make_internal_branch_op(wait_done_label),
                            self._make_internal_label_op(no_mt1_label),
                            WaitGROp(wait_gr_counts=WaitGRCounts()),
                            self._make_internal_label_op(wait_done_label),
                            SyncOp(),
                            *self._make_preloop_lrs(lr_tiles),
                            SkipOp(compare='LE', value=1, target='NLL'),
                            *gl2_preloop_ops,
                            SkipOp(compare='LE', value=2, target='NGLL'),
                        ])
                    else:
                        # Reorder off: MT1 after the NLL skip, full vmcnt(0) drain at the
                        # barrier. PGRCS MT0 clustering still applies — the region up to
                        # initC is unchanged, so _interleave_preloop_filler still rewrites it.
                        emitted = self._to_emitted([
                            *self._make_gr_all_tensors(0, all_tiles, ringPreloop=True),
                            *self._make_depops_all_tensors(GRIncOp, holdOnLastIter=True,
                                                           skipScale=skipScaleInc),
                            initC_op,
                            WaitGROp(wait_gr_counts=WaitGRCounts()),
                            SyncOp(),
                            *self._make_preloop_lrs(lr_tiles),
                            SkipOp(compare='LE', value=1, target='NLL'),
                            *mt1_grs,
                            *self._make_dtv_ring_reissue(),
                            *gl2_preloop_ops,
                            SkipOp(compare='LE', value=2, target='NGLL'),
                        ])

        self._preloop_emitted = [[emitted]]
        return self._preloop_emitted

    def _emitLoop(self, writer, kernel, label, emitted_3d, schedule=True,
                  injectAfterPartition=None, injectBeforeSlot=None):
        """Emit a loop section from a 3D emitted structure.

        emitted_3d: [partition][subIterK][EmittedModule]

        injectAfterPartition: {partition index: Module} spliced in once that
        partition's K reduction is complete. The staged fused store uses this to
        drain partition p's D tiles while partition p+1 is still accumulating.

        injectBeforeSlot: {(partition, subIterK): Module} emitted ahead of that
        slot, before its reads are scheduled. The four-deep tail uses it to put
        the second wait/barrier in front of the first read of the in-flight
        unroll half.

        When schedule=True and a group has MFMAs, calls instructionSchedule
        for interleaving. When schedule=False, emits instructions sequentially.
        """
        from .InstructionScheduler import (
            instructionSchedule, instructionScheduleHalf, mxFollowerSlots,
            _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT, _MIN_MFMA_GAP_DS_READ_TO_WAIT_GFX1250,
        )
        from .InstructionPredicates import _isDsRead, _registerIndex
        from .SchedulePasses import (
            issueSaluFirst, keepValuBehindLeader,
            placeTailScaleRefreshes, readInOpeningBarrierGap, dropDominatedLgkmWaits,
            relaxWaitGrForOutstandingStores,
            spillC0ScaleRefreshes,
        )
        from .ScheduleChecks import (
            checkEntryScaleUses, checkScaleLoadsRetireBeforeEntryReads,
            lateScaleReadsPrecedeSecondHalf)
        from .WaitAluInsertion import (
            insertLRSwapRawWaitAlu, setMatrixReuse, insertLRSwapWarWaitAlu)
        from rocisa.code import Module, Label
        from rocisa.container import sgpr
        from rocisa.instruction import SCmpEQU32, SCBranchSCC0, SCBranchSCC1, SMovB32

        # gfx1250 needs a larger ds_read->waitcnt gap.
        isGfx1250 = writer.states.archCaps.get("HasWmmaArbStallBit", False)
        minGapDsReadToWait = (_MIN_MFMA_GAP_DS_READ_TO_WAIT_GFX1250
                              if isGfx1250
                              else _MIN_MFMA_GAP_DS_READ_TO_WAIT_DEFAULT)
        followerSlots = (mxFollowerSlots(writer.states.miLatencyLeft)
                         if self.halfDisjoint else None)

        module = Module(label)
        self._regionLabels.add(label)
        module.addComment0(f"{label} start")
        use_pap_preloop_skip = (
            label == "PRELOOP"
            and kernel.get("UseSubtileImpl")
            and kernel.get("PrefetchAcrossPersistent")
            and hasStaticAssignment(kernel)
        )
        pap_merge_label = Label("SubtilePAPPreloopFirstGRMerge", "") if use_pap_preloop_skip else None
        skipping_first_gr_group = False
        first_gr_group_done = False
        # Partition p's drain rides inside partition p+1 rather than in front of it,
        # so it is built into a per-partition module first and only appended once the
        # scatter has had its chance. Carried across one partition, never further:
        # holding it longer would keep the store's source registers live across more
        # of the loop for no extra cover.
        pendingDrain = None
        body_mfma_base = 0
        # The logical schedule places the next epoch's entry scale reads in
        # this body's last partition.  Which MFMA gap each takes there is
        # placeTailScaleRefreshes's choice once the body is assembled; the
        # tail cells only keep those gaps free of loads.
        shadow_entries = None
        if schedule:
            emitted_3d, shadow_entries = self._takeEntryScaleReads(emitted_3d)
        if schedule and (label.startswith("MAINLOOP") or self._isExitBody(
                label.removesuffix("_INIT").removesuffix("_FUSED"))):
            # The late ring's A loads fill registers, not LDS, and their MTs start at the body's own: left in,
            # they would make the LDS read check ask for loads of the MTs the preloop fills.
            self._mainLoopOrigins.update(
                (id(inst), (label, em.opType, em.source.tensor,
                            em.source.mtIteration, em.source.tiles))
                for partition_emitted in emitted_3d
                for em_list in partition_emitted
                for em in em_list if em.opType in ("lr", "gr")
                and not (em.opType == "gr" and self._is_dtv_ring_tensor(em.source.tensor))
                for inst in em.instructions)
        splitCells = (schedule and self.halfDisjoint
                      and injectAfterPartition is None and injectBeforeSlot is None)
        # (partition, cell) of the second cell of each cell split below.
        secondCells = set()
        if splitCells:
            # A balanced read takes a gap behind the opener and stays
            # minGapDsReadToWait MFMAs ahead of its consumer's wait.
            if BALANCE_MIN_LEAD_MFMAS < minGapDsReadToWait + 2 and any(
                    em.opType == "lr" and em.source.balancedCurrentCell
                    for partition_emitted in emitted_3d
                    for em_list in partition_emitted for em in em_list):
                raise RuntimeError(
                    "BALANCE_MIN_LEAD_MFMAS leaves no gap for a balanced read")
            whole = emitted_3d
            emitted_3d = self._splitBalancedCells(
                emitted_3d, minGapDsReadToWait, mustSplit=label.startswith("MAINLOOP"))
            # A cell that is not one handed in is a piece of a split cell;
            # the pieces of a cell follow each other.
            for pi, (cells, pieces) in enumerate(zip(whole, emitted_3d)):
                piece = 0
                for k, cell in enumerate(pieces):
                    piece = 0 if any(cell is given for given in cells) else piece % 2 + 1
                    if piece == 2:
                        secondCells.add((pi, k))

        def cellMarker(pi, k):
            """The comment ahead of cell k of partition pi. A split cell's
            second cell is the same K step as its first, not the next."""
            ahead = sum((pi, j) in secondCells for j in range(k + 1))
            marker = f"partition={pi} subIterK={k - ahead}"
            if (pi, k) in secondCells:
                marker += " from its balanced read's consumer"
            return marker

        # A half-disjoint main loop schedules all cells of a half with more
        # than one partition together, so its loads and reads share the
        # half's MFMA gaps.
        half_cells = {}
        steady = self._isSteadyBody(label)
        if (schedule and self.halfDisjoint and steady
                and injectAfterPartition is None and injectBeforeSlot is None):
            numP = len(emitted_3d)
            for half in (range(numP // 2), range(numP // 2, numP)):
                cells = [(pi, k) for pi in half
                         for k in range(len(emitted_3d[pi]))]
                if len(half) > 1 and all(
                        any(em.opType == "mfma" for em in emitted_3d[pi][k])
                        for pi, k in cells):
                    for cell in cells:
                        half_cells[cell] = cells
        if splitCells:
            # A partition split at a balanced read is scheduled as one group
            # in every body, so the read can take the gaps ahead of its cell.
            for pi, partition_emitted in enumerate(emitted_3d):
                cells = [(pi, k) for k in range(len(partition_emitted))]
                if len(cells) > 1 and cells[0] not in half_cells:
                    for cell in cells:
                        half_cells[cell] = cells
        # The tail the entry scale reads may take: the second half of a
        # half-disjoint body.
        numP = self.config.numPartitions
        shadow_tail = range(numP // 2, numP)
        shadow_reserve = list(shadow_entries) if shadow_entries else None
        for pi, partition_emitted in enumerate(emitted_3d):
            # Partition 0 has no inbound drain, so it used to write straight into
            # the loop module and could not be woven into. Its own stage is the one
            # that fixes where the first store lands, so give every partition a
            # module of its own whenever a staged drain is in play.
            _ownModule = pendingDrain is not None or injectAfterPartition is not None
            partModule = Module(f"{label}_part{pi}") if _ownModule else module
            for k, em_list in enumerate(partition_emitted):
                half_group = half_cells.get((pi, k))
                if half_group is not None and half_group[0] != (pi, k):
                    continue
                partModule.addComment0(cellMarker(pi, k))
                if injectBeforeSlot is not None:
                    _pre = injectBeforeSlot.get((pi, k))
                    if _pre is not None:
                        partModule.add(_pre)
                has_mfma = any(em.opType == 'mfma' for em in em_list)

                if schedule and em_list and has_mfma:
                    current_mfmas = sum(
                        len(em.instructions)
                        for em in em_list
                        if em.opType == "mfma")
                    if half_group is not None:
                        markers = Module()
                        for gpi, gk in half_group[1:]:
                            markers.addComment0(cellMarker(gpi, gk))
                        group_lists = [emitted_3d[gpi][gk] for gpi, gk in half_group]
                        with _oddScaleErrorIn(writer, label):
                            partModule.add(instructionScheduleHalf(
                                group_lists,
                                minGapDsReadToWait=minGapDsReadToWait,
                                mfmaBase=body_mfma_base,
                                scaleShadows=(
                                    shadow_reserve if pi in shadow_tail else None),
                                cellComments=markers.items(),
                                followerSlots=followerSlots,
                                relaxedFences=self._relaxedFences))
                        body_mfma_base += sum(
                            len(em.instructions)
                            for group_list in group_lists
                            for em in group_list if em.opType == "mfma")
                        continue
                    with _oddScaleErrorIn(writer, label):
                        scheduled = instructionSchedule(
                            em_list,
                            multiDU=self._is_multi_du(),
                            minGapDsReadToWait=minGapDsReadToWait,
                            partitionPrefetch=self.config.prefetchNextPartition,
                            mfmaBase=body_mfma_base,
                            halfDisjoint=self.halfDisjoint,
                            scaleShadows=(
                                shadow_reserve if pi in shadow_tail else None),
                            followerSlots=followerSlots)
                    body_mfma_base += current_mfmas
                    partModule.add(scheduled)
                else:
                    for em in em_list:
                        if use_pap_preloop_skip and not first_gr_group_done:
                            if em.opType == 'gr':
                                if not skipping_first_gr_group:
                                    partModule.add(SBitcmp1B32(src0=sgpr("PersistentPrefetchState"), src1=0,
                                                         comment="Subtile PAP: first PRELOOP GR already issued?"))
                                    partModule.add(SCBranchSCC1(labelName=pap_merge_label.getLabelName(),
                                                            comment="skip first PRELOOP GR group if primed"))
                                    skipping_first_gr_group = True
                            elif skipping_first_gr_group:
                                partModule.add(pap_merge_label)
                                partModule.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=0,
                                                   comment="Subtile PAP: clear after first PRELOOP GR merge"))
                                first_gr_group_done = True
                        for inst in em.instructions:
                            partModule.add(inst)
            # What partition pi's own drain can still weave into: pi's module with
            # pi-1's drain already scattered through it. Held back from `module`
            # until pi's drain has had its chance at those same MFMAs.
            selfCover = None
            if pendingDrain is not None:
                selfCover = self._weaveStagedDrainIntoPartition(partModule, pendingDrain, f"{label}_p{pi}")
                if selfCover is None:  # no MFMA to hide behind: keep the drain in order
                    module.add(partModule)
                    for unit in pendingDrain:
                        for item in unit:
                            module.add(item)
                pendingDrain = None
            elif _ownModule:
                # No inbound drain, but this partition still owns its module so its
                # own stage can be woven into it below.
                selfCover = partModule
            if injectAfterPartition is not None:
                staged = injectAfterPartition.get(pi)
                if staged is not None:
                    units = self._plsinStageDrainUnits(staged)
                    # First chance: this partition's own MFMAs, where the bars that
                    # pin each unit actually live, so a unit can go in as soon as
                    # its accumulators are final rather than a whole partition later.
                    # Whatever cannot be covered here falls through to the old route.
                    if units and selfCover is not None:
                        earlyWoven, units = self._weaveStageDrainIntoOwnPartition(
                            selfCover, units, f"{label}_p{pi}",
                            writer.states.subtileAbsRowAddr)
                        if earlyWoven is not None:
                            selfCover = earlyWoven
                    if units and pi + 1 < len(emitted_3d):
                        pendingDrain = units  # defer to the next partition's MFMAs
                    elif not units:
                        pass  # fully placed in this partition
                    else:
                        # No next partition to defer to, so the partition's own
                        # trailing MFMAs are the last cover available: they finalize
                        # the later subtiles while the earlier ones are already
                        # storable, so the drain can ride them subtile by subtile.
                        lastWoven = (self._weaveLastPartitionDrain(selfCover, units,
                                                                  f"{label}_p{pi}",
                                                                  writer.states.subtileAbsRowAddr)
                                     if units and selfCover is not None else None)
                        if lastWoven is not None:
                            selfCover = lastWoven
                        else:
                            if selfCover is not None:
                                module.add(selfCover)
                                selfCover = None
                            module.add(staged)
            if selfCover is not None:
                module.add(selfCover)
        if shadow_entries:
            # The spill, the scale-load wait and the entry scale ranks below
            # all read C0's schedule.
            if label.startswith("MAINLOOP") and self._mainloopC0Schedule is None:
                raise RuntimeError(
                    f"{label}: entry scale reads with no MAINLOOP_C0 schedule to hold them to")
            # A half-disjoint body's last barrier opens its second half.
            finalPartitionMfmas = sum(
                (r['A'][1] - r['A'][0]) * (r['B'][1] - r['B'][0])
                * self.config.numSubIterK
                for r in map(self._partition_tile_range, shadow_tail))
            leftovers = placeTailScaleRefreshes(
                module, shadow_entries, finalPartitionMfmas, followerSlots)
            # What this body reads for the epoch after it (checkScalePrefetchPaths): every entry in an
            # exit body, and in a loop body the ones its tail had a gap for (the rest are spilled as
            # copies into the bodies that consume them).
            spilled = [id(entry) for entry in leftovers or ()] if label.startswith("MAINLOOP") else []
            self._nextEpochScaleReads += [entry["read"] for entry in shadow_entries if id(entry) not in spilled]
            if label.startswith("MAINLOOP"):
                # The reads left their cells before scheduling, so they must
                # land somewhere: not an assert, which `python -O` would strip.
                if leftovers is None:
                    raise RuntimeError(
                        "no barrier in the loop tail for the entry scale reads")
                # The next C0 follows this tail, and so does the NGLL its
                # exit runs: both take the reads the tail had no gap for.
                self._entryScaleSpill = leftovers
                if leftovers:
                    # spillC0ScaleRefreshes MUTATES _mainloopC0Schedule (it inserts
                    # the tail-overflow reads), so it must run even under
                    # `python -O`; an `assert` would strip the spill and silently
                    # drop those reads. Call it, then raise on failure.
                    if not spillC0ScaleRefreshes(
                            self._mainloopC0Schedule, leftovers):
                        raise RuntimeError(
                            "the loop tail's entry scale reads could not spill "
                            "into the next C0")
            else:
                # An exit body ahead of the NLL.  The loop's epoch-start reads
                # left the current epoch in the entry VGPRs, which this body
                # still consumes; the NLL is the next epoch, and its opening
                # wait retires these reads before its first scaled MFMA.  The
                # reads the tail had no gap for follow the last MFMA.
                for entry in (shadow_entries if leftovers is None else leftovers):
                    read = entry["read"]
                    read.comment = (
                        f"{getattr(read, 'comment', '')}; "
                        "load next scale epoch for NLL after NGLL; "
                        f"{entry['tensor']} canonical=v{entry['canonicalVgpr']}"
                    )
                    module.add(read)
        if use_pap_preloop_skip and skipping_first_gr_group and not first_gr_group_done:
            module.add(pap_merge_label)
            module.add(SMovB32(dst=sgpr("PersistentPrefetchState"), src=0,
                               comment="Subtile PAP: clear after first PRELOOP GR merge"))
        module.addComment0(f"{label} end")
        # The staged drain is woven in above, after each subIterK was scheduled,
        # so this is the first point at which the D stores and the wait_gr counts
        # are visible together.
        module = relaxWaitGrForOutstandingStores(module)
        if shadow_entries and label.startswith("MAINLOOP"):
            # The second-half opener's logical count (_apply_half_disjoint_sync)
            # retires the scale loads; hold the final order to it.
            checkScaleLoadsRetireBeforeEntryReads(
                self._mainloopC0Schedule, module,
                {entry["canonicalVgpr"] for entry in shadow_entries})
        # SCHED_MODE 2: guard the LR offset-swap -> ds_read RAW hazard once, against
        # the final post-schedule order (no-op on other archs).
        module = insertLRSwapRawWaitAlu(module, writer, kernel)
        # gfx1250: enable WMMA matrix-A reuse on the final post-schedule order.
        module = setMatrixReuse(module, writer, kernel, 'a')
        module = setMatrixReuse(module, writer, kernel, 'b')
        # PGR=0 only: the unprefetched loop puts the ds_read of an LR offset
        # right before the swap that overwrites it.  PGR>=1 prefetch separates
        # them (swap hoisted ahead, dscnt drain between), so no WAR can form.
        if self.config.pgr == 0 and label.startswith("MAINLOOP"):
            module = insertLRSwapWarWaitAlu(module, writer, kernel)
        # Cluster barrier: splice both halves against the final post-schedule order.
        # Signal goes right after the mainloop's existing workgroup barrier (reusing
        # that sync); the wait is appended at the end to hide its cross-CU latency.
        from .ClusterBarrier import insertClusterBarrier
        module = insertClusterBarrier(module, writer, kernel)

        def lr_reads(selected):
            return [inst
                    for partition_emitted in emitted_3d
                    for em_list in partition_emitted
                    for em in em_list
                    if em.opType == "lr" and selected(em.source)
                    for inst in em.instructions if _isDsRead(inst)]

        def is_data_lr(lr):
            return lr.tensor in ("A", "B")

        if schedule and shadow_entries and label.startswith("MAINLOOP"):
            # The ranks place_LRs gave the entry scales are logical; hold the
            # scheduled bodies to them. The reads sit in this body, the last
            # of the loop; their first consumers are in C0.
            checkEntryScaleUses(self._mainloopC0Schedule, shadow_entries, "firstC0Mfma")
            checkEntryScaleUses(module, shadow_entries, "lastC1Mfma")
        if label == "MAINLOOP_C0":
            self._mainloopC0Schedule = module
            self._mainloopC0DataReads = lr_reads(is_data_lr)
            if self.halfDisjoint and self._entry_scales_qualify():
                # The epoch-start scale reads: every one this body issues.
                if not lateScaleReadsPrecedeSecondHalf(
                        module,
                        {_registerIndex(inst.dst)
                         for inst in lr_reads(lambda lr: lr.tensor in ("SA", "SB"))},
                        self._first_half_mfmas()):
                    raise RuntimeError(
                        "a late C0 scale read is not ahead of the second-half barrier")
        # The NLL keeps its exit schedule but takes the same body post-passes.
        # Its FUSED copy is excluded: the woven stores are placed against it.
        bodyPasses = steady or self._isNllBody(label)
        if bodyPasses and self.halfDisjoint:
            dropDominatedLgkmWaits(module)
        if self.halfDisjoint and bodyPasses:
            barrier_gap_reads = (label == "MAINLOOP_C1" and self.config.dualPeriodScale
                                 and self._mainloopC0Schedule is not None)
            # The moved read can leave a VALU leading its old gap, so the
            # VALU-leader pass sees each body after the move.
            if barrier_gap_reads:
                readInOpeningBarrierGap(module, lr_reads(is_data_lr))
            issueSaluFirst(module)
            keepValuBehindLeader(module, followerSlots)
            # C1 still places scale refreshes in C0, so C0 is final only here.
            if barrier_gap_reads:
                readInOpeningBarrierGap(self._mainloopC0Schedule, self._mainloopC0DataReads)
                keepValuBehindLeader(self._mainloopC0Schedule, followerSlots)
        if self._entryScaleSpill is not None and self._followsLoopTail(label):
            self._placeEntryScaleSpill(module, self._entryScaleSpill)
            if self.halfDisjoint:
                keepValuBehindLeader(module, followerSlots)
        # The order as scheduled.  _holdScaleFixesInFinalOrder repeats this once the
        # loop is complete; it is done here as well because the passes that run in
        # between (the C0 edits made while C1 is emitted, the wait and barrier
        # drops) place against the padded order, and a region that fails names
        # itself before the regions behind it are built.
        self._padAndCheckScaleFixes(writer, module, label)
        return module

    def _padAndCheckScaleFixes(self, writer, module, where):
        """Hold the scale fix-ups of one loop region to the order module has now.

        Every scale register of a group-read tensor (odd MIWaveTile) has to be
        read, waited for and fixed before it is used (checkScaleFixOrder).
        gfx950: a fix-up is a VALU write and needs two instructions before the
        MFMA that reads the register (gfx1250 waits otherwise), so it is
        padded first.  The pad is made in place: MAINLOOP_C0 is kept
        (_mainloopC0Schedule) and edited again while C1 is emitted, and the
        loops of the fused-store arms are kept in _fusedExitArms, so a region
        must stay the same object.  Kernels without group-read scales are not
        touched.
        """
        if not self.config.scaleGroupReadTensors:
            return
        scaleInfo = self._emitter.tileInfoMap
        selectors = {scaleInfo[t].scalePermSelVgpr for t in self.config.scaleGroupReadTensors}
        if not writer.states.archCaps.get("HasWmmaArbStallBit", False):
            _padScaleFixesInPlace(module, selectors)
        checkScaleFixOrder(module, selectors, "%s: %s" % (writer.states.kernelName, where))

    def _holdScaleFixesInFinalOrder(self, writer, containers):
        """Pad and check the scale fix-ups of every loop region once more, in its final order.

        _emitLoop does both when a region is emitted, but a half-disjoint
        region is edited after that: emitting MAINLOOP_C1 moves reads and VALU
        in MAINLOOP_C0, and the passes over the finished loop and its exits
        drop waits and barriers (dropRelaxedFencesThatRetireNothing,
        _dropExitDominatedLgkmWaits, _dropRedundantExitSyncs).  A dropped
        instruction can leave a fix-up closer to its MFMA than the two slots
        a VALU write needs, and a dropped relaxed wait is one the order check
        counted on, so both are redone on what is emitted.

        The regions are the modules of containers that _emitLoop named, and
        the loops of the fused-store arms (_fusedExitArms): the loop of an
        arm that was woven with hoisted instructions is a module of another
        name, and _dropRedundantExitSyncs edits it like any other exit.
        """
        from .InstructionPredicates import _isCodeModule
        if not self.config.scaleGroupReadTensors:
            return
        held = set()

        def hold(region, label):
            if id(region) not in held:
                held.add(id(region))
                self._padAndCheckScaleFixes(writer, region, "%s (final order)" % label)

        def walk(container):
            for item in container.items():
                if not _isCodeModule(item):
                    continue
                if getattr(item, "name", None) in self._regionLabels:
                    hold(item, item.name)
                else:
                    walk(item)

        for container in containers:
            walk(container)
        for label, modules in self._fusedExitArms.items():
            hold(modules[0], label)

    def _checkScalePrefetchPaths(self, writer, module):
        """Hold the scale reads of a kernel that prefetches entry scales to checkScalePrefetchPaths, in the final order.

        module is the preloop, the loop and every exit, after the last pass
        that moves or drops an instruction (the pad of
        _holdScaleFixesInFinalOrder included).  An even kernel is held to it
        like an odd one: it has no selector register and no fix-up.

        The walk covers what is in module, the fused-store arms included.
        The tail loop is emitted behind it (emitTailLoop) with registers of
        its own, and is covered by the rule that no path leaves module with
        a read in flight.  A kernel with a four-deep tail is refused.
        """
        from .InstructionPredicates import _isCodeModule
        from .SubtileScaleEmit import OddScaleSchemeError
        nextEpoch, self._nextEpochScaleReads = self._nextEpochScaleReads, []
        if not (self.halfDisjoint and self._entry_scales_qualify()):
            return
        where = "%s: scale prefetch (final order)" % writer.states.kernelName
        # The four-deep tail is another schedule, with registers of its own primed by a
        # separate read pass (_build_tail_merged); the reads it places are not the ones
        # handed over here, so its bodies cannot be held to the next-epoch rule.
        # TODO: support the four-deep tail for MXFP8 and for odd wave tiles. Today it is
        # built only for MXFP4 MT256x256 (plsinBlockSchedTile), which never prefetches
        # entry scales this way, so the two cannot meet. Extending the tail to MXFP8 or
        # to an odd MIWaveTile needs this check to walk the tail's bodies (its primed
        # registers and the reads its own scheduler places) before this refusal goes.
        if self._tail_merged_scheduler is not None:
            raise OddScaleSchemeError(
                "%s: the kernel prefetches entry scales and has a four-deep tail, whose bodies this check does not walk" % where)
        # The loop of a fused-store arm (NGLL_C<n>_INIT, NLL_C<n>_FUSED) is woven with
        # hoisted instructions into a module of another name, and the arm's store runs
        # behind it: _fusedExitArms has both.
        regions = {id(arm): (label if position == 0 else "%s store" % label)
                   for label, modules in self._fusedExitArms.items() for position, arm in enumerate(modules)}
        named = set()

        def walk(container):
            for item in container.items():
                if _isCodeModule(item):
                    named.add(id(item))
                    if id(item) not in regions and getattr(item, "name", None) in self._regionLabels:
                        regions[id(item)] = item.name
                    walk(item)

        walk(module)
        missing = sorted(label for label, modules in self._fusedExitArms.items() if any(id(arm) not in named for arm in modules))
        if missing:
            raise OddScaleSchemeError("%s: the fused-store arms %s are not part of the loop and its exits" % (where, ", ".join(missing)))
        scaleInfo = self._emitter.tileInfoMap
        selectors = {scaleInfo[t].scalePermSelVgpr for t in self.config.scaleGroupReadTensors}
        counts = checkScalePrefetchPaths(module, selectors, where, regions, {id(read) for read in nextEpoch})
        # A pass that rebuilt the reads would leave the next-epoch rule with nothing to look at.
        if counts["nextEpochReads"] != len(nextEpoch):
            raise OddScaleSchemeError("%s: %d of the %d scale reads placed for the next epoch are in the final order"
                                      % (where, counts["nextEpochReads"], len(nextEpoch)))

    def _followsLoopTail(self, label) -> bool:
        """The NGLL copies the exit from the loop's last body runs."""
        ngll = f"NGLL_C{self.unroll_factor - 1}"
        return label in (ngll, f"{ngll}_INIT")

    @staticmethod
    def _splitBalancedCells(emitted_3d, minGapDsReadToWait, mustSplit=False):
        """Split a cell at the MFMA its balanced current-cell read feeds.

        The logical schedule puts the read in partition 0 and names the first
        MFMA that reads it (LRPlacement.consumerMfmaRank). Emitted as one
        cell, the read's wait sits ahead of the partition's first MFMA, and
        the read ahead of that. Split at the consumer, the first cell keeps
        the opener, the balanced read and the loads, and has the MFMAs before
        the consumer behind a wait of their own; the second is the read's
        wait and the MFMAs from the consumer on. That is the shape the half
        scheduler already handles: a cell's reads feed the next cell and
        retire at the next cell's wait.

        The reads that followed the balanced one in its path feed a later
        partition. They go with the second cell when more than
        minGapDsReadToWait MFMAs follow the consumer, which leaves them gaps
        that far ahead of the next wait, and stay in the first otherwise.
        Balanced reads are planned in partition 0 only
        (planHalfDisjointBalance), so the rank is an index into its cell.

        The first cell's MFMAs wait on nothing the cell issues, so no other
        read may sit ahead of the balanced one in its path: whole, the cell's
        MFMA wait retires it; split, it could issue behind an MFMA it feeds.
        Today the path is the opener's waits and barrier, then the balanced
        read.

        A cell is left whole when it has no balanced read, when the split
        would leave a cell with fewer than two MFMAs, when the cell's MFMA
        wait does not sit directly on the balanced read, or when another read
        is ahead of the balanced one in its path. With mustSplit (the main
        loop) a cell that has a balanced read and is left whole raises: kept
        ahead of the cell's first MFMA, the read is slower than no balance.
        """
        cells_3d = []
        for partition in emitted_3d:
            cells = []
            for em_list in partition:
                byId = {em.moduleId: em for em in em_list}
                balanced = [em for em in em_list
                            if em.opType == "lr" and em.source.balancedCurrentCell]
                mfma = next((em for em in em_list if em.opType == "mfma"), None)
                wait = byId.get(mfma.before) if mfma is not None else None
                rank = balanced[0].source.consumerMfmaRank if balanced else None
                balancedIds = {em.moduleId for em in balanced}

                def readAheadOfBalanced():
                    for em in balanced:
                        seen = set()
                        em = byId.get(em.before)
                        while em is not None and em.moduleId not in seen:
                            if em.opType == "lr" and em.moduleId not in balancedIds:
                                return True
                            seen.add(em.moduleId)
                            em = byId.get(em.before)
                    return False

                readAhead = readAheadOfBalanced()
                if (rank is None or wait is None or wait.opType != "wait_lr"
                        or wait.before not in balancedIds
                        or not 2 <= rank <= len(mfma.instructions) - 2
                        or readAhead):
                    if readAhead and mustSplit:
                        raise RuntimeError(
                            "a read sits ahead of a balanced current-cell read in its "
                            "path: split at the consumer, it could issue behind an "
                            "MFMA it feeds")
                    if balanced and mustSplit:
                        raise RuntimeError(
                            "a balanced current-cell read's cell cannot be split at "
                            f"MFMA {rank}: the read would stay ahead of the cell's first MFMA")
                    cells.append(em_list)
                    continue

                def part(lo, hi, before):
                    piece = copy.copy(mfma)
                    piece.instructions = mfma.instructions[lo:hi]
                    if len(mfma.instructionMetadata) == len(mfma.instructions):
                        piece.instructionMetadata = mfma.instructionMetadata[lo:hi]
                    piece.before = before
                    return piece

                ownWait = EmittedModule(
                    moduleId=max(byId) + 1,
                    instructions=[copy.deepcopy(inst) for inst in wait.instructions],
                    source=wait.source)
                fence = copy.copy(wait)
                fence.before = None

                def followsBalanced(em):
                    seen = set()
                    while em is not None and em.moduleId not in seen:
                        if em.before in balancedIds:
                            return True
                        seen.add(em.moduleId)
                        em = byId.get(em.before)
                    return False

                # Behind the balanced read in its path: reads for a later
                # partition. Their path starts over in the second cell, when
                # it has gaps far enough ahead of the next wait.
                roomy = len(mfma.instructions) - rank - 1 > minGapDsReadToWait
                later = {em.moduleId: em for em in em_list
                         if roomy and em is not wait and em is not mfma
                         and em.moduleId not in balancedIds and followsBalanced(em)}
                for mid, em in later.items():
                    if em.before in balancedIds:
                        later[mid] = copy.copy(em)
                        later[mid].before = None
                cells.append([em for em in em_list
                              if em is not mfma and em is not wait
                              and em.moduleId not in later]
                             + [ownWait, part(0, rank, ownWait.moduleId)])
                cells.append([fence, part(rank, None, fence.moduleId)]
                             + list(later.values()))
            cells_3d.append(cells)
        return cells_3d

    def _takeEntryScaleReads(self, emitted_3d):
        """Split a body's entry scale reads from the cells that hold them.

        -> (emitted_3d without those LR modules, their scaleRefreshEntry
        list or None).  The entries hold copies of the reads: the placer
        annotates each read it places.
        """
        from .SchedulePasses import scaleRefreshEntry

        def isEntry(em):
            return em.opType == "lr" and em.source.entryScale is not None

        if not any(isEntry(em) for partition in emitted_3d
                   for em_list in partition for em in em_list):
            return emitted_3d, None
        entries = []
        cells_3d = []
        for partition in emitted_3d:
            cells = []
            for em_list in partition:
                taken = {em.moduleId for em in em_list if isEntry(em)}
                if taken:
                    for em in em_list:
                        if em.moduleId in taken:
                            use = em.source.entryScale
                            entries.extend(
                                scaleRefreshEntry(copy.deepcopy(read), em.source.tensor,
                                                  use.firstUse, use.lastUse)
                                for read in em.instructions)
                    em_list = self._rewire_before(
                        [copy.copy(em) for em in em_list], taken)
                cells.append(em_list)
            cells_3d.append(cells)
        return cells_3d, entries or None

    def _placeEntryScaleSpill(self, module, leftovers):
        """Read in the NGLL behind the loop the entry scales its tail could not.

        Spilled as in the next C0 when this NGLL runs C0's MFMA order, which
        the spill's first-use positions assume; otherwise the reads go ahead
        of partition 0's LDS drain, which retires them before the first MFMA.
        """
        from rocisa.instruction import SWaitCnt
        from .InstructionPredicates import _isFullLgkmDrain, _isMfma
        from .SchedulePasses import spillC0ScaleRefreshes
        if not leftovers:
            return
        mainC0 = self._mainloopC0Schedule
        if (mainC0 is not None and _mfmaScaleOperands(module) == _mfmaScaleOperands(mainC0)
                and spillC0ScaleRefreshes(module, leftovers)):
            return
        items = list(module.flatitems())
        first = next(k for k, inst in enumerate(items) if _isMfma(inst))
        drain = max((k for k in range(first) if _isFullLgkmDrain(items[k])), default=None)
        reads = []
        for entry in leftovers:
            read = copy.deepcopy(entry["read"])
            read.comment = (f"{getattr(read, 'comment', '')}; entry scale C1's tail did not refresh; "
                            f"{entry['tensor']} canonical=v{entry['canonicalVgpr']}")
            reads.append(read)
        if drain is None:
            reads.append(SWaitCnt(dscnt=0, comment="Wait entry scales C1's tail did not refresh"))
            drain = first
        module.setItems(items[:drain] + reads + items[drain:])

    def _emit_pgr2_tail_lw_align(self, kernel):
        """Re-align LW_base parity with the LR vgpr at the tail entry.

        At PGR=2 the NLL drops gr_inc/lr_inc, so on the NLL exit path
        the cumulative LW_base swap count ends up one ahead of the LR
        vgpr swap count (PRELOOP's +1 LW swap is never balanced). Tail
        GR would then write to the half that tail LR is NOT reading,
        leaving the LR pointing at the stale PGR=2 prefetch — a one-shot
        XOR of LW_base with sgprSwap{tc} restores the parity invariant
        the tail body needs.
        """
        from rocisa.code import Module
        from .SubtileLdsBuffers import advanceWriteBase

        module = Module("Pgr2TailLwAlign")
        # The tail LW_base parity re-align is only needed when the NLL drops the
        # MT-transition lr_inc (multi-DU path, see build_nll). Non-multi-DU PGR=2
        # keeps lr_inc, so the parity invariant already holds and no re-align is
        # required here.
        if not self._is_multi_du():
            return module
        if self.config.pgr != 2 or kernel.get("NoTailLoop"):
            return module
        tensors = ['A', 'B']
        if self.config.hasScale:
            tensors.extend(['MXSA', 'MXSB'])
        module.addComment1("PGR=2 tail entry: re-align LW_base parity with LR vgpr.")
        for tc in tensors:
            module.add(advanceWriteBase(
                kernel, f"LocalWriteBaseAddr{tc}", f"Swap{tc}",
                comment=f"PGR=2 tail align: parity-swap LW_base for {tc}"))
        return module

    def _emitPgr3NgllBodies(self, writer, kernel, ui):
        """Emit the two NGLL bodies that follow mainloop copy ui at PGR=3.

        The preloop skips to whichever body is the one an entry with that many
        macro tiles left runs first.  That is the body whose unroll index is 0,
        because the preloop leaves the pipeline in the state of copy 0.
        """
        from rocisa.code import Module, Label

        module = Module(f"NGLL_C{ui}_Pgr3")
        for name, perUnroll, ahead in (("NGLLFirst", self._ngll_first_per_unroll, 1),
                                       ("NGLL", self._ngll_per_unroll, 2)):
            idx = (ui + ahead) % self.unroll_factor
            if idx == 0:
                module.add(Label(f"SkipTo{name}", ""))
            module.addComment0(f"{name}_C{ui}")
            module.add(self._emitNgllMaybeFused(writer, kernel, f"{name}_C{ui}", perUnroll[idx]))
        return module

    def _emitNgllMaybeFused(self, writer, kernel, label, emitted_3d):
        """Emit the NGLL, optionally as a PostLoopInitInNGLL/plainNGLL dual variant.

        Foundation for the PostLoopStoreInNll init-hoist: the fused NLL store's
        data-independent prologue (coord0/1, coutRowPtrD, ds_permute partner-lane
        address -- the VALU work before the first accvgpr_read) is expensive and today
        runs serially at the top of the fused NLL store. This scaffold splits the NGLL
        into two runtime arms so a later stage can weave that prologue between the
        PostLoopInitInNGLL arm's terminal MFMAs (hiding its latency behind the NGLL
        MFMA window), while non-owner WGs keep the lean plainNGLL.

        The arm is chosen by the SAME loop-invariant guard as the fused NLL store
        (emitFusedStoreGuard: no-tail && beta==0 && full-tile owner), so NGLL and NLL
        can never disagree about which WG is the fused owner.

        Gating:
          * non-fused kernels -> return
            the stock single _emitLoop (byte-identical to today's NGLL);
          * enabled -> emit the guard + dual arms. STAGE 1: the two arms are identical
            (no prologue woven yet) -- this only establishes and exercises the branch/
            label/guard plumbing so it is validated before any init actually moves.
        """
        from rocisa.code import Module, Label
        from rocisa.instruction import SBranch

        fused = getattr(writer.states, "postLoopStoreInNll", False)
        # Scheduling writes on the instructions it is given (a wait's count),
        # so the owner's arm takes its copy before the plain arm is scheduled.
        initEmitted = copy.deepcopy(emitted_3d) if fused else None
        plain = self._emitLoop(writer, kernel, label, emitted_3d)
        if not fused:
            return plain

        module = Module(f"{label}_MaybeFused")
        doneLabel = Label(f"{label}_PostInitNGLL", "")
        plainLabel = Label(f"{label}_PlainNGLL", "")
        # Owner falls through to PostLoopInitInNGLL; every other WG -> plainNGLL.
        module.add(self._emitFusedFrontGuard(writer, kernel, label, plainLabel))
        module.addComment0(f"{label}_PostLoopInitInNGLL")
        # Stage 2 (init-hoist): compute the fused store's write indices (coord0/1,
        # cinRowPtr, coutRowPtrD) in the owner's PostLoopInitInNGLL arm. This is pure
        # data-independent VALU (reads Serial / WorkGroup0/1 / strides only — see
        # ComputeStoreVgprsMFMA), so it can be INTERLEAVED into the NGLL MFMA stream:
        # the coord VALU is issued into the gaps AFTER each v_mfma_scale, hiding under
        # the (long) MFMA compute latency instead of running as an exposed serial
        # block before the store (the measured ~72-104 exposed VALU cyc/tile before
        # the first accvgpr_read). The FUSED store then reuses these VGPRs and skips
        # its own notLocalSplitUGlobalWriteIndices; cleanupGlobalWrite in the store
        # checks them in exactly once, completing the checkout(NGLL)/checkin(store)
        # pairing (each NGLL_Cui/NLL_Cui pair is emitted contiguously, so the pool
        # watermark only grows by the 4 coord VGPRs held across the NLL body, never
        # accumulates across copies). Restricted to tiles <= 256x256: larger tiles
        # already peak at the arch-VGPR occupancy budget in the loop and cannot afford
        # the extra live coord registers. Restricted to <=256x256 tiles so the
        # coord-hoist delta is measurable independently of the Stage-1 dual scaffold.
        # Large tiles do reach here and take the unwoven NGLL init below.
        largeTile = (kernel["MacroTile0"] > 256) or (kernel["MacroTile1"] > 256)
        ngllInit = self._emitLoop(writer, kernel, f"{label}_INIT", initEmitted)
        if not largeTile:
            from rocisa.instruction import MFMAInstruction, MXMFMAInstruction
            # Generate the coord instructions (also checks out the persistent coord
            # VGPRs via the writer register pool — that side effect must happen here).
            coordInsts = list(writer.notLocalSplitUGlobalWriteIndices(kernel).flatitems())
            writer.states.subtileHoistedWriteIndices = {
                "coord0":         writer.vgprs.coord0,
                "coord1":         writer.vgprs.coord1,
                "cinRowPtr":      writer.vgprs.cinRowPtr,
                "coutRowPtrD":    writer.vgprs.coutRowPtrD,
                "coord0InMT":     writer.vgprs.coord0InMT,
                "coord1InMT":     writer.vgprs.coord1InMT,
                "coutRowPtrE":    writer.vgprs.coutRowPtrE,
                "coutRowPtrBias": writer.vgprs.coutRowPtrBias,
            }
            # Weave coordInsts into the NGLL MFMA gaps: after each MFMA, drop up to
            # perGap coord instrs (round-robin, preserving their relative RAW order —
            # the MFMAs write acc/other regs and never touch the coord temps, so
            # interleaving is register-safe). perGap is kept small so a gap's total
            # fillers (existing ds_read + these) stay under the MFMA compute latency
            # and never delay the next MFMA issue (i.e. never slow the NGLL loop).
            perGap = 2
            woven = Module(f"{label}_INIT_hoistwoven")
            def _emitCoord(_i, _woven):
                _woven.add(coordInsts[_i])
                return _i + 1
            self._weaveFillersIntoMfmaGaps(list(ngllInit.flatitems()), len(coordInsts),
                                           _emitCoord, woven, perGap=perGap)
            ngllInit = woven
        module.add(ngllInit)
        self._fusedExitArms[f"{label}_INIT"] = [ngllInit]
        # plainNGLL body is small (MFMA/ds_read only) -> short forward branch suffices.
        module.add(SBranch(labelName=doneLabel.getLabelName(),
                   comment="PostLoopStoreInNll: PostLoopInitInNGLL done, skip plainNGLL"))
        module.add(plainLabel)
        module.add(plain)
        module.add(doneLabel)
        return module

    def _lastKLiveTileIds(self, unroll_iter: int) -> Dict[str, set]:
        """VGPR tile ids read by last-subIterK MFMAs at ``unroll_iter``.

        Those tiles stay live while the fused store weaves last-K MFMAs.
        K=0 A/B (and the n+1 scale ping-pong half) are the complement.
        """
        live = {t: set() for t in self.tensors}
        last_k = self.config.numSubIterK - 1
        if last_k < 0 or not self._partitions:
            return live
        for slots in self._partitions:
            if last_k >= len(slots) or not slots[last_k].mfma:
                continue
            maps = slots[last_k].mfma.vgpr_tile_maps
            for tensor in self.tensors:
                mlist = maps.get(tensor, [{}])
                ui = unroll_iter if unroll_iter < len(mlist) else 0
                live[tensor].update(mlist[ui].values())
        return live

    def _deadOperandTileIds(self, unroll_iter: int) -> Dict[str, set]:
        """Operand tile ids not read by last-K MFMAs (K=0 A/B + unused scale)."""
        live = self._lastKLiveTileIds(unroll_iter)
        peaks = getattr(self, "tile_peaks", {})
        return {t: set(range(peaks.get(t, 0))) - live.get(t, set())
                for t in self.tensors}

    def _operandLendVgprs(self, tile_ids_by_tensor: Optional[Dict[str, set]] = None):
        """``(base, size)`` for allocated A/B/SA/SB tiles.

        ``tile_ids_by_tensor=None`` lends every allocated operand tile (full
        Lend). Otherwise only the requested ids (last-K Weave holes).
        """
        tiles_by = {
            "A":  getattr(self, "vgprTilesA", []),
            "B":  getattr(self, "vgprTilesB", []),
            "SA": getattr(self, "vgprTilesSA", []),
            "SB": getattr(self, "vgprTilesSB", []),
        }
        lend = []
        for tensor, tile_list in tiles_by.items():
            wanted = None if tile_ids_by_tensor is None else tile_ids_by_tensor.get(tensor)
            for tid, tile in enumerate(tile_list):
                if wanted is not None and tid not in wanted:
                    continue
                if getattr(tile.regList, "is_vgpr", False) and tile.regList.indices:
                    lend.append((tile.regList.indices[0], len(tile.regList.indices)))
        return lend

    def _selectPlsinFusedStorePolicy(self, kernel, unroll_iter: int = 0):
        """Return ``(weaveGroups, lendTiles)`` for the fused NLL store.

        * Large-MT Weave (MT>256x256): last-K MFMAs move into store gaps; lend
          K=0 A/B (+ unused scale) so store temps reuse those holes while
          last-K sources stay live. Falls back to lending every operand tile if
          there are no A/B holes (single-K tiles).
        * Small-MT Weave: planner weave, no lend (loop already has headroom).
        """
        largeTile = (kernel["MacroTile0"] > 256) or (kernel["MacroTile1"] > 256)
        if largeTile:
            # Lending the K=0 tiles assumes the store runs after every MFMA has
            # retired, which a per-partition staged store breaks: stage p issues
            # while partition p+1 still needs its operands. Partitioning is itself
            # a VGPR-pressure relief, so with enough partitions the store temps may
            # fit without borrowing -- which makes the large tiles behave like the
            # small ones (weave, no lend) and removes the hazard outright.
            dead_ids = self._deadOperandTileIds(unroll_iter)
            has_ab_holes = bool(dead_ids.get("A") or dead_ids.get("B"))
            if self.config.numSubIterK >= 2 and has_ab_holes:
                return {}, self._operandLendVgprs(dead_ids)
            return None, self._operandLendVgprs(None)
        return {}, []

    def _plsinStagedStoreCount(self, weaveGroups, lendTiles, storeCfg=None):
        """Number of per-partition store stages for the fused arm (0 = monolithic).

        The store enumerates its elements N-group-outermost, so an N split makes
        each partition's D tiles one contiguous run. An M split interleaves the
        partitions instead -- the elements run p0,p1,p0,p1 in tt0 blocks -- and
        the cut still works, because a boundary marker only ever opens a *later*
        stage (_emitPlsinStageBoundary's high-water rule). The revisited p0
        elements stay in p1's stage, which is later than they need and therefore
        safe; the cost is that those stores drain one partition late rather than
        being spread evenly. Both splits require uniform partition sizes, since a
        stage is cut at a fixed element stride.

        Tiles that lend operand registers to the store are excluded: a stage runs
        while the next partition is still reading those registers. That is exactly
        the MT>256x256 set, which cannot give the lending up either -- without it
        those kernels need 284 VGPRs against a 256 cap.
        """
        # Same scope Kernel.py used to pick the partition count, so a tile that
        # was split for staging always gets the stages. Reading the env a second
        # time here would let the two drift: the split would happen and the drain
        # would stay monolithic, which is the worst of both -- the extra LDS
        # re-reads of a partitioned loop with none of the overlap that pays for
        # them.
        if not self.config.blockSched:
            return 0
        if weaveGroups != {} or lendTiles:
            return 0
        # The stages cut the body being fused, so the split that matters is the
        # one that body was scheduled with. They coincide except under
        # tail-own-tiles, where only the four-deep tail is split.
        cfg = storeCfg if storeCfg is not None else self.config
        if cfg.numPartitions < 2:
            return 0
        if len(set(cfg._partitionSizesN)) != 1 or len(set(cfg._partitionSizesM)) != 1:
            return 0
        return cfg.numPartitions

    @staticmethod
    def _hasStageMarker(mod):
        from rocisa.code import Module
        for item in mod.items():
            if isinstance(item, Module) and (
                    item.name.startswith("PlsinStageBoundary")
                    or LogicalScheduler._hasStageMarker(item)):
                return True
        return False

    @staticmethod
    def _splitOnStageMarkers(mod, stages, cur):
        """Sort mod's items into stages, cutting at each PlsinStageBoundary marker.

        Sub-modules that contain a marker are flattened into the surrounding stages,
        since a marker means the module spans a cut. Returns the stage index reached,
        or None if a marker named a stage that does not exist.
        """
        from rocisa.code import Module
        for item in mod.items():
            if isinstance(item, Module):
                if item.name.startswith("PlsinStageBoundary"):
                    cur = int(item.name[len("PlsinStageBoundary"):])
                    if not 0 <= cur < len(stages):
                        return None
                    continue
                if LogicalScheduler._hasStageMarker(item):
                    cur = LogicalScheduler._splitOnStageMarkers(item, stages, cur)
                    if cur is None:
                        return None
                    continue
            stages[cur].add(item)
        return cur

    def _buildStagedStoreStages(self, fusedStore, seam, nStages):
        """Cut the fused store into {partition index: Module} for loop injection.

        Items before the seam are the one-time prologue and ride with stage 0; items
        after it are the one-time epilogue and ride with the last stage. Returns None
        if the markers did not yield every stage, which leaves the caller on the
        monolithic store.
        """
        from rocisa.code import Module
        items = fusedStore.items()
        stages = [Module(f"PlsinStage{p}") for p in range(nStages)]
        if self._splitOnStageMarkers(items[seam], stages, 0) != nStages - 1:
            return None
        if any(stage.itemsSize() == 0 for stage in stages):
            return None
        head = Module("PlsinStage0")
        head.addItems(items[:seam])
        head.add(stages[0])
        stages[0] = head
        stages[-1].addItems(items[seam + 1:])
        def nStores(mod):
            return sum(1 for i in mod.flatitems()
                       if type(i).__name__.startswith("BufferStore"))
        return dict(enumerate(stages))

    def _emitNllMaybeFused(self, writer, kernel, label, emitted_3d, fusedExitLabel=None,
                           unroll_iter=0, storeCfg=None, fusedPrelude=None,
                           plainOverride=None):
        """Emit the NLL, optionally as a FUSED/PLAIN dual variant (PostLoopStoreInNll).

        Non-fused kernels: byte-identical to the stock single-NLL emission (early
        return of the plain `_emitLoop`).

        Fused kernels: emit a runtime front guard, then the FUSED copy, then the
        PLAIN copy. The guard (Step 4d-2) selects FUSED only when the NLL is terminal
        (no tail) and beta==0; every other case falls through to PLAIN. In Step 4d-2
        the FUSED copy is still identical to PLAIN (no stores injected yet) and both
        arms fall through to the unchanged post-loop store, so GPU output is correct
        regardless of which arm runs — this just makes the FUSED block reachable so it
        is actually exercised. Step 4d-3a relocates the store into the FUSED copy and
        adds the NonEdge condition + stored_flag dedup.         FUSED/guard labels carry the
        site suffix so the two per-unroll emit sites never collide.

        plainOverride/fusedPrelude let the two arms come from different bodies.
        The four-deep tail needs that: it is the FUSED arm's schedule, and a wave
        that fails the guard has to take the baseline NGLL/NLL pair instead.
        fusedPrelude then holds the entry sync and local-read prime that only the
        four-deep body needs, so the plain arm never runs them.
        """
        from rocisa.code import Module, Label
        from rocisa.instruction import SBranch

        fused = getattr(writer.states, "postLoopStoreInNll", False)
        # Scheduling writes on the instructions it is given (a wait's count),
        # so the FUSED arm takes its copy before the plain arm is scheduled.
        fusedEmitted = copy.deepcopy(emitted_3d) if fused else None
        plain = (plainOverride if plainOverride is not None
                 else self._emitLoop(writer, kernel, label, emitted_3d))
        if not fused:
            return plain

        module = Module(f"{label}_MaybeFused")
        doneLabel = Label(f"{label}_PostFusedNLL", "")
        plainLabel = Label(f"{label}_PlainNLL", "")
        # Runtime front guard: fall through to FUSED only when both hold, else PLAIN.
        module.add(self._emitFusedFrontGuard(writer, kernel, label, plainLabel))
        if fusedPrelude is not None:
            module.add(fusedPrelude)
        # The woven store is generated in capture mode first. Its actual ACC-read
        # instructions and Phase1/Phase2 gaps then drive terminal-MFMA placement.
        # The fused epilogue weaves: the planner moves last-subIterK MFMAs into
        # store gaps. Tiles <=256x256 have occupancy headroom; MT>256x256
        # (256x320 and 320x256) first lends K=0 A/B (+ unused scale) so store
        # temps reuse those holes while last-K sources stay live.
        # buildSubtileFusedStore still skips any lent tile that overlaps spilled D.
        weaveGroups, lendTiles = self._selectPlsinFusedStorePolicy(kernel, unroll_iter)
        # Staged store: cut the store into one stage per compute partition and issue
        # each stage as soon as its partition's K reduction is done, so partition p's
        # stores are in flight across the whole of partition p+1's MFMAs. That makes
        # the weave redundant -- its job was to find a few instructions of cover for
        # the store inside 4-deep gaps -- so drop it and keep every MFMA in the loop.
        stagedStores = self._plsinStagedStoreCount(weaveGroups, lendTiles, storeCfg)
        if stagedStores:
            weaveGroups, lendTiles = None, []
        writer.states.subtileStoreStages = stagedStores
        # The stage index is 2-D whenever the tail splits M as well. It has to
        # match _partition_tile_range's pi ordering (M fastest), because the
        # stages are injected into the loop keyed by that same pi.
        writer.states.subtileStoreStagesM = \
            (storeCfg if storeCfg is not None else self.config).numPartitionsM \
            if stagedStores else 1
        writer.states.subtileFusedLendVgprs = lendTiles
        writer.states.subtileFusedKeepSrdA = bool(self.config.dtvRing)
        savedGroups = writer.states.subtileWeaveMfmaGroups
        savedMaster = writer.states.subtileWeaveMfmaGroupsMaster
        savedCaptures = writer.states.subtileWeaveCaptureInstances
        savedCaptureCurrent = writer.states.subtileWeaveCaptureCurrent
        savedLookahead = writer.states.subtileWeaveLookahead
        savedPairCounter = writer.states.subtileWeavePairCounter
        savedEmitted = writer.states.subtileWeaveEmitted
        try:
            # An empty group dict selects paired-store generation without placing
            # producers. The planner fills each captured gap after generation.
            writer.states.subtileWeaveMfmaGroupsMaster = weaveGroups
            writer.states.subtileWeaveMfmaGroups = copy.deepcopy(weaveGroups) if weaveGroups is not None else None
            writer.states.subtileWeaveLookahead = 0
            writer.states.subtileWeavePairCounter = 0
            writer.states.subtileWeaveEmitted = set()
            writer.states.subtilePendingPhase2b = None
            writer.states.subtileCachelineAlignVoffHoisted = None
            writer.states.subtileDeferredSrdDIncs = []
            writer.states.subtileWeaveCaptureInstances = [] if weaveGroups is not None else None
            writer.states.subtileWeaveCaptureCurrent = None
            # 4d-3a/3b: build the real beta0/NonEdge D store exactly once, then use
            # its captured reads and gaps to perform 4d-3b latency hiding.
            writer.states.subtileHoistedStoreInit = None
            _packSlot0 = getattr(writer.states, "subtilePairPackSlot", 0)
            # With the woven store cacheline align the store is emitted twice (a lease-planning
            # pass, then the real one). The first emit must not consume the write indices
            # hoisted into NGLL or release their registers: the second emit has to start
            # from them too, or it recomputes the indices at the store and the hoisted
            # ones are wasted. The store defers both while this is set.
            _twoPass = weaveGroups is not None and self._wovenCachelineAlignOn()
            writer.states.subtileKeepHoistedWriteIndices = _twoPass
            writer.states.subtileHoistedCleanupDeferred = False
            storeModule = writer.buildSubtileFusedStore(kernel, writer.tPA, writer.tPB)
            if weaveGroups is not None:
                _mfmaLatency = int(writer.states.archCaps.get("MfmaToAccReadLatency", 0))
                # In pack-lease mode a second emit pass below rebuilds the store; the
                # terminal-MFMA move must happen on THAT store, not this one. So pass 1
                # only computes the lease plans (applyMoves=False) and leaves the loop's
                # terminal MFMAs intact. Stock (no lease env) moves them here as before.
                _leaseMode = self._wovenCachelineAlignOn()
                self._planCapturedTerminalMfmas(
                    fusedEmitted, writer.states.subtileWeaveCaptureInstances,
                    storeModule, _mfmaLatency, applyMoves=not _leaseMode)
                # Woven store cacheline align: a second emit pass draws each eligible woven pair's pack
                # scratch quad from the free-list lease computed above (retired operand VGPRs)
                # instead of the dedicated pack ring, then re-plans on the new module. With the
                # cacheline align off there is no lease and only the single (pass-1) emit runs.
                _packPlan = {}
                for _d in getattr(self, "_wovenPackPlans", []) or []:
                    _packPlan.update(_d)
                if self._wovenCachelineAlignOn() and _packPlan:
                    writer.states.subtileWovenPackPlan = _packPlan
                    writer.states.subtileWeaveMfmaGroups = \
                        copy.deepcopy(weaveGroups) if weaveGroups is not None else None
                    writer.states.subtileWeaveLookahead = 0
                    writer.states.subtileWeavePairCounter = 0
                    writer.states.subtileWeaveEmitted = set()
                    writer.states.subtilePendingPhase2b = None
                    writer.states.subtileCachelineAlignVoffHoisted = None
                    writer.states.subtileDeferredSrdDIncs = []
                    writer.states.subtileWeaveCaptureInstances = [] if weaveGroups is not None else None
                    writer.states.subtileWeaveCaptureCurrent = None
                    writer.states.subtileHoistedStoreInit = None
                    writer.states.subtilePairPackSlot = _packSlot0
                    writer.states.subtileKeepHoistedWriteIndices = False
                    writer.states.subtileHoistedCleanupDeferred = False
                    storeModule = writer.buildSubtileFusedStore(kernel, writer.tPA, writer.tPB)
                    self._pinToPass1 = True
                    self._activePackPlan = _packPlan
                    try:
                        self._planCapturedTerminalMfmas(
                            fusedEmitted, writer.states.subtileWeaveCaptureInstances,
                            storeModule,
                            int(writer.states.archCaps.get("MfmaToAccReadLatency", 0)))
                    finally:
                        self._pinToPass1 = False
                        self._activePackPlan = None
                    writer.states.subtileWovenPackPlan = None
                elif _leaseMode:
                    # Lease mode but no pair qualified for a lease, so no second pass
                    # ran. Pass 1 deferred the terminal-MFMA move (applyMoves=False);
                    # perform it now on the pass-1 store so the weave is not lost --
                    # the kernel is then identical to stock.
                    self._planCapturedTerminalMfmas(
                        fusedEmitted, writer.states.subtileWeaveCaptureInstances,
                        storeModule, _mfmaLatency, applyMoves=True)
                    self._finishDeferredHoistedCleanup(writer, kernel)
                # Planner appends the gap MFMAs after Phase1 (mfma, mfma, step-1,
                # mfma, mfma, step-2). Spread the convert VALU into those MFMA
                # issue shadows (2 v_cvt_pk per gap), matching main-loop ds_read.
                self._interleaveStoreConvertIntoGapMfmas(storeModule)
        finally:
            writer.states.subtileWeaveMfmaGroups = savedGroups
            writer.states.subtileWeaveMfmaGroupsMaster = savedMaster
            writer.states.subtileWeaveCaptureInstances = savedCaptures
            writer.states.subtileWeaveCaptureCurrent = savedCaptureCurrent
            writer.states.subtileWeaveLookahead = savedLookahead
            writer.states.subtileWeavePairCounter = savedPairCounter
            writer.states.subtileWeaveEmitted = savedEmitted
        stagedInject = None
        if stagedStores and writer.states.subtileStagedStoreSeam is not None:
            stagedInject = self._buildStagedStoreStages(
                storeModule, writer.states.subtileStagedStoreSeam, stagedStores)
            if stagedInject is not None:
                storeModule = None  # every piece now rides inside the loop
        writer.states.subtileStagedStoreSeam = None
        writer.states.subtileStoreStages = 0
        writer.states.subtileStoreStagesM = 1
        fusedLoopModule = self._emitLoop(writer, kernel, f"{label}_FUSED", fusedEmitted,
                                         injectAfterPartition=stagedInject,
                                         injectBeforeSlot=self._tail_uid_sync)
        # Step 4 store-init hoist: buildSubtileFusedStore stashed the branch/memory-free
        # leading run of the fused store's SrdD address-math prep (when enabled and
        # eligible). Weave it into the FUSED loop's MFMA gaps so that exposed serial SALU
        # setup overlaps matrix compute. The remainder (branch/memory-bearing tail) was
        # already emitted inside storeModule at its original position, before the store
        # body's use of SrdD, so data dependencies stay intact.
        hoistUnits = writer.states.subtileHoistedStoreInit
        if hoistUnits:
            fusedLoopModule = self._weaveStoreInitIntoLoop(fusedLoopModule, hoistUnits,
                                                           f"{label}_FUSED")
            writer.states.subtileHoistedStoreInit = None
        module.add(fusedLoopModule)
        if storeModule is not None:
            module.add(storeModule)
        # The four-deep tail's arm is another schedule; the checks do not model it.
        if plainOverride is None:
            self._fusedExitArms[f"{label}_FUSED"] = [fusedLoopModule] + (
                [] if storeModule is None else [storeModule])
        # No "did-fuse" flag: the post-loop store dedups by re-evaluating the same
        # emitFusedStoreGuard (a WG that fused here will re-pass the guard there and
        # skip the redundant store). See kernelBodySubtile post-loop dedup.
        # The fused arm is provably no-tail -- the front guard ANDs in
        # SizesSum % DepthU == 0 -- so once its store completes the wave has no
        # other mainloop exit left and only needs to reach the shared post-loop
        # join. Given that label it branches straight there in one long branch,
        # collapsing the two trampolines (skip-PLAIN-NLL and skip-other-exits)
        # into one and bypassing the tail-only PGR2 LW-parity re-align, which is
        # a no-op for a no-tail wave. doneLabel stays as the PLAIN arm's
        # fall-through join, and the fused arm still lands at the join ->
        # closePersistentLoop back-edge.
        #
        # Which join it is, is the caller's choice: SkipToEnd normally, or
        # SkipPostLoopStore when _plsinCanBypassEndSummation. With no label at
        # all this falls back to the original branch, so non-PLSIN callers stay
        # byte-identical.
        from rocisa.instruction import SLongBranchPositive
        if fusedExitLabel is not None:
            fusedBranchTarget = fusedExitLabel
            fusedBranchComment = "PostLoopStoreInNll: FUSED done, skip PLAIN NLL + exit paths -> %s (long)" % fusedExitLabel.getLabelName()
        else:
            fusedBranchTarget = doneLabel
            fusedBranchComment = "PostLoopStoreInNll: FUSED done, skip PLAIN NLL (long)"
        with writer.allocTmpSgpr(3, tag="fusedNllDone_longBranch") as tmpSgprInfo:
            module.add(SLongBranchPositive(fusedBranchTarget, tmpSgprInfo,
                       comment=fusedBranchComment))
        module.add(plainLabel)
        module.add(plain)
        module.add(doneLabel)
        return module

    @staticmethod
    def _plsinRegisterIds(container):
        """Return concrete (register type, index) identities for a container."""
        if container is None or container.regName is not None:
            return None
        return tuple((container.regType, container.regIdx + i)
                     for i in range(container.regNum))

    def _plsinProducersWithClobberedSources(self, emitted_3d, allInsts):
        """Pool members whose matrix inputs are rewritten later in the loop.

        Moving a terminal MFMA into the store module moves it past everything the
        loop emits after it. The planner keeps the accumulator chain ordered, but
        an MFMA also reads A, B and the scale registers, and those are recycled:
        each partition's LDS reads land in the same tiles the previous partition
        used. A producer from an earlier partition, relocated past the next
        partition's reads, then multiplies that partition's operands into its own
        accumulator -- correct shape, wrong data, and only on the tiles whose
        terminal MFMA happened to be captured. Such a producer has to stay put.

        Scans in reverse so each instruction is asked once what it overwrites.
        """
        pool = {id(inst) for inst in allInsts}
        order = []
        for partition in emitted_3d:
            for slot in partition or ():
                for em in slot:
                    order.extend(em.instructions or ())

        def keysOf(inst, attrs):
            """Register identities, or None if any operand is unreadable."""
            out = set()
            for container in self._plsinOperands(inst, attrs):
                k = self._plsinRegisterKeys(container)
                if k is None:
                    return None
                out.update(k)
            return out

        clobbered = set()
        writtenAfter = set()
        for inst in reversed(order):
            if id(inst) in pool:
                sources = keysOf(inst, self._PLSIN_MFMA_SOURCES)
                if sources is None or (sources & writtenAfter):
                    clobbered.add(id(inst))
            for attrs in (self._PLSIN_UNIT_WRITES, self._PLSIN_MFMA_WRITES):
                written = keysOf(inst, attrs)
                if written is None:
                    return pool     # an unreadable write could hit anything
                writtenAfter |= written

        return clobbered

    @staticmethod
    def _plsinTerminalMfmas(emitted_3d):
        """Inventory terminal MFMAs without mutating the emitted loop.

        Only the last subIterK slot is eligible. Under the stock [subIterK][tile]
        order that is the whole movable set anyway: every K step accumulates into
        the same registers, so an earlier slot's MFMA is consumed by the next
        slot's MFMA rather than by the store.

        A block-major schedule breaks that tie by finishing one tile block at a
        time, which is why it puts every one of a block's K steps into this slot;
        the planner tracks all of a register's writers so the resulting
        multi-writer accumulators stay movable as an ordered chain.
        """
        mfmaEms = []   # (EmittedModule, [all its mfma insts])
        allInsts = []
        for partition in emitted_3d:
            if not partition:
                continue
            for em in partition[-1]:  # last subIterK slot's EmittedModules
                if em.opType == 'mfma' and em.instructions:
                    mfmaEms.append((em, list(em.instructions)))
                    allInsts.extend(em.instructions)
        return mfmaEms, allInsts

    @staticmethod
    def _splitCvtValu(mod):
        """Pull v_cvt_pk_* out of a Phase1 module; leave address/comments in rest."""
        cvts, rest = [], []
        for it in list(mod.items()):
            if isinstance(it, (VCvtPkF32toBF16, VCvtPkF32toFP16)):
                cvts.append(it)
            elif isinstance(it, Module):
                subC, subR = LogicalScheduler._splitCvtValu(it)
                cvts.extend(subC)
                rest.extend(subR)
            else:
                rest.append(it)
        return cvts, rest

    def _interleaveStoreConvertIntoGapMfmas(self, storeModule, valuPerGap=None):
        """Rewrite each woven pair from Phase1-blob + Gap-MFMAs + Phase2 into

            mfma, cvt, cvt, mfma, cvt, cvt, <Phase1 rest>, Phase2

        so two convert VALU sit in each v_mfma_scale issue shadow (the main-loop
        ds_read analogue). Phase2 (permlane + buffer_store) stays after the
        convert has filled vPack.
        """
        if valuPerGap is None:
            valuPerGap = 2
        if valuPerGap <= 0 or storeModule is None:
            return 0
        rewritten = 0

        def _rewrite(mod):
            nonlocal rewritten
            if not isinstance(mod, Module):
                return
            name = getattr(mod, "name", "") or ""
            # Both woven store forms use the Phase1(converts)/PlsinGap_/Phase2 shape.
            if name in ("16bitSubtilePairedStoreWoven", "16bitSubtilePairedStoreRepack"):
                if self._rewriteOneWovenPair(mod, valuPerGap):
                    rewritten += 1
                return
            for child in list(mod.items()):
                _rewrite(child)

        _rewrite(storeModule)
        return rewritten

    def _rewriteOneWovenPair(self, woven, valuPerGap):
        """Interleave this pair's v_cvt_pk into its PlsinGap MFMAs. Returns True if rewritten."""
        phase1 = gap = phase2 = None
        others = []
        for child in list(woven.items()):
            cname = getattr(child, "name", "") or ""
            if cname in ("16bitSubtilePairedStorePhase1", "16bitSubtileRepackPhase1"):
                phase1 = child
            elif cname.startswith("PlsinGap_"):
                gap = child
            elif cname in ("16bitSubtilePairedStorePhase2", "16bitSubtileRepackPhase2"):
                phase2 = child
            else:
                others.append(child)
        if phase1 is None or gap is None or phase2 is None:
            return False
        cvts, p1rest = self._splitCvtValu(phase1)
        mfmas, gaprest = [], []
        for it in list(gap.items()):
            if isinstance(it, (MFMAInstruction, MXMFMAInstruction)):
                mfmas.append(it)
            else:
                gaprest.append(it)
        if not cvts or not mfmas:
            return False
        interleaved = []
        ci = 0
        for mfma in mfmas:
            interleaved.append(mfma)
            for _ in range(valuPerGap):
                if ci < len(cvts):
                    interleaved.append(cvts[ci])
                    ci += 1
        while ci < len(cvts):
            interleaved.append(cvts[ci])
            ci += 1
        interleaved.extend(gaprest)
        interleaved.extend(p1rest)
        gap.setItems(interleaved)
        woven.setItems(others + [gap, phase2])
        return True

    # Most terminal MFMAs the banded reorder puts in one store gap (the baseline ALAP order
    # gives 2; more than 3 piles the weave up at the front of the store).
    WOVEN_CACHELINE_ALIGN_BAND_CAP = 3

    @staticmethod
    def _finishDeferredHoistedCleanup(writer, kernel):
        """The store was emitted once after all: release the hoisted write-index registers
        its only emit kept for a second one."""
        writer.states.subtileKeepHoistedWriteIndices = False
        if getattr(writer.states, "subtileHoistedCleanupDeferred", False):
            writer.states.subtileHoistedCleanupDeferred = False
            writer.states.subtileHoistedWriteIndices = None
            writer.cleanupGlobalWrite(kernel)

    def _wovenCachelineAlignOn(self):
        """StoreCachelineAlign on the woven fused store: turns on the dead-register pack lease,
        the banded terminal-MFMA order and the deferred (staggered) store it needs."""
        return bool(self._kernel and storeCachelineAlignEnabled(self._kernel))

    def _planCapturedTerminalMfmas(self, emitted_3d, captures, storeModule,
                                   requiredCycles, applyMoves=True):
        """Move only producers with a safe generated gap in every runtime path.

        requiredCycles is MfmaToAccReadLatency: the separation a consumer must
        leave after an MFMA before reading its accumulator, in cycles. Note it
        is matched against a count of intervening *instructions* rather than a
        cycle count. That is deliberate and conservative -- each instruction
        issues in at least one cycle -- but it means a gap can qualify on
        instruction count while being tighter in cycles than the name suggests,
        never the reverse.

        applyMoves: when False, compute the lease plans (_wovenPackPlans) as a side
        effect but do NOT move any terminal MFMA out of the loop into the store gaps. The pack-lease two-pass uses this: pass 1
        only needs the lease plan, and MUST NOT consume the loop's terminal MFMAs,
        or pass 2 (which rebuilds the store) would find none left to weave and
        silently drop them. Pass 2 then runs with applyMoves=True to perform the
        real single move on the final (lease-applied) store.
        """
        mfmaEms, allInsts = self._plsinTerminalMfmas(emitted_3d)
        if not allInsts or not captures or requiredCycles <= 0:
            return 0
        # All of a register's writers, in pool order. A block-major schedule puts
        # every subIterK of a tile in the pool, so an accumulator has more than one
        # writer; that is still safe to move, because what the store needs is only
        # that the writes land before it reads that register, in their original
        # order. Both get assigned the same gap below and are re-inserted in this
        # order, so the chain is preserved. Single-writer pools (the stock
        # [subIterK][tile] schedule) keep exactly their previous behaviour.
        producersByReg = {}
        writesByProducer = {}
        for inst in allInsts:
            ids = self._plsinRegisterIds(getattr(inst, "acc", None))
            if not ids:
                continue
            writesByProducer[id(inst)] = set(ids)
            for reg in ids:
                producersByReg.setdefault(reg, []).append(inst)

        flat = list(storeModule.flatitems())
        position = {id(item): idx for idx, item in enumerate(flat)}
        plans = []
        # Woven store cacheline align: per capture, a {pairIdx: quadBase} lease letting
        # the plain-woven store draw its pack scratch quad from retired operand VGPRs
        # (the free-list) instead of the dedicated pack ring. Consumed by the caller's
        # second emit pass + _pairPackQuad. Empty unless the store cacheline align is on.
        self._wovenPackPlans = []
        # Lease two-pass: the pack leases are computed from pass 1's placement
        # (applyMoves=False). Pass 2 re-emits the store with the leases applied (and, under
        # the store cacheline align, the blends), which changes instruction counts; a free re-plan
        # could put a reader in a LATER gap than the lease plan assumed and have it read an
        # operand already leased as a pack quad. So pass 2 is pinned: a producer may only go
        # to its pass-1 gap or an earlier one (earlier = operand retires sooner = lease still
        # valid), and a producer pass 1 left in the loop stays there.
        _pinned = bool(getattr(self, "_pinToPass1", False)) and applyMoves
        # physical VGPR -> earliest pairIdx that was leased it as part of a pack quad
        _leasedBy = {}
        if _pinned:
            for _pp, _base in (getattr(self, "_activePackPlan", None) or {}).items():
                if isinstance(_base, int):
                    for _r in range(_base, _base + 4):
                        _leasedBy[_r] = min(_leasedBy.get(_r, _pp), _pp)
        if not applyMoves:
            self._pass1Placement = {}
        import re as _rePin
        def _pairOfGap(_g):
            _m = _rePin.search(r"pair(\d+)", getattr(_g, "name", "") or "")
            return int(_m.group(1)) if _m else -1
        for capture in captures:
            consumers = {}
            consumedRegs = {}
            seenReadIds = set()
            candidates = []   # (anchorPos, gap)
            validCapture = True
            for pair in capture.get("pairs", []):
                gap = pair.get("gap")
                anchor = pair.get("gapAnchor")
                anchorPos = position.get(id(anchor))
                if gap is not None and anchorPos is not None:
                    candidates.append((anchorPos, gap))
                for readInst, source in pair.get("reads", []):
                    ids = self._plsinRegisterIds(source)
                    readPos = position.get(id(readInst))
                    if (ids is None or len(ids) != 1 or readPos is None
                            or ids[0] in seenReadIds):
                        validCapture = False
                        break
                    seenReadIds.add(ids[0])
                    for producer in producersByReg.get(ids[0], ()):
                        consumedRegs.setdefault(id(producer), set()).add(ids[0])
                        consumers[id(producer)] = min(
                            consumers.get(id(producer), readPos), readPos)
                if not validCapture:
                    break
            if not validCapture:
                plans.append({})
                continue

            qualifying = [p for p in allInsts
                          if consumers.get(id(p)) is not None
                          and consumedRegs.get(id(p)) == writesByProducer.get(id(p))]
            # Epilogue register allocator (single-pass placement). Each movable terminal
            # MFMA has a liveness window [lower, readPos): `lower` is the position after
            # its operands are written -- for the woven store the operands are produced in
            # the main loop, before the store module, so lower == 0 -- and `readPos` is
            # where the store reads its accumulator. Place it ALAP: the latest store gap
            # strictly before readPos that still leaves >= requiredCycles instructions of
            # MFMA->acc separation. This IS the production placement (it replaces the former
            # _lastQualifyingGap solver with the same rule expressed as the allocator's
            # forward pass), so the cacheline align free-list -- which recycles each operand as its
            # MFMA retires at its gap -- is an incremental addition, not a second scheduler.
            # candidates is built in store-pair order == ascending anchorPos, so the
            # in-order scan's last qualifying gap is the ALAP (highest-anchor) one.
            capturePlan = {}
            # Placement policy is ALAP (last qualifying gap): maximises each
            # MFMA->accRead separation.
            # BANDED reorder (woven cacheline align): cluster each A-tile's terminal MFMAs into a
            # contiguous gap-band, tiles ordered by Abase ascending (band 0 = earliest
            # gaps). Goal: a tile retires when its band ends -> incremental A-tile
            # retirement, so the cacheline align free-list grows earlier WITHOUT the ASAP collapse
            # (each band still spans several gaps; all gaps stay occupied). A producer
            # whose readPos forbids every gap in its band (its earliest-column reader
            # needs an earlier gap than the band provides) falls back to the ALAP pick
            # -- this fallback is exactly where the structural floor shows up: tiles in
            # LATE bands cannot fully cluster because their early-readPos readers are
            # anchored to the early gaps.
            _band = bool(self._wovenCachelineAlignOn()) and not _pinned
            # WEAVE_BAND_CAP=N: capacity-limited variant. Uncapped banding piles every
            # late reader of a tile into the band's last gap; the convert-interleave
            # can only isolate 3 MFMAs per gap (4 cvt_pk in two groups), so N=3 keeps
            # every MFMA separated while still retiring tiles early.
            _bandCap = self.WOVEN_CACHELINE_ALIGN_BAND_CAP if _band else 0
            _bandOf = {}   # pairIdx -> band index; _tileBand: Abase -> band index
            if _band:
                def _aBaseP(_p):
                    _ks = self._plsinRegisterKeys(getattr(_p, "a", None)) or ()
                    return _ks[0][2] if _ks and _ks[0] is not None else -1
                import re as _reb
                def _pairOfB(_g):
                    _m = _reb.search(r"pair(\d+)", getattr(_g, "name", "") or "")
                    return int(_m.group(1)) if _m else -1
                _tiles = sorted({_aBaseP(p) for p in qualifying})
                _nb = max(1, len(_tiles))
                _tileBand = {t: i for i, t in enumerate(_tiles)}
                _candPairsSorted = sorted({_pairOfB(g) for _, g in candidates if _pairOfB(g) >= 0})
                # split the sorted gap pairIdxs into _nb contiguous bands
                _bandPairs = {}
                for _i, _pi in enumerate(_candPairsSorted):
                    _b = (_i * _nb) // max(1, len(_candPairsSorted))
                    _bandPairs.setdefault(_b, []).append(_pi)
            for producer in qualifying:
                readPos = consumers[id(producer)]
                chosen = None
                chosenBand = None   # banded pick (latest qualifying gap within the tile's band)
                _pin = self._pass1Placement.get((len(plans), id(producer))) if _pinned else None
                if _pinned and _pin is None:
                    continue
                if _pinned and _leasedBy:
                    # Hard guarantee, independent of how well the passes line up: a producer
                    # must run before any pair that was leased one of its operand registers.
                    for _c in self._plsinOperands(producer, self._PLSIN_MFMA_SOURCES):
                        for _kk in (self._plsinRegisterKeys(_c) or ()):
                            if _kk is not None and _kk[1] is None and _kk[2] in _leasedBy:
                                _pin = min(_pin, _leasedBy[_kk[2]] - 1)
                for anchorPos, gap in candidates:
                    if anchorPos >= readPos:
                        continue
                    if _pin is not None and _pairOfGap(gap) > _pin:
                        continue
                    # Instructions, not cycles: a conservative stand-in, since each issues
                    # in at least one cycle, so N of them span at least N cycles.
                    instsBetween = sum(1 for item in flat[anchorPos + 1:readPos]
                                       if isinstance(item, Instruction))
                    if instsBetween >= requiredCycles:
                        chosen = gap
                        if _band and not _bandCap:
                            _b = _tileBand.get(_aBaseP(producer))
                            if _b is not None and _pairOfB(gap) in set(_bandPairs.get(_b, ())):
                                chosenBand = gap   # latest qualifying gap inside the band
                if _band and chosenBand is not None:
                    chosen = chosenBand
                if chosen is not None:
                    capturePlan[id(producer)] = chosen
            if _bandCap:
                # Start from ALAP, then per tile (Abase ascending) find the first gap G at or
                # after its band end by which all its readers fit under the cap, and move its later
                # readers into the latest free slots <= G. Any earlier gap than the ALAP
                # one qualifies (more MFMA->read separation). Producers sharing a readPos
                # share an accumulator and move together.
                _gapIdx = {id(g): i for i, (_, g) in enumerate(candidates)}
                _gapObj = [g for _, g in candidates]
                _placed = [p for p in qualifying if id(p) in capturePlan]
                _load = {}
                for _p in _placed:
                    _gi = _gapIdx[id(capturePlan[id(_p)])]
                    _load[_gi] = _load.get(_gi, 0) + 1
                _groups = {}
                for _p in _placed:
                    _groups.setdefault(consumers[id(_p)], []).append(_p)
                def _cur(_k):
                    return _gapIdx[id(capturePlan[id(_groups[_k][0])])]
                for _t in _tiles:
                    _keys = sorted({consumers[id(_p)] for _p in _placed if _aBaseP(_p) == _t})
                    # Aim for the tile's band end, not earlier: pulling further forward
                    # than the band needs starves the late stores of MFMAs.
                    _bandEnd = max((_gapIdx[id(g)] for _, g in candidates
                                    if _pairOfB(g) in set(_bandPairs.get(_tileBand[_t], ()))),
                                   default=0)
                    for _G in range(_bandEnd, len(_gapObj)):
                        _free = {g: _bandCap - _load.get(g, 0) for g in range(_G + 1)}
                        _assign = {}
                        for _k in sorted((k for k in _keys if _cur(k) > _G), reverse=True):
                            _n = len(_groups[_k])
                            _tgt = next((g for g in range(_G, -1, -1) if _free[g] >= _n), None)
                            if _tgt is None:
                                _assign = None
                                break
                            _free[_tgt] -= _n
                            _assign[_k] = _tgt
                        if _assign is None:
                            continue
                        for _k, _tgt in _assign.items():
                            _n = len(_groups[_k])
                            _load[_cur(_k)] -= _n
                            _load[_tgt] = _load.get(_tgt, 0) + _n
                            for _p in _groups[_k]:
                                capturePlan[id(_p)] = _gapObj[_tgt]
                        break
            if not applyMoves:
                for _p in qualifying:
                    if id(_p) in capturePlan:
                        # keyed per capture: every capture plans the same producers
                        self._pass1Placement[(len(plans), id(_p))] = _pairOfGap(capturePlan[id(_p)])
            if self._wovenCachelineAlignOn():
                # Drive the active EpilogueFreeList forward through the drain: walk pairs in
                # ascending gap position, and as each pair's relocated MFMAs execute, release
                # an operand VGPR the instant its LAST reader has run (reader-count hits 0).
                # free_before_pair[k] = pool size the moment pair k drains, i.e. what the cacheline align
                # could acquire there. INERT: nothing acquires, so plain-woven assembly is
                # unchanged. Validated against the direct retire<position schedule.
                _sys = __import__("sys")
                def _opoffs(_p):
                    _o = set()
                    for _c in self._plsinOperands(_p, self._PLSIN_MFMA_SOURCES):
                        for _kk in (self._plsinRegisterKeys(_c) or ()):
                            if _kk is not None and _kk[1] is None:  # resolved VGPR offset
                                _o.add(_kk[2])
                    return _o
                _gapAnchor = {id(_g): _ap for _ap, _g in candidates}
                _placed = [(_gapAnchor[id(capturePlan[id(_p)])], _p) for _p in qualifying
                           if id(_p) in capturePlan and id(capturePlan[id(_p)]) in _gapAnchor]
                _byPos = {}
                _readerCount = {}
                for _pos, _p in _placed:
                    _byPos.setdefault(_pos, []).append(_p)
                    for _off in _opoffs(_p):
                        _readerCount[_off] = _readerCount.get(_off, 0) + 1
                _fl = EpilogueFreeList()
                _pairPos = sorted({_ap for _ap, _g in candidates})
                _curve = []
                _acq = []                                   # per-pair acquired quad base (or -1)
                # STAGGERED store: pair k's pack quad is held live until pair k+1's deferred
                # store, so pairs k and k+1 are CONCURRENTLY live. Defer give_back by one pair
                # so two consecutive pairs never receive the same base (which would let
                # Phase1(k+1)'s cvt clobber pending Phase2b(k)). Non-stagger keeps the original
                # acquire-then-immediately-give-back (one live quad).
                _stagger = bool(self._wovenCachelineAlignOn())
                _prevHeld = None
                for _P in _pairPos:
                    _curve.append(_fl.free_count())        # pool as pair _P begins to drain
                    # try to draw one 2-aligned quad from the pool available BEFORE this pair
                    # drains (regs retired strictly earlier); scratch, so give it right back.
                    _qb = _fl.acquire_quad()
                    _acq.append(_qb if _qb is not None else -1)
                    if _qb is not None:
                        if _stagger:
                            if _prevHeld is not None:
                                _fl.give_back(_prevHeld)   # free pair (k-1) only now (held 1 pair)
                            _prevHeld = _qb
                        else:
                            _fl.give_back(_qb)
                    for _p in _byPos.get(_P, ()):          # this pair's MFMAs now execute
                        for _off in _opoffs(_p):
                            _readerCount[_off] -= 1
                            if _readerCount[_off] == 0:    # last reader done -> retire
                                _fl.release([_off])
                if _stagger and _prevHeld is not None:
                    _fl.give_back(_prevHeld)               # drain the last held quad
                # cross-check against the direct schedule (retire position = max reader pos)
                _retire = {}
                for _pos, _p in _placed:
                    for _off in _opoffs(_p):
                        _retire[_off] = max(_retire.get(_off, -1), _pos)
                _expect = [sum(1 for _r in _retire.values() if _r < _P) for _P in _pairPos]
                _mono = all(_curve[_i] >= _curve[_i-1] for _i in range(1, len(_curve)))
                _nAcq = sum(1 for _q in _acq if _q >= 0)
                # Build the pack lease: pair position -> pairIdx (from the gap name), then
                # {pairIdx: acquired quad base} for pairs that got one. Stash per capture.
                import re as _re
                _posToPair = {}
                for _ap, _g in candidates:
                    _m = _re.search(r"pair(\d+)", getattr(_g, "name", "") or "")
                    if _m is not None:
                        _posToPair[_ap] = int(_m.group(1))
                _packPlan = {}
                for _i, _P in enumerate(_pairPos):
                    if _acq[_i] >= 0 and _P in _posToPair:
                        _packPlan[_posToPair[_P]] = _acq[_i]
                self._wovenPackPlans.append(_packPlan)
            plans.append(capturePlan)

        if not applyMoves:
            # Lease pass-1: plans/leases computed above; defer the actual move to
            # pass 2 so the loop keeps its terminal MFMAs for the re-emitted store.
            return 0

        moved = {id(inst) for inst in allInsts}
        moved -= self._plsinProducersWithClobberedSources(emitted_3d, allInsts)
        for plan in plans:
            moved.intersection_update(plan.keys())
        if not moved:
            return 0

        # Every activation/runtime path receives its own instruction objects.
        for plan in plans:
            for producer in allInsts:
                if id(producer) in moved:
                    plan[id(producer)].add(copy.deepcopy(producer))
        for em, insts in mfmaEms:
            em.instructions = [inst for inst in insts if id(inst) not in moved]
        return len(moved)

    def _weaveFillersIntoMfmaGaps(self, flat, numFillers, emitFiller, woven,
                                  perGap=None, stride=None, tailStart=None):
        """Shared MFMA-gap weaver for the PLSIN hoist passes (B3): the single place
        that decides WHERE hoisted fillers land relative to the loop's MFMAs. Both the
        NGLL coord-hoist and the NLL store-init hoist route through here so a placement
        policy change (e.g. C1 terminal-gap targeting) is made once.

        Walk `flat`, copying each item into `woven`; after each MFMA, drop fillers per
        the policy. `emitFiller(idx, woven) -> nextIdx` emits ONE filler unit (a single
        instruction, or a multi-instruction block / SCC carry-chain) into `woven` and
        returns the next filler index; `numFillers` is the total unit count. Exactly one
        policy is given:
          perGap=k    : packed   -- up to k fillers immediately after each MFMA
          stride=s    : spread   -- one filler after every s-th MFMA
          tailStart=t : terminal -- one filler after each MFMA past the t-th (C1): the
                        exposed back-to-back tail MFMAs stall (~48c on ATT) while the
                        earlier gaps already overlap the loop's ds_reads, so directing
                        the fillers at the tail hides the real stalls instead of
                        redundantly re-hiding already-covered early gaps.
        Leftover fillers (fewer targeted gaps than fillers) are appended in order.
        Returns the next filler index consumed."""
        idx = 0
        credit = 0
        mfmaSeen = 0
        for inst in flat:
            woven.add(inst)
            isMfma = isinstance(inst, (MFMAInstruction, MXMFMAInstruction))
            if isMfma:
                mfmaSeen += 1
            if idx >= numFillers or not isMfma:
                continue
            if perGap is not None:
                for _ in range(perGap):
                    if idx >= numFillers:
                        break
                    idx = emitFiller(idx, woven)
            elif tailStart is not None:
                if mfmaSeen > tailStart:
                    idx = emitFiller(idx, woven)
            else:
                credit += 1
                if credit >= stride:
                    credit = 0
                    idx = emitFiller(idx, woven)
        while idx < numFillers:  # fewer targeted gaps than fillers: append the remainder
            idx = emitFiller(idx, woven)
        return idx

    @staticmethod
    def _plsinStageDrainUnits(stage):
        """Split a staged drain into one unit per D store.

        A unit is the whole accvgpr_read -> cvt_pk -> buffer_store chain for one
        subtile, kept together so scattering never separates a store from the pack
        that feeds it. Anything ahead of the first store (the stage's N-group label
        and its deferred SrdD row increment) leads the first unit, and any trailing
        remainder joins the last, so the drain's program order survives the scatter.
        """
        from rocisa.instruction import BufferStoreB64, BufferStoreB128
        units, cur = [], []
        for item in stage.flatitems():
            cur.append(item)
            # Staged store cacheline align: a held pair's prep is a unit of its own with no store;
            # the emitter tags its last instruction.
            if isinstance(item, (BufferStoreB64, BufferStoreB128)) \
                    or "[plsin-unit-cut]" in (getattr(item, "comment", "") or ""):
                units.append(cur)
                cur = []
        if cur:
            if units:
                units[-1].extend(cur)
            else:
                units.append(cur)
        return units

    @staticmethod
    def _plsinRelaxDrainStoreWaits(module):
        """Keep the woven drain's D stores out of the partition's load waits.

        gfx9-class targets share one vmcnt between VMEM loads and stores, so the
        `s_waitcnt vmcnt(0)` a partition emits to cover the global loads feeding LDS
        also blocks on every D store the weave just issued -- even though nothing in
        the kernel reads D back. That hands back the whole point of the weave: the
        stores get tucked into MFMA shadows and then the next barrier bills for them.

        SWaitCnt models loads and stores as separate vlcnt/vscnt fields and folds them
        (vmcnt = vlcnt + vscnt) only when the target has a single counter, so raising
        vscnt relaxes exactly the store half and leaves the load wait intact.

        Only stores issued after the last global load are excluded. vmcnt retires in
        issue order, so those are the trailing entries a wait can skip while still
        guaranteeing every load ahead of them has landed; a store issued before a load
        is covered by that load's own wait and must keep counting. Waits with no vmcnt
        component (lgkmcnt-only) are left alone, since giving them a vscnt would invent
        a vmcnt wait rather than relax one.
        """
        from rocisa.instruction import SWaitCnt, GlobalReadInstruction, \
            BufferStoreB64, BufferStoreB128
        pending, relaxed = 0, 0
        for inst in module.flatitems():
            if isinstance(inst, GlobalReadInstruction):
                pending = 0
            elif isinstance(inst, (BufferStoreB64, BufferStoreB128)):
                pending += 1
            elif isinstance(inst, SWaitCnt) and pending:
                if inst.vlcnt == -1 and inst.vscnt == -1:
                    continue
                inst.vscnt = (inst.vscnt if inst.vscnt > 0 else 0) + pending
                relaxed += 1
        return relaxed

    @staticmethod
    def _plsinRegisterKeys(container):
        """Comparable identities for a register container, symbolic or resolved.

        _plsinRegisterIds gives up whenever a container still carries a symbolic
        name, which at weave time is every accumulator -- they stay ValuC-relative
        until allocation. For a hazard bar that is not merely imprecise, it is
        silently wrong in the unsafe direction: the conflict disappears and the
        drain weaves straight through the MFMAs it collides with. Two containers
        naming the same symbol at the same offset are the same register whether or
        not the index is resolved yet, so compare on (type, symbol, offset).

        Returns None for a container that is neither named nor placed, which the
        caller must treat as "cannot prove safe".
        """
        from rocisa.container import RegisterContainer
        if not isinstance(container, RegisterContainer):
            return ()          # immediates and the like hold no register identity
        regNum = container.regNum or 0
        name = container.regName
        if name is not None:
            base = name.getTotalOffsets()
            return tuple((container.regType, name.name, base + i) for i in range(regNum))
        base = container.regIdx
        if base is None or base < 0:
            return None
        return tuple((container.regType, None, base + i) for i in range(regNum))

    @staticmethod
    def _plsinOperands(inst, attrs):
        """Containers reachable from ``inst`` under any of ``attrs``.

        Operand attributes are per-instruction, not uniform: MFMAs expose a/b/acc
        while the drain's reads and writes are srcs/dst. Probing a name the class
        does not have yields nothing rather than raising, so a wrong guess here is a
        silent no-op -- hence naming every spelling that carries operands.

        Operand lists are rocisa vectors, not builtin sequences, so dispatch on "is
        it a single container" rather than on list/tuple: guessing the latter treats
        a whole srcs vector as one unreadable operand and drops every register in it.
        """
        from rocisa.container import RegisterContainer
        for attr in attrs:
            value = getattr(inst, attr, None)
            if value is None:
                continue
            if isinstance(value, RegisterContainer):
                yield value
            else:
                try:
                    yield from value
                except TypeError:
                    yield value

    # MFMAs accumulate, so acc is both written and read; a/b are read-only.
    _PLSIN_MFMA_WRITES = ("acc", "acc2")
    _PLSIN_MFMA_READS  = ("a", "b", "acc", "acc2")
    # Matrix and scale inputs only. acc is left out on purpose: the capture
    # planner already orders the accumulator chain, and it is the inputs that
    # nothing was checking.
    _PLSIN_MFMA_SOURCES = ("a", "b", "mxsa", "mxsb")
    _PLSIN_UNIT_READS  = ("srcs", "src")
    _PLSIN_UNIT_WRITES = ("dst", "dsts")

    def _epilogueDefUse(self, inst):
        """General (writes, reads) register-key sets for ONE store-module instruction.

        writes = the ``dst`` register (the single VALU/scalar write; memory stores have
        none). reads = every other register operand, taken from ``getParams()`` rather
        than ``srcs`` -- ``getParams`` is the only accessor that also exposes a memory
        op's operands (a buffer_store's vdata/vaddr live nowhere in ``dst``/``srcs``, so
        a srcs-only scan would wrongly free the store's data quad before the store). The
        dst appears first in ``getParams`` when present, so reads = params minus dst.
        Both are sets of ``_plsinRegisterKeys`` keys; immediates contribute nothing.
        """
        writes = set()
        dst = getattr(inst, "dst", None)
        dk = self._plsinRegisterKeys(dst) if dst is not None else None
        if dk:
            writes.update(dk)
        reads = set()
        try:
            params = list(inst.getParams())
        except Exception:
            params = []
        for p in params:
            k = self._plsinRegisterKeys(p)
            if k:
                reads.update(k)
        reads -= writes   # a reg that is only the dst is a write, not a read
        return writes, reads

    def _plsinDrainReadyBars(self, flat, mfmaPos, units):
        """For each drain unit, the last MFMA index it must be placed after.

        Two hazards pin a unit, and only the first is about accumulators:
          RAW  the drain's reads must follow every MFMA still accumulating into
               the subtile they drain;
          WAR  the drain's temps are borrowed operand VGPRs (the fused store lends
               itself the K=0 A/B tiles), so a unit must also follow every MFMA
               that still reads a register the unit overwrites. After the last
               MFMA -- where this drain used to sit -- that is vacuous, which is
               why the lend is safe today and why weaving it inward is not.
        """
        def keys(inst, attrs):
            out = []
            for container in self._plsinOperands(inst, attrs):
                ids = self._plsinRegisterKeys(container)
                if ids is None:
                    return None
                out.extend(ids)
            return out

        lastWriter, lastReader = {}, {}
        for i in mfmaPos:
            inst = flat[i]
            written = keys(inst, self._PLSIN_MFMA_WRITES)
            read = keys(inst, self._PLSIN_MFMA_READS)
            if written is None or read is None:
                return None
            for reg in written:
                lastWriter[reg] = i
            for reg in read:
                lastReader[reg] = i
        readyAfter = []
        for unit in units:
            bar = -1
            for item in unit:
                read = keys(item, self._PLSIN_UNIT_READS)
                written = keys(item, self._PLSIN_UNIT_WRITES)
                if read is None or written is None:
                    return None
                for reg in read:
                    bar = max(bar, lastWriter.get(reg, -1))
                for reg in written:
                    bar = max(bar, lastReader.get(reg, -1))
            readyAfter.append(bar)
        return readyAfter

    def _weaveStageDrainIntoOwnPartition(self, partModule, units, label, absRowAddr):
        """Place stage p's units inside partition p, each at its own ready bar.

        The deferred path hands stage p to partition p+1, where none of p's MFMAs
        remain, so every bar there is vacuous and the units get spread by stride
        alone. Measured on MT256x256 that leaves every store issuing about 21 MFMAs
        after its accumulators went final, and strands the last stage's units past
        the final MFMA with no cover at all.

        Here the bars are real -- the MFMAs that finalize a unit are in this very
        module -- so a unit can be dropped in as soon as its own accumulators are
        done, which is the earliest any placement could legally put it.

        Only units that still have MFMAs behind them are placed. A unit whose bar
        falls at the end of the partition would be issuing exposed, which is worse
        than what the deferred path gives it, so it is handed back as leftover and
        takes the old route into partition p+1.

        Returns (module, leftoverUnits); (None, units) when nothing could be placed.
        """
        from rocisa.code import Module
        from rocisa.instruction import MFMAInstruction, MXMFMAInstruction
        # Same gate as the last-partition weave: reordering the drain is only safe
        # once rows are addressed absolutely, otherwise moving a unit moves the rows
        # it writes because D is reached through the SrdD cursor.
        if not self.config.blockSched or not absRowAddr:
            return None, units
        flat = list(partModule.flatitems())
        mfmaPos = [i for i, inst in enumerate(flat)
                   if isinstance(inst, (MFMAInstruction, MXMFMAInstruction))]
        if not units or not mfmaPos:
            return None, units
        readyAfter = self._plsinDrainReadyBars(flat, mfmaPos, units)
        if readyAfter is None:
            return None, units
        # Keep this many MFMAs behind a unit for it to be worth placing here.
        reserve = 2
        # The bars already space the units: a unit's accumulators are finalized by
        # a different MFMA than its neighbour's, so placing each one straight at its
        # bar spreads them without any pacing term. Adding a stride on top only
        # holds units back past the point they became legal, which is the delay this
        # is removing -- so there is no extra spacing.
        spacing = 1
        woven = Module(f"{label}_earlydrain")
        placed, idx, sinceLast = [], 0, 0
        for i, inst in enumerate(flat):
            woven.add(inst)
            if not isinstance(inst, (MFMAInstruction, MXMFMAInstruction)):
                continue
            sinceLast += 1
            behind = sum(1 for p in mfmaPos if p > i)
            while (idx < len(units) and readyAfter[idx] < i
                   and sinceLast >= spacing and behind >= reserve):
                for item in units[idx]:
                    woven.add(item)
                placed.append(idx)
                idx += 1
                sinceLast = 0
                break
        if not placed:
            return None, units
        self._plsinRelaxDrainStoreWaits(woven)
        return woven, units[idx:]

    def _weaveDrainAcrossMfmas(self, partModule, units, name, relaxWaits):
        """Scatter a drain's store units one-per-gap through partModule's MFMAs.

        The shared body of the two stride-paced weaves below. A drain issued as one
        block leaves every accvgpr_read and cvt_pk exposed; spread across the MFMAs
        that same VALU work rides in their issue shadows, which is the interleave
        the reference kernel gets from its own block drain.

        Each unit is pinned behind the RAW/WAR bar _plsinDrainReadyBars computes
        for it, and units that never clear their bar stay in order at the end.
        Returns None, leaving the caller's module untouched, if the drain cannot be
        placed at all.
        """
        from rocisa.code import Module
        from rocisa.instruction import MFMAInstruction, MXMFMAInstruction
        flat = list(partModule.flatitems())
        mfmaPos = [i for i, inst in enumerate(flat)
                   if isinstance(inst, (MFMAInstruction, MXMFMAInstruction))]
        if not units or not mfmaPos:
            return None
        readyAfter = self._plsinDrainReadyBars(flat, mfmaPos, units)
        if readyAfter is None:
            return None

        # Pace against the MFMAs a unit may actually occupy: everything ahead of the
        # first unit's bar is still finalizing that unit's accumulators, so pacing
        # against the full count spends the budget on gaps no unit can take and
        # strands the rest of the drain past the last MFMA.
        usable = sum(1 for i in mfmaPos if i > readyAfter[0])
        stride = max(1, usable // len(units))
        woven = Module(name)
        idx = 0
        sinceLast = 0
        for i, inst in enumerate(flat):
            woven.add(inst)
            if not isinstance(inst, (MFMAInstruction, MXMFMAInstruction)):
                continue
            sinceLast += 1
            if idx < len(units) and sinceLast >= stride and readyAfter[idx] < i:
                for item in units[idx]:
                    woven.add(item)
                idx += 1
                sinceLast = 0
        for unit in units[idx:]:
            for item in unit:
                woven.add(item)
        if not idx:
            return None
        if relaxWaits:
            self._plsinRelaxDrainStoreWaits(woven)
        return woven

    def _weaveStagedDrainIntoPartition(self, partModule, units, label):
        """Scatter partition p's drain through partition p+1's MFMAs.

        The partition boundary does NOT make this unconditionally safe. Partition p
        owning a disjoint set of D tiles would put its accumulators out of reach of
        p+1, but the drain handed over here is not clipped to p's tiles: on
        MT128x128x512 (MIWaveTile 4x4) it reads a0-a63 while p+1 accumulates into
        a32-a63, so a third of the drain reads registers p+1 is still writing. The
        bars therefore apply across partitions just as they do within one.
        """
        return self._weaveDrainAcrossMfmas(partModule, units, f"{label}_stagedrain",
                                           relaxWaits=True)

    def _weaveLastPartitionDrain(self, partModule, units, label, absRowAddr):
        """Scatter the LAST partition's drain through its own trailing MFMAs.

        Partitions 0..n-2 hand their drain to the next partition. The last has no
        successor, so its whole drain lands back-to-back after the final MFMA with
        nothing to hide it -- on MT256x256 that is every store of the last stage
        issuing fully exposed.

        Cover does exist inside the partition: its stores are subtile ordered and so
        are the MFMAs that finalize them, so store b's accumulators are already final
        while blocks b+1.. are still accumulating into different registers. The MFMAs
        that close a later block are in the very region being woven, so units are
        pinned behind the same bars the cross-partition weave uses; units that never
        clear their bar stay in order at the end.
        """
        # Reordering the drain is only safe where a store's address does not depend
        # on how many stores ran before it. Elsewhere D is reached through the SrdD
        # cursor, which the row advances walk forward in issue order, so moving a
        # unit moves the rows it writes -- that was the miscompare this used to
        # carry. Absolute row addressing removes that dependence and is scoped to
        # block-scheduled tiles, so this follows the same scope; it also drops out
        # for kernels whose co-stores keep their own cursor, which is why both are
        # asked here rather than inferred from one another.
        if not self.config.blockSched or not absRowAddr:
            return None
        # relaxWaits is off: it raises vscnt by the stores seen since the last
        # global load, and this module has already been through it once for the
        # previous partition's drain. A second pass would add that count on top of
        # its own result and relax the partition's load waits past the loads they
        # exist to cover. These stores therefore keep counting against the
        # partition's vmcnt, which costs cover but cannot lose a load.
        return self._weaveDrainAcrossMfmas(partModule, units, f"{label}_lastdrain",
                                           relaxWaits=False)

    def _weaveStoreInitIntoLoop(self, loopModule, units, label):
        """Step 4 store-init hoist: scatter the fused store's branch/memory-free SrdD
        address-math prep into the FUSED NLL's MFMA gaps (mirrors the NGLL coord-hoist).

        `units` (from KernelWriterAssembly._splitHoistableStoreInit) are either
        ('alu', inst) -- a pure-ALU/RegSet instruction that is scattered one-per-slot
        into an MFMA's issue shadow -- or ('block', [insts]) -- a self-contained
        branch/label/compare region that is dropped CONTIGUOUSLY into a single gap so a
        taken branch never jumps across an interleaved loop MFMA. No unit contains a
        memory/counter op (the splitter fenced those off), so the loop's vmcnt/lgkmcnt
        waits are unaffected, and MFMAs never touch SCC so relocating the SALU between
        them is register-safe. SCC producer/consumer adjacency is preserved: a gap is
        not ended immediately before an SCC-reading alu unit (addc/subb/cselect), so a
        carry chain is never split by a later-gap loop scalar."""
        from rocisa.code import Module
        from rocisa.instruction import MFMAInstruction, MXMFMAInstruction
        woven = Module(f"{label}_storeinit_hoistwoven")
        nU = len(units)
        flat = list(loopModule.flatitems())
        if nU == 0:
            for inst in flat:
                woven.add(inst)
            return woven

        # A gap must not end right before an SCC-consuming carry or select, so an
        # add/addc chain is never split across MFMA gaps. VALU carries read VCC and
        # never appear in the pure-SALU store-init units.
        from .InstructionPredicates import readsSccCarry

        def _emitUnit(uidx, woven):
            """Emit units[uidx] (a 'block' drops contiguously; an 'alu' drops one, then
            greedily pulls any immediately-following SCC-consumer alu units so an
            add/addc carry chain is never split across MFMA gaps). Returns next uidx."""
            kind, payload = units[uidx]
            if kind == WEAVE_UNIT_BLOCK:
                for bi in payload:
                    woven.add(bi)
                return uidx + 1
            woven.add(payload)
            uidx += 1
            while uidx < nU and units[uidx][0] == WEAVE_UNIT_ALU and readsSccCarry(units[uidx][1]):
                woven.add(units[uidx][1])
                uidx += 1
            return uidx

        # Placement: SPREAD the hoisted address-math units evenly across ALL of the
        # loop's MFMA gaps (default) rather than packing them into the first few.
        # The terminal MFMAs of the fused NLL run back-to-back (their operands' local
        # reads are already done, so there is no LDS work left to interleave) and ATT
        # shows those exposed MFMAs stall ~48c each, while an MFMA that follows any
        # VALU/SALU stalls ~0c. Front-loading (legacy perGap) dropped every unit into
        # the early gaps that ALSO overlap the loop's ds_reads -- redundant hiding --
        # leaving the terminal run fully exposed. Spreading fills the terminal gaps too.
        # Placement itself is delegated to the shared _weaveFillersIntoMfmaGaps.
        totalMfma = sum(1 for i in flat
                        if isinstance(i, (MFMAInstruction, MXMFMAInstruction)))
        # Drop one unit after roughly every `stride`-th MFMA so the units span the
        # whole loop, including the exposed back-to-back tail.
        stride = max(1, totalMfma // nU) if totalMfma else 1
        self._weaveFillersIntoMfmaGaps(flat, nU, _emitUnit, woven, stride=stride)
        return woven

    def _emitFusedFrontGuard(self, writer, kernel, label, plainLabel):
        """Loop-invariant front guard for PostLoopStoreInNll: fall through to the
        FUSED NLL only when the NLL is terminal (no tail loop), beta==0, and the
        tile is subtile-aligned (NonEdge); otherwise branch to `plainLabel` (the
        PLAIN NLL).

        - PostLoopHasTail (SizesSum % DepthU, computed before the main loop) is 0 iff
          the NLL is the terminal K-step (no flat tail loop follows).
        - beta==0 is required because the fused paired store writes D directly without
          the read-C / alpha*acc+beta*C path.
        - Full-tile (Option A): the fused store is emitted branch-free (no per-pair
          OOB guards / scalar fallback / align8 exec mask), which is only correct when
          THIS workgroup covers a complete MacroTile in both M and N. "NonEdge" is not
          sufficient — checkIsEdgeSubtile treats an 8-aligned M remainder (and any N
          remainder under storeAlign8) as NonEdge, but those are partial tiles that need
          the guards. So the front guard here demands a full tile: FUSED only when
          the last WG remainder is exactly 0 (SizeI%MT0==0 && SizeJ%MT1==0); interior WGs
          are always full and stay FUSED-eligible. Partial edge-strip WGs fall back to the
          PLAIN NLL + edge-capable post-loop store.
        """
        from rocisa.code import Module

        module = Module(f"{label}_FusedFrontGuard")
        module.addComment1("PostLoopStoreInNll front guard: FUSED iff (no tail) && beta==0 && full-tile, else PLAIN")
        # Shared guard (single source of truth, also used by the post-loop dedup): the
        # no-tail test is recomputed transiently from SizesSum here (no persistent
        # PostLoopHasTail SGPR).
        # plainLabel sits past the whole FUSED store body; with bias/SAV that body
        # exceeds the +-simm16 short-branch range, so force 32-bit long branches.
        module.add(writer.emitFusedStoreGuard(kernel, plainLabel, longBranch=True))
        return module

    def _buildFourDeepTailEntry(self, writer, kernel, nll_ft_3d):
        """Build the four-deep tail body's entry wait, barrier and LR prime.

        Returned rather than emitted: it is that body's entry sequence, so it has
        to sit behind the fused guard with the body it serves. The plain arm keeps
        the baseline NGLL/NLL pair's own sync. Also installs the mid-body sync for
        the in-flight half when the entry wait is split.
        """
        from rocisa.code import Module

        # The four-deep body issues no global reads, so its own schedule
        # sees nothing in flight and places no drain. What is in flight
        # belongs to the mainloop: offsetPartition == numPartitions puts
        # every load two macro tiles ahead, which is the half of LDS this
        # body reads second -- and it reaches that half in partition 0,
        # ahead of every wait it does have. The split pair never needed
        # this, because the NGLL stood between the loads and the NLL that
        # read them.
        #
        # The count is how many of those loads may stay in flight past the
        # barrier, and _tailEntryInflightBound derives it.
        from rocisa.instruction import SWaitCnt
        from ...KernelWriterModules import subtileBarrier
        self._tail_uid_sync_slot = self._tailUidSyncSlot(nll_ft_3d)
        # Split entry: give the in-flight half its own wait and barrier at the
        # first read that touches it, so the entry wait only has to cover the
        # resident half. That replaces the entry vmcnt(0) with a bounded wait,
        # the correct shape for a half the barrier already covers. The arm is
        # MFMA-bound, so the cycles this recovers land back on the critical
        # path rather than shortening the kernel.
        splitWait = self._tail_uid_sync_slot is not None
        entryVmcnt = (self._tailEntryResidentBound() if splitWait
                      else self._tailEntryInflightBound())
        # Collected rather than emitted: this is the four-deep body's entry
        # sequence, so it belongs behind the fused guard with the body it
        # serves. The plain arm keeps the baseline pair's own sync.
        tailPrelude = Module("FourDeepTailEntry")
        tailPrelude.add(SWaitCnt(vlcnt=entryVmcnt, dscnt=-1, vscnt=-1,
                            comment="four-deep tail: retire the mainloop's"
                                    " loads before reading what they wrote"))
        tailPrelude.add(subtileBarrier(kernel, "four-deep tail entry"))
        if self._tail_prime_emitted is not None:
            # Under tailOwnTiles the body reallocates its tiles, so the
            # operands its first MFMA expects are not the ones the mainloop
            # left behind. Read them here, after the barrier that makes the
            # mainloop's writes visible, so the body starts from LDS.
            tailPrelude.addComment0("four-deep tail: prime LR pipeline")
            tailPrelude.add(self._emitLoop(writer, kernel, "TAILPRIME",
                                      [[self._tail_prime_emitted]],
                                      schedule=False))
        if splitWait:
            _sync = Module("FourDeepTailUidSync")
            _sync.add(SWaitCnt(vlcnt=0, dscnt=-1, vscnt=-1,
                      comment="four-deep tail: retire the in-flight half"))
            _sync.add(subtileBarrier(kernel, "four-deep tail: in-flight half visible"))
            self._tail_uid_sync = {self._tail_uid_sync_slot: _sync}
        return tailPrelude

    def _emitPreloopPhase(self, writer, kernel, plsin, endLabel):
        """Emit the preloop: prefetch global reads, initC, and the tail-only exit.

        initC runs between the global-read issue and WaitGR so the zeroing MFMAs
        overlap the loads in flight. Every path has to reach it:
          PGR>=1, K>=DepthU : GR issue -> initC -> rest of preloop -> mainloop
          PGR=0             : preloop is just initC -> mainloop
          K<DepthU          : skip the prefetch GR to initC, then jump to tail

        On the MXF4 subtile path that last route forces a split, since the LDS
        read-address setup and the PLSIN guard fold are both deferred into the
        global-read shadow and the tail still needs what they produce. Every other
        kernel keeps the original single-path layout, down to the label name.
        """
        from rocisa.code import Module, Label
        from rocisa.instruction import SCmpEQU32, SCBranchSCC1, SBranch
        from rocisa.container import sgpr

        module = Module("Preloop")
        if persistentSpatialCluster(kernel) and kernel.get("ClusterBarrier", True):
            from .ClusterBarrier import subtileClusterBarrierWait
            # Consume the prologue/re-entry arrival before either the first GR
            # or a zero-iteration exit. PGR0's initC-only preloop also opens its
            # own cluster phase, so this belongs outside the emitted schedule.
            # Alpha-zero nonowners already wait and bypass this preloop entirely.
            module.add(subtileClusterBarrierWait(writer, kernel))
        _mxf4 = isMxf4SubtilePath(kernel)

        skipGRLabel = Label("SkipPreloop" if _mxf4 else "SkipPreloopGR", "")
        preloopEndLabel = Label("PreloopEnd", "")
        skipGRForTail = (not kernel["NoTailLoop"]) and self.config.pgr >= 1
        if skipGRForTail:
            if _mxf4:
                module.add(SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0,
                                     comment="K < DepthU? skip prefetch GR + initC to slow-path initC"))
                module.add(SCBranchSCC1(labelName=skipGRLabel.getLabelName(),
                                        comment="K < DepthU: skip prefetch GR, run initC on slow path"))
            else:
                module.add(SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0,
                                     comment="K < DepthU? skip prefetch GR to initC"))
                module.add(SCBranchSCC1(labelName=skipGRLabel.getLabelName(),
                                        comment="K < DepthU: skip prefetch GR, still run initC"))

        # ── Pre-loop scheduling (Change A): defer LDS read-address setup ──
        # kernelBodySubtile stashed the A/B + scale LR-offset modules (lraTileAssignment,
        # its DTL swap-vgpr init, lraTileAssignmentScaleSwizzled) on the writer instead of
        # emitting them in the prologue. These ~750-cycle loop-invariant VALU instructions
        # run while the prefetch buffer_loads are in flight; their only consumers are the
        # post-barrier ds_reads and main-loop LR swaps, which come after this point.
        # Placement: injected into the duplicated initC zone (both fast and slow paths) so
        # the offset math is interleaved with the buffer_loads as overlapping filler.
        # The canonical self._preloop_emitted is left untouched (so PAP / per-unroll copies
        # that deepcopy it remain unaffected); injection happens on the preloop_emitted copy.
        _lraDeferred = getattr(writer, "_deferredPreloopLraModules", None)

        # ── PLSIN guard-hoist: fold into the preloop global-read shadow ──
        # computePostLoopFusedStore is pure loop-invariant SALU/VALU that writes the
        # persistent PostLoopFusedStore flag (read by the NGLL/NLL front guards and the
        # post-loop dedup). Emitting it AFTER the MT0 global-read issue but BEFORE the
        # wait_gr drain lets it execute while the prefetch buffer_loads are in flight,
        # hiding its latency under the load shadow instead of exposing it on the
        # pre-main-loop critical path (KernelWriter defers it here when PGR>=1). The
        # preloop is emitted unscheduled (schedule=False, sequential list order), so a
        # simple list splice just before the first wait_gr lands the fold in the shadow.
        # Subtile fused-store path only (guarded by _plsinFusedFlagEligible); PGR==0 and
        # every other kernel are untouched.
        #
        # Must run before the deepcopy below, which snapshots _preloop_emitted.
        if (self.config.pgr >= 1
                and not getattr(self, "_foldInjectedIntoPreloop", False)
                and hasattr(writer, "_plsinFusedFlagEligible")
                and writer._plsinFusedFlagEligible(kernel)
                and self._preloop_emitted
                and self._preloop_emitted[0] and self._preloop_emitted[0][0]):
            fold_module = writer.computePostLoopFusedStore(kernel)
            em_list = self._preloop_emitted[0][0]
            drain_idx = next((i for i, em in enumerate(em_list)
                              if em.opType == 'wait_gr'), len(em_list))
            new_id = max((em.moduleId for em in em_list), default=-1) + 1
            em_list.insert(drain_idx,
                           EmittedModule(moduleId=new_id,
                                         instructions=[fold_module],
                                         before=None,
                                         source=None))
            self._foldInjectedIntoPreloop = True

            # Pre-loop scheduling (Change B): computePostLoopFusedStore may have split the
            # scale-pointer load off from the guard body (isScalarScale + hoist enabled).
            # Splice it BEFORE the first global_read so its s_waitcnt kmcnt(0) (still in the
            # guard fold above) is covered by the entire prefetch buffer_load window.
            scalePtrLoad = getattr(writer, "_plsinDeferredScalePtrLoads", None)
            if scalePtrLoad is not None:
                gr_idx = next((i for i, em in enumerate(em_list)
                               if em.opType == 'gr'), 0)
                new_id = max((em.moduleId for em in em_list), default=-1) + 1
                em_list.insert(gr_idx,
                               EmittedModule(moduleId=new_id,
                                             instructions=[scalePtrLoad],
                                             before=None,
                                             source=None))

        # ── Preloop split: initC, LRA and the PLSIN guard fold on both paths ──
        #
        # Fast path (K >= DepthU, skipGRForTail=True):
        #   [GRs] -> [initC] -> [lraDeferred] -> SBranch PreloopEnd
        #                                      -> [WaitGR, Sync, LR, SkipOps]
        #
        # Slow path (K < DepthU):
        #   Label SkipPreloop -> [initC] -> [lraDeferred] -> Label PreloopEnd
        #                     -> [guard fold] -> SCmpEQ/tailJump
        #                                     -> [WaitGR, Sync, LR, SkipOps]
        #   The tail-only route leaves from here, so it gets its own copy of the LR
        #   address setup, and the paths converge before the guard fold so both reach
        #   the single copy of it.
        #
        # NoTailLoop path (skipGRForTail=False, no split):
        #   [GRs] -> [initC] -> [lraDeferred] -> [WaitGR, Sync, LR, SkipOps]
        #   lraDeferred injected before wait_gr (no slow path exists).
        #
        # EmittedModules with source=None (opType=="") are not dispatched by
        # populate() — their instructions list is used directly as pre-built assembly.
        # EmittedModules with source=InlineModuleOp are dispatched as 'inline' and
        # built lazily by InstructionEmitter.emit_inline() via the build callback.
        #
        # Operate on a copy so self._preloop_emitted (read by PAP and per-unroll copies)
        # stays untouched.
        preloop_emitted = copy.deepcopy(self._preloop_emitted)

        # ── Instruction-level filler interleave (clustered preloop) ────────────
        # Single-DU only: rewrite the fast-path preloop into clusters with
        # dependency-aware distributed filler (LRA + initC MFMA/seed + windowed
        # SRD). The pass consumes writer._deferredPreloopLraModules and stashes
        # the full initC on self._canonicalInitCInstrs for the slow path, so the
        # legacy LRA re-injection below is skipped when it runs.
        _single_du = (max(self.config.numUnroll.values())
                      if self.config.numUnroll else 1) == 1
        filler_pass_ran = False
        if (_single_du and preloop_emitted[0] and preloop_emitted[0][0]):
            filler_pass_ran = self._interleave_preloop_filler(
                preloop_emitted[0][0], writer)

        if not kernel["NoTailLoop"]:
            em_list = preloop_emitted[0][0]
            init_idx = next((i for i, em in enumerate(em_list)
                             if getattr(em.source, 'label', None) == 'initC_overlap'), None)
            assert init_idx is not None, "preloop must contain the canonical initC op"
            next_id = max(em.moduleId for em in em_list) + 1

            if plsin:
                tailJump = writer.longBranchScc1(
                    endLabel, posNeg=1,
                    comment="K < DepthU: jump to tail loop (long)")
            else:
                tailJump = SCBranchSCC1(labelName=endLabel.getLabelName(),
                                        comment="K < DepthU: jump to tail loop")

            if not _mxf4:
                # Original layout: tail jump straight after initC, skip-GR label
                # immediately before it. No slow-path copy and no PreloopEnd join,
                # since nothing is deferred into the global-read shadow here.
                tailTest = [
                    SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0,
                              comment="K < DepthU? initC done, run tail only"),
                    tailJump,
                ]
                # The epilogue loads issue behind the prefetch GRs, on both the
                # fast and the skip-GR path, since both reach initC. The tail
                # jump follows, so the tail-only route has them too.
                epilogueHoist = (writer.emitEpilogueVectorHoist(kernel)
                                 if hasattr(writer, "emitEpilogueVectorHoist") else None)
                if epilogueHoist is not None:
                    tailTest.insert(0, epilogueHoist)
                    # The hoisted loads are younger than the prefetch, so a progressive first wait leaves them in flight.
                    for em in em_list:
                        if em.opType == 'wait_gr' and em.source.progressive:
                            em.source.trailingLoads = writer._epilogueHoist.numVmemLoads
                            # The instructions were built when the preloop was populated, before the hoist existed.
                            em.instructions = self._emitter.emit_wait_gr(em.source)
                em_list.insert(init_idx + 1, EmittedModule(
                    moduleId=next_id,
                    instructions=tailTest))
                next_id += 1
                if skipGRForTail:
                    em_list.insert(init_idx, EmittedModule(
                        moduleId=next_id,
                        instructions=[skipGRLabel]))
            elif skipGRForTail:
                # When the interleave pass ran it already distributed LRA into the
                # clustered gaps — do NOT re-inject it here (would double-emit).
                lra_instrs = ([] if filler_pass_ran
                              else (list(_lraDeferred) if _lraDeferred else []))

                # Fast-path: initC already at init_idx; append LRA offset after initC.
                if lra_instrs:
                    em_list.insert(init_idx + 1, EmittedModule(
                        moduleId=next_id,
                        instructions=lra_instrs,
                        before=None,
                        source=None))
                    next_id += 1

                # ── Change 1: move PreloopEnd after MT1 GRs, not after initC+LRA ──
                # The SBranch PreloopEnd and slow-path block are inserted just before
                # the first wait_gr op in the emitted list, so the MT1 GRs (which sit
                # between initC and WaitGR in build_preloop) remain in the fast-path
                # body.  This lets the MT1 GRs be interleaved with filler by the
                # clustered-preloop path (Change 2) and simplifies future reordering.
                #
                # Revised fast path:
                #   [MT0 GRs] → [initC] → [LRA] → [MT1 GRs] → SBranch PreloopEnd
                #                                             → [WaitGR, Sync, LR, ...]
                # Revised slow path:
                #   Label SkipPreloop → [initC copy] → [LRA copy] → Label PreloopEnd
                #                       → [guard fold] → tailJump
                #                                      → [WaitGR, Sync, LR, ...]
                wait_idx = next((i for i, em in enumerate(em_list)
                                 if em.opType == 'wait_gr'), len(em_list))

                # The tail-only route leaves from the slow path, so the state it reads
                # has to be built before it branches: the LR address VGPRs the tail's
                # LDS reads go through, and the PostLoopFusedStore flag the post-loop
                # dedup guard tests. The LR setup is copied onto the slow path below.
                # The fold carries labels and cannot be copied, so instead the split
                # closes ahead of it: PreloopEnd sits before the fold and the tail test
                # after it, letting the fast path branch in and the slow path fall
                # through. The fold stays in the global-read shadow either way, since
                # it is still ahead of wait_gr.
                fold_idx = next((i for i, em in enumerate(em_list)
                                 if em.instructions
                                 and getattr(em.instructions[0], 'name', None)
                                     == 'computePostLoopFusedStore'), None)
                split_idx = wait_idx if fold_idx is None else fold_idx

                # Insert SBranch PreloopEnd at the split (end of the fast path).
                em_list.insert(split_idx, EmittedModule(
                    moduleId=next_id,
                    instructions=[SBranch(labelName=preloopEndLabel.getLabelName(),
                                          comment="K >= DepthU: MT1 GRs issued, skip slow-path initC")]))
                next_id += 1
                slow_idx = split_idx + 1

                # Slow-path: SkipPreloop label + initC copy + LRA copy, then PreloopEnd.
                em_list.insert(slow_idx, EmittedModule(
                    moduleId=next_id,
                    instructions=[skipGRLabel]))
                next_id += 1
                slow_idx += 1

                # Copy the canonical initC for the slow path. When the interleave
                # pass ran it emptied the fast-path initC module (its content was
                # distributed into gaps) and stashed the full list here.
                slow_initc = getattr(self, '_canonicalInitCInstrs', None) \
                    if filler_pass_ran else None
                if slow_initc is None:
                    slow_initc = list(em_list[init_idx].instructions)
                em_list.insert(slow_idx, EmittedModule(
                    moduleId=next_id,
                    instructions=list(slow_initc)))
                next_id += 1
                slow_idx += 1

                # LRA is spliced next to the fast-path initC (or distributed into the
                # clusters by the filler pass), so the slow path needs its own copy.
                # Deep-copied because the fast-path modules are already placed.
                if _lraDeferred:
                    em_list.insert(slow_idx, EmittedModule(
                        moduleId=next_id,
                        instructions=copy.deepcopy(list(_lraDeferred)),
                        before=None,
                        source=None))
                    next_id += 1
                    slow_idx += 1

                # Paths converge here, ahead of the fold.
                em_list.insert(slow_idx, EmittedModule(
                    moduleId=next_id,
                    instructions=[preloopEndLabel]))
                next_id += 1

                # Tail-only test, after the fold and immediately before wait_gr. The
                # fast path reaches it too and falls through (LoopCounterL > 0).
                jump_idx = next((i for i, em in enumerate(em_list)
                                 if em.opType == 'wait_gr'), len(em_list))
                em_list.insert(jump_idx, EmittedModule(
                    moduleId=next_id,
                    instructions=[
                        SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0,
                                  comment="K < DepthU? setup done, run tail only"),
                        tailJump,
                    ]))
            else:
                # skipGRForTail=False (PGR=0): no split needed.
                em_list.insert(init_idx + 1, EmittedModule(
                    moduleId=next_id,
                    instructions=[
                        SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0,
                                  comment="K < DepthU? initC done, run tail only"),
                        tailJump,
                    ]))

        # NoTailLoop fallback: no split exists, so inject lraDeferred before wait_gr
        # in the flat preloop (the only path). skipGRForTail=False implies NoTailLoop=True
        # for any kernel where _lraDeferred is set (PGR=0 kernels never defer LRA).
        if _lraDeferred and not skipGRForTail and not filler_pass_ran:
            fl = preloop_emitted[0][0]
            drain_idx = next((i for i, em in enumerate(fl)
                              if em.opType == 'wait_gr'), len(fl))
            new_id = max((em.moduleId for em in fl), default=-1) + 1
            fl.insert(drain_idx, EmittedModule(
                moduleId=new_id,
                instructions=list(_lraDeferred),
                before=None,
                source=None))

        # A2AGemm: the PGR=2 batch-1 skip first switches to the next segment if there is one.
        if kernel["ProblemType"].get("FusedA2A") == "A2AGemm" and self.config.pgr == 2:
            em_list = preloop_emitted[0][0]
            skip_idx = next(i for i, em in enumerate(em_list)
                            if em.opType == 'skip' and em.source.value == 1)
            em_list.insert(skip_idx, EmittedModule(
                moduleId=max(em.moduleId for em in em_list) + 1,
                instructions=[writer.a2aPrefetchSegment(kernel, writer.tPA, writer.tPB, 1,
                                                        Label("SkipToNLL", ""))]))

        preloop = self._emitLoop(writer, kernel, "PRELOOP",
                                 preloop_emitted, schedule=False)
        self._preloopSchedule = preloop
        module.add(preloop)
        return module

    def _emitMainloopPhase(self, writer, kernel, plsin, isGfx1250, exitLabels):
        """Emit the unrolled main loop: one body copy per unroll, each with its exit.

        Copy ui exits to NGLL_C{ui} and the last copy falls through, so the caller
        owns exitLabels -- the NGLL/NLL blocks it emits afterwards are the targets.
        """
        from rocisa.code import Module, Label
        from rocisa.instruction import SSubU32, SCmpEQU32, SCBranchSCC0, SCBranchSCC1
        from rocisa.container import sgpr

        module = Module("Mainloop")
        uf = self.unroll_factor

        module.addComment0("MAINLOOP")
        loopBegin = Label("LoopBeginL", "", alignment=16)

        exitValue = self.config.pgr

        module.add(loopBegin)
        # Debug: emit `s_mov_b32 m0, LoopCounterL; s_ttracedata` at the start of
        # every mainloop iteration so SQTT / trace decoders can identify iterations
        # (adds 2 instructions per iter). Gated by the EmitMainloopTraceMarker global.
        emitTraceMarker = globalParameters.get("EmitMainloopTraceMarker", False)
        if emitTraceMarker:
            from rocisa.container import mgpr
            from rocisa.instruction import SMovB32 as _SMovB32
            from rocisa.instruction import STtraceData as _STtraceData
        bodies = []
        setups = []
        branches = []
        for ui in range(uf):
            bodies.append(self._emitLoop(writer, kernel, f"MAINLOOP_C{ui}",
                                         self._emitted_per_unroll[ui]))
            # dec + compare that produce the SCC the loop-control branch reads.
            setups.append([
                SSubU32(dst=sgpr("LoopCounterL"),
                        src0=sgpr("LoopCounterL"), src1=1,
                        comment=f"dec counterL (copy {ui})"),
                SCmpEQU32(src0=sgpr("LoopCounterL"), src1=exitValue,
                          comment=f"counterL == {exitValue}? (copy {ui} exit)"),
            ])
            if ui < uf - 1:
                if plsin:
                    branch = writer.longBranchScc1(
                        exitLabels[ui], posNeg=1,
                        comment=f"copy {ui} exit → NGLL_C{ui} (long)")
                else:
                    branch = SCBranchSCC1(
                        labelName=exitLabels[ui].getLabelName(),
                        comment=f"copy {ui} exit → NGLL_C{ui}")
            else:
                branch = SCBranchSCC0(
                    labelName=loopBegin.getLabelName(),
                    comment="restart mainloop")
            branches.append(branch)
        for ui in range(uf):
            if emitTraceMarker:
                # Mainloop iteration marker for SQTT / trace decoder: write
                # LoopCounterL into M0 then emit it via s_ttracedata. Decoder
                # only uses low 8 bits, so M0 wrap past 256 is fine.
                module.add(_SMovB32(dst=mgpr(0), src=sgpr("LoopCounterL"),
                                    comment="trace: M0 = LoopCounterL"))
                module.add(_STtraceData(comment="trace: emit M0 to SQTT"))
            _emitBodySetupBranch(
                module, bodies[ui], setups[ui], branches[ui], hoist=isGfx1250)
        return module

    def emitMainAndExitLoops(self, writer, kernel, tensorParametersA=None, tensorParametersB=None):
        """Emit preloop + mainloop + NGLL + NLL exit paths (no tail).

        Owns all control flow (labels, branches, counter management) for the
        main unrolled pipeline. For unroll_factor > 1, emits per-unroll copies
        with correct vgpr tiles. Each mainloop exit jumps to its corresponding
        NGLL→NLL pair. The tail loop is emitted separately by emitTailLoop()
        so the orchestrator (Subtile.Kernel.mainLoop) can wrap it with the
        runtime K%DU counter setup and skip branch.
        """
        from rocisa.code import Module, Label
        from rocisa.instruction import (SSubU32, SCmpEQU32, SCBranchSCC0,
                                        SCBranchSCC1, SBranch, SLongBranchPositive)
        from rocisa.container import sgpr

        # PostLoopStoreInNll bias/SAV bloats the FUSED NLL bodies so the exit-loop
        # branches that jump across them (to SkipToEnd / ExitC{ui}) overflow the
        # +-simm16 short-branch range. Emit those as 32-bit long branches, gated so
        # every other kernel keeps the original short branches (byte-identical).
        plsin = getattr(writer.states, "postLoopStoreInNll", False)

        assert self._emitter is not None, \
            "populate_instructions() must be called first"

        self._relaxedFences = []
        self._fusedExitArms = {}
        self._nextEpochScaleReads = []
        self._preloopSchedule = None
        self._mainLoopOrigins = {}
        self._entryScaleSpill = None

        module = Module("MainAndExitLoops")
        uf = self.unroll_factor
        # gfx1250 requires a loop-back/exit s_cbranch to be alone/first after an
        # MFMA, so hoist the per-copy dec+compare above the body's last MFMA.
        isGfx1250 = writer.states.archCaps.get("HasWmmaArbStallBit", False)

        def make_subtile_pap_module(skip_barrier=False):
            if (kernel.get("UseSubtileImpl")
                and kernel.get("PrefetchAcrossPersistent")
                and hasStaticAssignment(kernel)
                and hasattr(writer, "prefetchAcrossPersistentSubtile")):
                preloop_gr = Module("Subtile PAP first PRELOOP GR")
                for em in self._preloop_emitted[0][0]:
                    if em.opType != 'gr':
                        break
                    for inst in em.instructions:
                        preloop_gr.add(copy.deepcopy(inst))
                return writer.prefetchAcrossPersistentSubtile(
                    kernel, tensorParametersA, tensorParametersB, preloop_gr,
                    skipBarrier=skip_barrier)
            return None

        def inject_pap_after_nll_drain(emitted_3d):
            emitted_3d = copy.deepcopy(emitted_3d)

            def insert_after_drain(em_list):
                wait_gr = next((em for em in em_list if em.opType == 'wait_gr'), None)
                if wait_gr is None:
                    return False

                tail_id = wait_gr.moduleId
                sync = next((em for em in em_list
                             if em.opType == 'sync' and em.before == tail_id), None)
                if sync is not None:
                    tail_id = sync.moduleId

                pap_module = make_subtile_pap_module(skip_barrier=(sync is not None))
                if pap_module is None:
                    return False

                pap_id = max(em.moduleId for em in em_list) + 1
                consumers = [em for em in em_list if em.before == tail_id]
                em_list.append(EmittedModule(moduleId=pap_id,
                                             instructions=[pap_module],
                                             before=tail_id,
                                             source=None))
                # Place PAP between the final drain and the first NLL work that
                # was waiting on that drain. The existing before-link graph is a
                # chain, so this preserves scheduler ordering while moving PAP
                # past the vlcnt(0) that would otherwise drain it immediately.
                for consumer in consumers:
                    consumer.before = pap_id
                return True

            for partition_emitted in emitted_3d:
                for em_list in partition_emitted:
                    if insert_after_drain(em_list):
                        return emitted_3d

            return emitted_3d

        endLabel = Label("SkipToEnd", "")

        # PostLoopStoreInNll Phase 3: pick the FUSED arm's exit target. A fused
        # full-tile owner has already stored D and (when the bypass is safe) needs
        # none of endSummation's runtime work, so branch it STRAIGHT to the post-loop
        # store's SkipPostLoopStore join -- past endSummation AND the redundant dedup
        # guard. Matched by label name (getLabelName is name-derived); KernelWriter
        # emits the sole SkipPostLoopStore label after the post-loop store body. When
        # the bypass is unsafe (bias-gradient write / SuppressNoLoadLoop wait / GSU
        # AddressTD-Synchronizer loads) fall back to SkipToEnd so endSummation still
        # runs and the dedup guard skips only the redundant store. Non-plsin callers
        # pass None (byte-identical).
        plsinFusedExitLabel = endLabel
        if plsin and writer._plsinCanBypassEndSummation(kernel):
            plsinFusedExitLabel = Label("SkipPostLoopStore", "")

        module.add(self._emitPreloopPhase(writer, kernel, plsin, endLabel))

        exitLabels = [Label(f"ExitC{ui}", "") for ui in range(uf - 1)]
        mainloop = self._emitMainloopPhase(writer, kernel, plsin,
                                           isGfx1250, exitLabels)
        module.add(mainloop)
        firstExitItem = len(module.items())

        # ── NGLL + NLL exit paths ──
        hasNGLL = self.config.pgr >= 2
        a2aGemm = kernel["ProblemType"].get("FusedA2A") == "A2AGemm"
        if a2aGemm:
            assert uf == 1 and self.config.numPartitions == 1, \
                "A2AGemm segment switches need unroll_factor=1 and one partition"
            a2aNextSegment = writer.a2aNextSegment(kernel, tensorParametersA, tensorParametersB,
                                                   stepBack=self.config.pgr >= 1,
                                                   targetLabel=Label("LoopBeginL", ""))
        module.add(Label("SkipMainloop", ""))
        if hasNGLL and self.config.pgr != 3:
            module.add(Label("SkipToNGLL", ""))
            if a2aGemm:
                module.add(a2aNextSegment)

        # _per_unroll[i] has tiles for unroll_iter=i.
        # After mainloop C{ui}, data in LDS/vgprs corresponds to
        # unroll_iter = (ui + pgr) % uf for NLL, (ui + 1) % uf for NGLL.
        # NLLEarly (preloop skip) needs unroll_iter=0, i.e. _nll_per_unroll[0].
        # We place SkipToNLL before whichever NLL block uses index 0.
        pgr = self.config.pgr
        last = uf - 1

        # Fall-through from last mainloop copy
        nll_ft = (last + pgr) % uf
        # Give the staged drain the NGLL's load-free MFMAs as cover by replacing
        # both regions with one body that runs all four of the partition's
        # k-subiterations (build_tail_merged). Restricted to the fall-through:
        # when nll_ft == 0 a SkipToNLL label has to sit between the two regions
        # for the preloop-skip path to jump at, and one body swallows its target.
        nll_ft_3d = self._nll_per_unroll[nll_ft]
        # Must be the same predicate allocation used. Re-reading the env here is
        # how the two silently disagreed: registers were reserved for a merged
        # tail that was never emitted, so the kernel paid the VGPRs and kept the
        # split schedule.
        spanNgll = (hasNGLL and nll_ft != 0
                    and (self._span_ngll_merge_enabled()
                         or self._tail_own_peaks is not None)
                    and self._tail_merged_emitted is not None
                    )
        # unroll_iter for the fall-through NLL. The four-deep body covers both
        # DepthU itself, so it has no parity copies and was populated at 0.
        # Kept separate from nll_ft, which still has to decide where the
        # SkipToNLL label goes -- overwriting it would emit that label twice.
        nll_ft_ui = nll_ft
        tailPrelude = None
        tailPlain = None
        if spanNgll:
            # The four-deep body is the PLSIN arm's schedule and nothing else's.
            # A wave that fails the fused guard runs the baseline NGLL/NLL pair,
            # built here while nll_ft_3d still names it. Those bodies were
            # populated before the tail reallocated the tile registers, so they
            # still read the registers the mainloop's last iteration prefetched
            # into; the two arms alias that space but never both run.
            tailPlain = Module(f"NLL_C{last}_PlainSplit")
            tailPlain.addComment0(f"NGLL_C{last} (non-PLSIN arm)")
            tailPlain.add(self._emitLoop(writer, kernel, f"NGLL_C{last}",
                                         self._ngll_per_unroll[(last + 1) % uf]))
            tailPlain.addComment0(f"NLL_C{last} (non-PLSIN arm)")
            tailPlain.add(self._emitLoop(writer, kernel, f"NLL_C{last}",
                                         inject_pap_after_nll_drain(nll_ft_3d)))
            nll_ft_ui = 0
            nll_ft_3d = self._tail_merged_emitted
        if hasNGLL and not spanNgll:
            if pgr == 3:
                module.add(self._emitPgr3NgllBodies(writer, kernel, last))
            else:
                module.addComment0(f"NGLL_C{last}")
                module.add(self._emitNgllMaybeFused(writer, kernel, f"NGLL_C{last}",
                                          self._ngll_per_unroll[(last + 1) % uf]))
        if nll_ft == 0:
            module.add(Label("SkipToNLL", ""))
            if a2aGemm and not hasNGLL:
                module.add(a2aNextSegment)
        if spanNgll:
            tailPrelude = self._buildFourDeepTailEntry(writer, kernel, nll_ft_3d)
        module.addComment0(f"NLL_C{last}")
        module.add(self._emitNllMaybeFused(writer, kernel, f"NLL_C{last}",
                                  inject_pap_after_nll_drain(nll_ft_3d),
                                  fusedExitLabel=(plsinFusedExitLabel if plsin else None),
                                  unroll_iter=nll_ft_ui,
                                  storeCfg=(self._tail_merged_scheduler.config
                                            if self._tail_own_peaks is not None
                                            else None),
                                  fusedPrelude=tailPrelude,
                                  plainOverride=tailPlain))
        module.add(self._emit_pgr2_tail_lw_align(kernel))
        if plsin:
            with writer.allocTmpSgpr(3, tag="nllLastExit_longBranch") as tmpSgprInfo:
                module.add(SLongBranchPositive(endLabel, tmpSgprInfo,
                           comment="skip other exit paths (long)"))
        else:
            module.add(SBranch(labelName=endLabel.getLabelName(),
                               comment="skip other exit paths"))

        for ui in range(uf - 1):
            nll_idx = (ui + pgr) % uf
            module.add(exitLabels[ui])
            if hasNGLL and pgr == 3:
                module.add(self._emitPgr3NgllBodies(writer, kernel, ui))
            elif hasNGLL:
                module.addComment0(f"NGLL_C{ui}")
                module.add(self._emitNgllMaybeFused(writer, kernel, f"NGLL_C{ui}",
                                          self._ngll_per_unroll[(ui + 1) % uf]))
            if nll_idx == 0:
                module.add(Label("SkipToNLL", ""))
            module.addComment0(f"NLL_C{ui}")
            module.add(self._emitNllMaybeFused(writer, kernel, f"NLL_C{ui}",
                                      inject_pap_after_nll_drain(self._nll_per_unroll[nll_idx]),
                                      fusedExitLabel=(plsinFusedExitLabel if plsin else None),
                                      unroll_iter=nll_idx))
            module.add(self._emit_pgr2_tail_lw_align(kernel))
            if ui < uf - 2:
                if plsin:
                    with writer.allocTmpSgpr(3, tag="nllExit_longBranch") as tmpSgprInfo:
                        module.add(SLongBranchPositive(endLabel, tmpSgprInfo,
                                   comment="skip other exit paths (long)"))
                else:
                    module.add(SBranch(labelName=endLabel.getLabelName(),
                                       comment="skip other exit paths"))

        module.add(endLabel)
        if self.halfDisjoint:
            from .SchedulePasses import dropRelaxedFencesThatRetireNothing
            dropRelaxedFencesThatRetireNothing(
                self._mainLoopBodies(mainloop), self._relaxedFences)
        self._relaxedFences = []
        self._dropExitDominatedLgkmWaits(module)
        self._dropRedundantExitSyncs(writer, kernel, module, firstExitItem)
        self._checkPreloopDeferredMt0(module, mainloop)
        self._holdScaleFixesInFinalOrder(writer, (mainloop, module))
        self._checkScalePrefetchPaths(writer, module)
        if self.config.dtvTensors:
            self._resolveAndCheckDtvWaits(module)
        from .ScheduleChecks import (
            checkBarriersFollowLocalReadDrain, checkLocalReadsRetireBeforeMfmas,
            checkMainLoopLdsOverwrites, checkMainLoopLdsReads)
        bodies = [(body.name, body) for body in self._mainLoopBodies(mainloop)]
        exitPaths = self._exitPaths(bodies, module) + self._fusedExitPaths(bodies)
        if self.halfDisjoint:
            # A pass that rebuilt the tagged instructions would leave both
            # checks with nothing to look at, so an empty check is an error.
            if not checkMainLoopLdsOverwrites(bodies, self._mainLoopOrigins):
                raise RuntimeError(
                    "the main-loop LDS overwrite check found no tagged load")
            if not checkMainLoopLdsReads(bodies, self._mainLoopOrigins):
                raise RuntimeError(
                    "the main-loop LDS read check found no tagged read")
            for path in exitPaths:
                checkMainLoopLdsReads(path, self._mainLoopOrigins, repeats=1)
            # remove_unnecessary_wait_lr_sync drops an opener's drain on the
            # strength of where the opener is placed; this holds the placement
            # to it for every tensor, scales included.
            if not checkBarriersFollowLocalReadDrain(bodies):
                raise RuntimeError(
                    "the main-loop barrier check found no s_barrier")
        # Every subtile kernel, half-disjoint or not: the loop, and each exit
        # that runs an NGLL and an NLL (_exitPaths).
        if bodies and not checkLocalReadsRetireBeforeMfmas(bodies * 2):
            raise RuntimeError("the main-loop MFMA operand check found no MFMA")
        for path in exitPaths:
            checkLocalReadsRetireBeforeMfmas(path)
        self._mainLoopOrigins = {}
        self._fusedExitArms = {}

        return module

    def _dtvRegions(self, module):
        """{region name: [region modules]} of module, not descending into a region."""
        from .InstructionPredicates import _isCodeModule
        found = {}

        def walk(container):
            for item in container.items():
                if not _isCodeModule(item):
                    continue
                name = getattr(item, "name", "")
                if name in self._regionLabels:
                    found.setdefault(name, []).append(item)
                else:
                    walk(item)

        walk(module)
        return found

    def _dtvBodies(self, module):
        """{region name: region module} for the regions the direct-to-VGPR waits are resolved in.

        A region that is not one of them must carry no tagged wait, and each
        resolved one must have been emitted once: a duplicated arm would run
        code this resolver and its checks have not seen.  The fused-store arms
        are rebuilt by the init and store weaves, so they are not found by name:
        they come from _fusedExitArms, the NLL arm as its loop and its store in
        run order.
        """
        from .ScheduleChecks import _BodySequence
        from .SubtileVmcntWait import isDtvWait, isRegionBody, flattenBody
        bodies = {label: _BodySequence(label, modules) for label, modules in self._fusedExitArms.items()}
        for name, regions in self._dtvRegions(module).items():
            if not isRegionBody(name):
                if any(isDtvWait(inst) for region in regions for inst in flattenBody(region)):
                    raise RuntimeError(f"{name}: a direct-to-vgpr A wait in a region with no wait resolver")
                continue
            if len(regions) != 1:
                raise RuntimeError(f"{name}: emitted {len(regions)} times, the direct-to-vgpr waits expect one")
            bodies[name] = regions[0]
        missing = [name for name in self._dtvRequiredRegions() if name not in bodies]
        if missing:
            raise RuntimeError(f"direct-to-vgpr waits expect the regions {missing}, which were not emitted")
        return bodies

    def _dtvRequiredRegions(self):
        from .SubtileVmcntWait import fusedArmName, loadFreeStages
        stages = loadFreeStages(self.config.pgr)
        kinds = ("MAINLOOP", *stages)
        required = ["PRELOOP"] + [f"{kind}_C{c}" for kind in kinds for c in range(self.unroll_factor)]
        if not self._fusedExitArms:
            return required
        # PostLoopStoreInNll puts a fused arm next to the plain one of every exit copy's NLL and NGLL.
        return required + [fusedArmName(stage, c) for stage in ("NGLL", "NLL") if stage in stages
                           for c in range(self.unroll_factor)]

    def _dtvPaths(self, bodies):
        """Run-ordered (name, module) paths through the regions of a direct-to-VGPR kernel.

        Unlike _exitPaths this also covers PGR 1, where an exit runs no NGLL,
        and the paths that leave the preloop.  The loop is walked twice so its
        back edge counts.  bodies also holds the preloop segments a skip enters
        through (SubtileVmcntWait.preloopSkipSegments), which stop at the branch.
        A preloop with a branch over loads is one path per way past it, expanded by the caller.
        """
        from .SubtileVmcntWait import fusedArmName, loadFreeStages, preloopEntry
        uf, pgr = self.unroll_factor, self.config.pgr
        stages = loadFreeStages(pgr)
        mains = [f"MAINLOOP_C{c}" for c in range(uf)]

        def named(*names):
            return [(name, bodies[name]) for name in names]

        def exitChains(c):
            """The stages an exit from copy c runs, as the plain arms and, if there is one, the fused arms."""
            chains = [[f"{stage}_C{c}" for stage in stages]]
            if fusedArmName("NLL", c) in bodies:
                # The two guards are the same loop-invariant test, so a wave runs the fused arm of the NGLL
                # and of the NLL or neither; the mixed pairs the resolver allows never run.
                chains.append([fusedArmName(stage, c) if stage in ("NGLL", "NLL") else f"{stage}_C{c}"
                               for stage in stages])
            return chains

        paths = [named("PRELOOP", *mains, *mains)]
        for c in range(uf):
            for exits in exitChains(c):
                paths.append(named(*mains, *mains, *mains[:c + 1], *exits))
                paths.append(named("PRELOOP", *mains[:c + 1], *exits))
                # A skip to the j-th stage behind an exit enters the copies whose j-th stage is at unroll index 0.
                for j, stage in enumerate(stages, start=1):
                    if (c + j) % uf == 0:
                        paths.append(named(preloopEntry(pgr, stage), *exits[j - 1:]))
        return paths

    def _resolveAndCheckDtvWaits(self, module):
        """Count the A waits on the final stream, then hold the stream to them.

        The counts come from SubtileVmcntWait; the checks simulate the counter
        on their own and share none of its counting.
        """
        from .SubtileVmcntWait import (
            assignExactDtvWaits, bodyPredecessors, collectBranchTargets, flattenBody, loadSkippingRuns,
            preloopSkipSegments, preloopTailSegment, truncateAfterBranch)
        from .ScheduleChecks import (
            _BodySequence, checkDirectToVgprKeepsLiveA, checkDirectToVgprLoadsRetireBeforeUse,
            checkDirectToVgprReuseGap)
        regions = self._dtvBodies(module)
        flat = {name: flattenBody(region) for name, region in regions.items()}
        segments = {name: truncateAfterBranch(flat["PRELOOP"], label)
                    for name, label in preloopSkipSegments(self.config.pgr).items()}
        aRegisters = frozenset(index for tile in self.vgprTilesA for index in tile.regList.indices)
        assignExactDtvWaits({**flat, **segments},
                            bodyPredecessors(self.unroll_factor, self.config.pgr, fused=bool(self._fusedExitArms)),
                            aRegisters, resolved=flat.keys(), branchTargets=collectBranchTargets(flattenBody(module)))
        paths = self._dtvPaths({**regions, **{name: _BodySequence(name, body)
                                              for name, body in segments.items()}})
        # A branch over a load of the preloop (the hoisted run-time bias type) is a way the checks must hold on.
        preloops = {"PRELOOP": flat["PRELOOP"], **segments}
        paths = [variant for path in paths for variant in self._dtvPreloopRuns(path, preloops)]
        for path in paths:
            if not checkDirectToVgprLoadsRetireBeforeUse(path, aRegisters):
                raise RuntimeError("the direct-to-vgpr retire check found no A MFMA")
            if not checkDirectToVgprReuseGap(path, aRegisters, DTV_MIN_MFMA_GAP):
                raise RuntimeError("the direct-to-vgpr reuse-gap check found no A load")
            if not checkDirectToVgprKeepsLiveA(path, aRegisters):
                raise RuntimeError("the direct-to-vgpr live-register check found no A MFMA")
        self._checkDtvLdsReads(regions, paths)
        # The tail is emitted later and runs behind every NLL, and behind the preloop when K < DepthU.
        self._dtvMainARegisters = aRegisters
        self._dtvTailEntryPaths = []
        if self._kernel["NoTailLoop"]:
            return
        # The fused arm is no-tail (its guard tests SizesSum % DepthU == 0), so only the plain NLL enters the tail.
        self._dtvTailEntryPaths = [path for path in paths if re.fullmatch(r"NLL_C\d+", path[-1][0])]
        tail = preloopTailSegment(flat["PRELOOP"])
        self._dtvTailEntryPaths += [[("PRELOOP@TAIL", _BodySequence("PRELOOP@TAIL", run))]
                                    for run in loadSkippingRuns(tail)]

    @staticmethod
    def _dtvPreloopRuns(path, preloops):
        """path, once per way past the load-skipping branches of the preloop it starts with."""
        from .ScheduleChecks import _BodySequence
        from .SubtileVmcntWait import loadSkippingRuns
        name = path[0][0]
        runs = loadSkippingRuns(preloops[name]) if name in preloops else []
        if len(runs) <= 1:
            return [path]
        return [[(name, _BodySequence(name, run))] + path[1:] for run in runs]

    def _checkDtvLdsReads(self, regions, paths):
        """B and the scales share vmcnt with the A loads, so their waits have to count them."""
        from .ScheduleChecks import checkMainLoopLdsReads
        from ...KernelWriterModules import subtileNeedsBarrier
        needsBarrier = subtileNeedsBarrier(self._kernel)
        mains = [(f"MAINLOOP_C{c}", regions[f"MAINLOOP_C{c}"]) for c in range(self.unroll_factor)]
        if not checkMainLoopLdsReads(mains, self._mainLoopOrigins, needsBarrier=needsBarrier):
            raise RuntimeError("the main-loop LDS read check found no tagged read")
        for path in paths:
            if not path[0][0].startswith("PRELOOP"):
                checkMainLoopLdsReads(path, self._mainLoopOrigins, repeats=1, needsBarrier=needsBarrier)

    @staticmethod
    def _isExitBody(label) -> bool:
        """NGLLFirst_C<n>, NGLL_C<n> and NLL_C<n>: the bodies an exit from C<n> runs."""
        for prefix in ("NGLLFirst_C", "NGLL_C", "NLL_C"):
            if label.startswith(prefix) and label[len(prefix):].isdigit():
                return True
        return False

    def _exitPaths(self, bodies, module):
        """The body sequences that leave the loop: two iterations, the next
        one up to C<n>, then NGLL_C<n> and NLL_C<n>.

        A path is given only when each of its exit bodies was emitted once,
        as a plain region. The fused-store arms are _fusedExitPaths; the
        merged four-deep tail is not modelled, and a kernel with no NGLL
        (PGR below 2) has no path here.
        """
        from .InstructionPredicates import _isCodeModule
        found = {}

        def walk(container):
            for item in container.items():
                if not _isCodeModule(item):
                    continue
                name = getattr(item, "name", "")
                if name in self._regionLabels and self._isExitBody(name):
                    found.setdefault(name, []).append(item)
                else:
                    walk(item)

        walk(module)
        paths = []
        for n in range(len(bodies)):
            exits = [found.get(f"{kind}_C{n}", []) for kind in ("NGLL", "NLL")]
            if all(len(regions) == 1 for regions in exits):
                paths.append(bodies * 2 + bodies[:n + 1]
                             + [(regions[0].name, regions[0]) for regions in exits])
        return paths

    def _fusedExitPaths(self, bodies):
        """_exitPaths through the fused-store arms: NGLL_C<n>_INIT, then
        NLL_C<n>_FUSED and the store behind it. The store runs the MFMAs
        the arm moved out of its loop."""
        from .ScheduleChecks import _BodySequence
        paths = []
        for n in range(len(bodies)):
            arms = [self._fusedExitArms.get(label)
                    for label in (f"NGLL_C{n}_INIT", f"NLL_C{n}_FUSED")]
            if all(arms):
                # One entry per arm: the store is part of the NLL arm's body,
                # not the body after it. The arm's modules stay where the
                # kernel has them.
                entries = [
                    (label, _BodySequence(label, modules))
                    for label, modules in zip((f"NGLL_C{n}_INIT", f"NLL_C{n}_FUSED"), arms)]
                paths.append(bodies * 2 + bodies[:n + 1] + entries)
        return paths

    def _mainLoopBodies(self, mainloop):
        """The MAINLOOP_C* region modules of mainloop, in emit order."""
        from .InstructionPredicates import _isCodeModule
        bodies = []

        def walk(container):
            for item in container.items():
                if not _isCodeModule(item):
                    continue
                if (getattr(item, "name", "").startswith("MAINLOOP_C")
                        and item.name in self._regionLabels):
                    bodies.append(item)
                else:
                    walk(item)

        walk(mainloop)
        return bodies

    def _dropExitDominatedLgkmWaits(self, module):
        """Run dropDominatedLgkmWaits on every exit and tail region of module.

        The main-loop bodies run it in _emitLoop. Each region starts with
        nothing proven, so a wait right after a region's entry label stays.
        """
        from .InstructionPredicates import _isCodeModule
        from .SchedulePasses import dropDominatedLgkmWaits
        if not self.halfDisjoint:
            return

        def walk(container):
            for item in container.items():
                if not _isCodeModule(item):
                    continue
                name = getattr(item, "name", None)
                if name in self._regionLabels:
                    if not name.startswith(("MAINLOOP", "PRELOOP")):
                        dropDominatedLgkmWaits(item)
                else:
                    walk(item)

        walk(module)

    def _dropRedundantExitSyncs(self, writer, kernel, module, firstExitItem):
        """Run dropRedundantExitSyncs on the exits that follow the main loop.

        The preloop's skip to NLL carries its drained state into NLL only when
        build_preloop vouched for it and the skip is a short branch. The PAP
        preloop leaves the previous tile's prefetch in flight, so it never does.
        """
        from rocisa.code import Label
        from .SchedulePasses import dropRedundantExitSyncs
        if not self.halfDisjoint:
            return
        papPreloop = (kernel.get("UseSubtileImpl")
                      and kernel.get("PrefetchAcrossPersistent")
                      and hasStaticAssignment(kernel))
        drained = set()
        if (self._preloopNllSkipDrained and not papPreloop
                and not getattr(writer.states, "postLoopStoreInNll", False)):
            drained.add(Label("SkipToNLL", "").getLabelName())
        dropRedundantExitSyncs(module, firstExitItem, drained)

    def _checkPreloopDeferredMt0(self, module, mainloop):
        """Make the preloop's MT1 arm drain MT0 unless both bodies it enters do.

        The MT1 arm leaves part of MT0 in flight, older than every MT1 load.
        MAINLOOP_C0 and the code behind SkipToNGLL must reach a wait that
        leaves at most the MT1 loads outstanding, then a barrier, before their
        first LDS read. Only a leading repeat of a read the preloop made behind
        its barrier may come first. Otherwise the arm's wait goes back to the MT1
        count.
        """
        if not self._preloopDefersMt0:
            return
        from rocisa.code import Label
        from .ScheduleChecks import loadsAfterBranch, readsAfterBarrier, readsBehindVmemWait
        mt1, wait = loadsAfterBranch(self._preloopSchedule,
                                     Label("SubtilePreloopNoMT1", "").getLabelName())
        landed = readsAfterBarrier(self._preloopSchedule,
                                   Label("SubtilePreloopWaitDone", "").getLabelName())
        entries = [list(self._mainLoopBodies(mainloop)[0].flatitems())]
        items = list(module.flatitems())
        ngll = Label("SkipToNGLL", "").getLabelName()
        at = next((i for i, inst in enumerate(items)
                   if isinstance(inst, Label) and inst.getLabelName() == ngll), None)
        if at is not None:
            entries.append(items[at + 1:])
        if not all(readsBehindVmemWait(entry, mt1, landed) for entry in entries):
            wait.vlcnt = mt1
            wait.comment = f"Wait GR: MT0 landed, {mt1} MT1 loads in flight"
            self._preloopDefersMt0 = False

    def emitTailLoop(self, writer, kernel):
        """Emit the tail loop body only (no counter setup, no skip branch).

        Returns an empty Module when NoTailLoop is set. The caller is
        responsible for emitting calculateLoopNumIter(-1) before this and
        closeLoop(emitEndLabelOnly=True) after, mirroring the legacy
        KernelWriter pattern.
        """
        assert self._emitter is not None, \
            "populate_instructions() must be called first"

        module = Module("TailLoop")

        if kernel["NoTailLoop"]:
            return module

        module.addComment0("TAILLOOP")
        # Swap to the flat tail vgpr tile layout. Frees the mainloop's
        # per-partition tiles back to the pool and reallocates a flat set
        # sized by _compute_flat_tail_tile_state (already invoked by
        # build_tailloop_pgr0; peaks stashed on self._flat_tail_peaks).
        self._realloc_tail_tiles_flat(writer, self._flat_tail_peaks)
        # init must run before populate so each MaskKOp in the body can read
        # the mask vgprs (kReg, vDiff, …) that init allocates.
        for inst in self._emitter.emit_mask_k_init():
            module.add(inst)
        self._emitter.populate(self._tailloop_emitted, unroll_iter=0)
        module.add(self._emitLoop(writer, kernel, "TAILLOOP",
                                  self._tailloop_emitted,
                                  schedule=False))
        for inst in self._emitter.emit_mask_k_done():
            module.add(inst)
        self._dropExitDominatedLgkmWaits(module)
        self._holdScaleFixesInFinalOrder(writer, (module,))
        if self.config.dtvTensors:
            self._checkDtvTail(module)
        return module

    def _checkDtvTail(self, tailModule):
        """Hold the tail's A loads to the main loop's checks on every path that runs into it.

        The tail drains with an untagged vmcnt(0), so no wait is resolved for it and
        a tagged one would be left uncounted.
        """
        from .SubtileVmcntWait import flattenBody, isDtvWait
        from .ScheduleChecks import (
            checkDirectToVgprLoadsRetireBeforeUse, checkDirectToVgprReuseGap)
        if any(isDtvWait(inst) for inst in flattenBody(tailModule)):
            raise RuntimeError("TAILLOOP: a direct-to-vgpr A wait in a region with no wait resolver")
        aRegisters = self._dtvMainARegisters | frozenset(
            index for tile in self.vgprTilesA for index in tile.regList.indices)
        tail = [("TAILLOOP", tailModule)]
        # A path's count includes the main loop's A MFMAs and loads, so the tail alone is counted too.
        if not checkDirectToVgprLoadsRetireBeforeUse(tail, aRegisters):
            raise RuntimeError("the direct-to-vgpr tail retire check found no A MFMA")
        if not checkDirectToVgprReuseGap(tail, aRegisters, DTV_MIN_MFMA_GAP):
            raise RuntimeError("the direct-to-vgpr tail reuse-gap check found no A load")
        for entry in self._dtvTailEntryPaths:
            checkDirectToVgprLoadsRetireBeforeUse(entry + tail, aRegisters)
            try:
                checkDirectToVgprReuseGap(entry + tail, aRegisters, DTV_MIN_MFMA_GAP)
            except RuntimeError as gap:
                # The tail reuses the main loop's registers, so a gap that is too small drops the kernel.
                raise UnschedulableKernelError(f"direct-to-vgpr tail: {gap}") from gap

    # ── VGPR tile allocation ──────────────────────────────

    def getNumVgpr(self, tileInfoA, tileInfoB,
                        scaleTileInfoA=None, scaleTileInfoB=None) -> int:
        """Return the total number of VGPRs needed across all tensors (A, B, SA, SB)
        without performing any allocation.

        Returns max(mainloop_peak, flat_tail_peak) — the two layouts don't
        coexist (the tail frees and reallocates at entry), so the kernel
        budget is the larger of them.

        Must be called after scheduling is complete.
        """
        assert hasattr(self, 'tile_peaks'), "call build() first"

        cfg = self.config

        def _tile_vgpr_count(tileInfo, lrGran):
            return int(math.ceil(tileInfo.mmaTileRegCount * lrGran.k * lrGran.mn))

        def _total_for(peaks):
            t = peaks.get('A', 0) * _tile_vgpr_count(tileInfoA, cfg.lrA) \
              + peaks.get('B', 0) * _tile_vgpr_count(tileInfoB, cfg.lrB)
            if cfg.hasScale and scaleTileInfoA and scaleTileInfoB:
                t += peaks.get('SA', 0) * _tile_vgpr_count(scaleTileInfoA, cfg.lrSA) \
                   + peaks.get('SB', 0) * _tile_vgpr_count(scaleTileInfoB, cfg.lrSB)
            return t

        mainloop_total = _total_for(self.tile_peaks)
        _, flat_peaks = self._compute_flat_tail_tile_state()
        tail_total = _total_for(flat_peaks)
        if cfg.dtvTensors and cfg.hasTailLoop:
            # The tail keeps the main loop's A tiles allocated and adds the own windows' (_realloc_tail_tiles_flat).
            tail_total += (self.tile_peaks.get('A', 0) + self._tailOwnTileCount()) \
                * _tile_vgpr_count(tileInfoA, cfg.lrA)
        totals = [mainloop_total, tail_total]
        if cfg.dtvTensors and cfg.hasTailLoop:
            # The own tiles are taken at tail entry, before the main loop's other tiles are freed.
            totals.append(mainloop_total + self._tailOwnTileCount() * _tile_vgpr_count(tileInfoA, cfg.lrA))
        if cfg.tailOwnTiles:
            # The four-deep tail reallocates at entry like the tail loop does,
            # so it is another body in the max rather than a term added to the
            # mainloop's peaks.
            if self._tail_own_peaks is None:
                self.build_tail_merged()
            if self._tail_own_peaks is not None:
                totals.append(_total_for(self._tail_own_peaks))
        return max(totals)

    def allocVgprTiles(self, writer, tileInfoA, tileInfoB,
                       scaleTileInfoA=None, scaleTileInfoB=None):
        """Allocate physical VGPR tiles based on assign_vgpr_tiles() peaks.

        Each vgprTile holds one LR granularity worth of data:
          size = ceil(mmaTileRegCount * lrGranularity.k * lrGranularity.mn)

        Ex: 4 VGPRs for A/B for 1 MFMATile, and 1 VGPR for a 2x2 MFMA tile for SA/SB if hasScale.

        Produces per-tensor lists indexed by vgprTileId:
          vgprTilesA/B:   List[RegisterTileInfo]
          vgprTilesSA/SB: List[RegisterTileInfo]
        """
        assert hasattr(self, 'tile_peaks'), "call build() first"

        cfg = self.config

        def _tile_vgpr_count(tileInfo, lrGran):
            return int(math.ceil(tileInfo.mmaTileRegCount * lrGran.k * lrGran.mn))

        def _alloc_tiles(count, numRegs):
            return [_checkout_tile(writer.vgprPool, numRegs, "allocVgprTiles_vstart")
                    for _ in range(count)]

        self.vgprTilesA = _alloc_tiles(self.tile_peaks.get('A', 0),
                                       _tile_vgpr_count(tileInfoA, cfg.lrA))
        self.vgprTilesB = _alloc_tiles(self.tile_peaks.get('B', 0),
                                       _tile_vgpr_count(tileInfoB, cfg.lrB))

        if cfg.hasScale and scaleTileInfoA and scaleTileInfoB:
            self.vgprTilesSA = _alloc_tiles(self.tile_peaks.get('SA', 0),
                                            _tile_vgpr_count(scaleTileInfoA, cfg.lrSA))
            self.vgprTilesSB = _alloc_tiles(self.tile_peaks.get('SB', 0),
                                            _tile_vgpr_count(scaleTileInfoB, cfg.lrSB))
        else:
            self.vgprTilesSA = []
            self.vgprTilesSB = []

        # Stash tile-info so _realloc_tail_tiles_flat can reallocate the
        # tail's flat tile set without the caller plumbing them in again.
        self._alloc_tile_info = {
            'tileInfoA': tileInfoA, 'tileInfoB': tileInfoB,
            'scaleTileInfoA': scaleTileInfoA, 'scaleTileInfoB': scaleTileInfoB}

    def deallocVgprTiles(self, writer):
        """Deallocate VGPR tiles allocated by allocVgprTiles.

        Skips tile ids in self._tail_freed_tile_ids — those were already
        returned to the pool by _release_unused_tail_tiles.
        """
        def _dealloc_tiles(tiles, freed):
            for tid, tile in enumerate(tiles):
                if tid in freed:
                    continue
                _checkin_tile(tile)

        _dealloc_tiles(self.vgprTilesA,  self._tail_freed_tile_ids['A'])
        _dealloc_tiles(self.vgprTilesB,  self._tail_freed_tile_ids['B'])
        _dealloc_tiles(self.vgprTilesSA, self._tail_freed_tile_ids['SA'])
        _dealloc_tiles(self.vgprTilesSB, self._tail_freed_tile_ids['SB'])
        self.vgprTilesA = []
        self.vgprTilesB = []
        self.vgprTilesSA = []
        self.vgprTilesSB = []
        self._tail_freed_tile_ids = {'A': set(), 'B': set(),
                                     'SA': set(), 'SB': set()}

    def _compute_tail_tile_state(self):
        """Single source of truth for tail-loop tile usage.

        Returns (tile_maps, unused) where
          - tile_maps[pi] = self._partitions[pi][0].mfma.vgpr_tile_maps,
            reused by build_tailloop_pgr0 to wire LR/MFMA/MaskK ops.
          - unused[tensor] = {tid} for tile slots the tail loop never
            references (the PGR>=1 prefetch half). Consumed by
            _release_unused_tail_tiles to reclaim their vgprs.

        """
        tile_maps = [self._partitions[pi][0].mfma.vgpr_tile_maps
                     for pi in range(self.config.numPartitions)]
        used = {t: set() for t in ('A', 'B', 'SA', 'SB')}
        for pi_map in tile_maps:
            for tensor in used:
                m = pi_map.get(tensor, [{}])[0]   # unroll_iter=0 only
                used[tensor].update(m.values())
        tiles_by_tensor = {'A':  self.vgprTilesA, 'B':  self.vgprTilesB,
                           'SA': self.vgprTilesSA, 'SB': self.vgprTilesSB}
        unused = {
            tensor: {tid for tid in range(len(tile_list))
                     if tid not in used[tensor]}
            for tensor, tile_list in tiles_by_tensor.items()
        }
        return tile_maps, unused

    def _compute_flat_tail_tile_state(self):
        """Tile-id remap for a non-partitioned ("flat") tail loop.

        The mainloop's tile_peaks are per-partition (each pi reuses the same
        vgprs across its subIterKs). A flat tail loop holds every partition's
        tiles live at once and needs one vgpr range per unique (tensor,
        partition_group). This method assigns each such group a fresh flat
        tile id in 0..flat_peaks[T)-1.

        Returns (tile_maps, peaks) where
          - tile_maps[pi][tensor] = [{group_key: flat_tile_id}] (single-entry
            list mirroring the mainloop's per-unroll_iter shape; tail always
            uses unroll_iter=0).
          - peaks[tensor] = count of distinct flat tile ids for tensor.
        """
        cfg = self.config
        numP = cfg.numPartitions
        lr_grans = {'A': cfg.lrA, 'B': cfg.lrB}
        if cfg.hasScale:
            lr_grans['SA'] = cfg.lrSA
            lr_grans['SB'] = cfg.lrSB

        part_ranges = [self._partition_tile_range(pi) for pi in range(numP)]
        # group_id[(tensor, group_key)] = flat tile id
        group_id: dict = {t: {} for t in lr_grans}
        # tile_maps[pi][tensor] = [{group_key: flat_tile_id}]
        tile_maps: list = [{} for _ in range(numP)]
        for pi in range(numP):
            for tensor, gran in lr_grans.items():
                side = TENSOR_SIDE[tensor]
                start, end = part_ranges[pi][side]
                groups = sorted({self._reg_tile(tensor, t) for t in range(start, end)})
                m = {}
                for g in groups:
                    if g not in group_id[tensor]:
                        group_id[tensor][g] = len(group_id[tensor])
                    m[g] = group_id[tensor][g]
                tile_maps[pi][tensor] = [m]
        peaks = {t: len(group_id[t]) for t in lr_grans}
        for tensor in cfg.dtvTensors:
            # The tail reuses the main loop's tiles of the tensor (see _tail_window_tile_map).
            peaks[tensor] = 0
        return tile_maps, peaks

    def _tail_window_tile_map(self, tensor: str, flat_map: dict, window: int) -> dict:
        """The tile map of K window `window` of a direct-to-VGPR tensor in the tail.

        The tail loads the window into the main loop's tiles of DepthU 0, which are not
        reallocated, unless the window owns tiles (_tailWindowOwnsTiles): a window of its own
        costs a register set more.  flat_map names the groups of the tensor the partition holds.
        """
        operand = self._dtv_operand_tiles[(tensor, 0, window)]
        if self.config.dtvRing:
            own = self._tail_own_tile_ids()
            return {group: own.get((window, group), operand[group]) for group in flat_map}
        if not self._tailWindowOwnsTiles(window):
            return {group: operand[group] for group in flat_map}
        stride = self._dtvTilesPerSet[tensor]
        first = self.tile_peaks[tensor] + self._tailOwnWindowIndex(window) * stride
        return {group: first + operand[group] % stride for group in flat_map}

    def _tailWindows(self) -> int:
        """K windows the tail loads and runs: the last one never holds valid K (a swizzled K is a whole window)."""
        return self.config.numSubIterK - 1

    def _tailWindowOwnsTiles(self, window: int) -> bool:
        """Whether the tail's load of a window must go to registers no main-loop body reads.

        The tail runs behind every exit of the main loop, and an exit can end on the body whose
        DepthU holds the window's main-loop set, which that body reads window by window.  The load
        then follows the set's last read by the MFMAs of the windows after it, and fewer than
        DTV_MIN_MFMA_GAP of them breaks the guard (_checkDtvTail).
        """
        cfg = self.config
        if cfg.dtvRing:
            return any(w == window for w, _tile in self._tail_own_tile_ids())
        mfmasAfterLastRead = (cfg.numSubIterK - 1 - window) * cfg.numMFMATilesM * cfg.numMFMATilesN
        return bool(cfg.dtvTensors) and mfmasAfterLastRead < DTV_MIN_MFMA_GAP

    def _tail_tile_is_own(self, window: int, tile: int) -> bool:
        """The late ring's version of _tailWindowOwnsTiles, per tile.

        The tail loads window `window` into the set of the window with the same residue in the main loop.  The
        NLL of copy u reads window k from set (u * numSubIterK + k) % ring and leaves, after its last read of
        a tile, the rest of the window and the windows behind it; the last window's set is the one a tail load
        can follow closely, and only for the tiles its MFMAs read last.  The tail loads every window before it
        runs one, so a window past the ring would also share its set with an earlier window of the tail.
        """
        cfg = self.config
        if window >= cfg.dtvRing:
            return True
        mfma = self._partitions[0][0].mfma
        numB = len(mfma.tileB.tileId_list)
        mfmasPerWindow = len(mfma.tileA.tileId_list) * numB
        behindTile = mfmasPerWindow - (tile - mfma.tileA.tileId_start + 1) * numB
        return any((u * cfg.numSubIterK + k) % cfg.dtvRing == window % cfg.dtvRing
                   and (cfg.numSubIterK - 1 - k) * mfmasPerWindow + behindTile < DTV_MIN_MFMA_GAP
                   for u in range(self.unroll_factor) for k in range(cfg.numSubIterK))

    def _tail_own_tile_ids(self) -> Dict[Tuple[int, int], int]:
        """{(window, tile): operand tile id} of the tiles the late ring's tail loads into registers of its own."""
        if self._tailOwnTileIds is None:
            mfma = self._partitions[0][0].mfma
            owned = [(window, tile) for window in range(self._tailWindows()) for tile in mfma.tileA.tileId_list
                     if self._tail_tile_is_own(window, tile)]
            self._tailOwnTileIds = {key: self.tile_peaks['A'] + i for i, key in enumerate(owned)}
        return self._tailOwnTileIds

    def _tailOwnWindowIndex(self, window: int) -> int:
        """Position of a window among the windows that own tail tiles."""
        return sum(1 for w in range(window) if self._tailWindowOwnsTiles(w))

    def _tailOwnTileCount(self) -> int:
        """Direct-to-VGPR tiles the tail allocates beyond the main loop's.

        One set per own window; with the late ring, one tile per own tile.
        """
        if not self.config.dtvTensors or not self.config.hasTailLoop:
            return 0
        if self.config.dtvRing:
            return len(self._tail_own_tile_ids())
        owning = sum(1 for w in range(self._tailWindows()) if self._tailWindowOwnsTiles(w))
        return owning * self._dtvTilesPerSet['A']

    def _release_unused_tail_tiles(self, writer):
        """Return tile slots dead for the tail loop to the vgpr pool.

        Consumes self._tail_unused_tile_ids (populated by
        _compute_tail_tile_state in build_tailloop_pgr0). The freed tids
        are recorded in self._tail_freed_tile_ids so deallocVgprTiles
        skips them.
        """
        assert not any(self._tail_freed_tile_ids[t]
                       for t in self._tail_freed_tile_ids), \
            "_release_unused_tail_tiles called twice"

        tiles_by_tensor = {'A':  self.vgprTilesA, 'B':  self.vgprTilesB,
                           'SA': self.vgprTilesSA, 'SB': self.vgprTilesSB}
        for tensor, tile_list in tiles_by_tensor.items():
            for tid in self._tail_unused_tile_ids.get(tensor, ()):
                _checkin_tile(tile_list[tid])
                self._tail_freed_tile_ids[tensor].add(tid)

    def _realloc_tail_tiles_flat(self, writer, peaks):
        """Free mainloop's per-partition tiles and reallocate flat tiles for
        the non-partitioned tail loop.

        `peaks[tensor]` comes from _compute_flat_tail_tile_state and is the
        number of distinct flat tile ids per tensor. The new flat tiles
        replace self.vgprTilesA/B/SA/SB; _tail_freed_tile_ids is cleared so
        deallocVgprTiles drops the flat set wholesale at kernel end.
        """
        cfg = self.config
        info = self._alloc_tile_info

        def _tile_vgpr_count(tileInfo, lrGran):
            return int(math.ceil(tileInfo.mmaTileRegCount * lrGran.k * lrGran.mn))

        def _dealloc_all(tiles):
            for tile in tiles:
                _checkin_tile(tile)

        def _alloc_tiles(count, numRegs):
            return [_checkout_tile(writer.vgprPool, numRegs, "reallocTailTilesFlat_vstart")
                    for _ in range(count)]

        def _swap(target, new_tiles):
            # In-place swap so the InstructionEmitter's references stay valid.
            target.clear()
            target.extend(new_tiles)

        # A direct-to-VGPR tensor keeps its main-loop tiles: the tail loads into them once their
        # last readers are DTV_MIN_MFMA_GAP MFMAs behind (_checkDtvTail), and into tiles of its
        # own for the windows where they are not (_tailWindowOwnsTiles).
        keepsA = bool(cfg.dtvTensors)
        if keepsA:
            if cfg.dtvRing and self._tailOwnTileCount():
                # The late ring's main loop is small, so the occupancy limit the epilogue set from it
                # is below what the own tiles bring the kernel to.
                writer.vgprPool.resetOccupancyLimit()
            # Taken while the main loop's B and scale tiles are still held: a register one of them frees
            # is read by the last MFMAs, which is the reuse the own tiles exist to avoid.
            self.vgprTilesA.extend(
                _alloc_tiles(self._tailOwnTileCount(), _tile_vgpr_count(info['tileInfoA'], cfg.lrA)))
        else:
            _dealloc_all(self.vgprTilesA)
        _dealloc_all(self.vgprTilesB)
        _dealloc_all(self.vgprTilesSA)
        _dealloc_all(self.vgprTilesSB)

        if not keepsA:
            _swap(self.vgprTilesA,
                  _alloc_tiles(peaks.get('A', 0), _tile_vgpr_count(info['tileInfoA'], cfg.lrA)))
        _swap(self.vgprTilesB,
              _alloc_tiles(peaks.get('B', 0),
                           _tile_vgpr_count(info['tileInfoB'], cfg.lrB)))
        if cfg.hasScale and info['scaleTileInfoA'] and info['scaleTileInfoB']:
            _swap(self.vgprTilesSA,
                  _alloc_tiles(peaks.get('SA', 0),
                               _tile_vgpr_count(info['scaleTileInfoA'], cfg.lrSA)))
            _swap(self.vgprTilesSB,
                  _alloc_tiles(peaks.get('SB', 0),
                               _tile_vgpr_count(info['scaleTileInfoB'], cfg.lrSB)))
        else:
            _swap(self.vgprTilesSA, [])
            _swap(self.vgprTilesSB, [])

        # Flat tiles are freed wholesale by deallocVgprTiles at kernel end;
        # there are no pre-freed tids to skip.
        self._tail_freed_tile_ids = {'A': set(), 'B': set(),
                                     'SA': set(), 'SB': set()}

    # ── Populate instructions ──────────────────────────────

    def populate_instructions(self, writer, kernel,
                              tileInfoA, tileInfoB, dtileInfo,
                              scaleTileInfoA=None, scaleTileInfoB=None,
                              tensorParametersA=None,
                              tensorParametersB=None) -> None:
        """Populate EmittedModule.instructions from placements and preOps.

        Uses per-tensor VGPR tile lists (vgprTilesA/B/SA/SB) indexed by
        vgprTileId from placement tile maps.
        """
        need_build = (self._preloop_emitted is None or self._ngll_emitted is None
                      or self._nll_emitted is None)

        self._kernel = kernel

        if need_build:
            self.build()

        # Read last: only a dual-period kernel has to name its ISA.
        if self._entry_scales_qualify() and not (
                self.unroll_factor == self.config.scaleReuse
                and tuple(kernel["ISA"]) == (9, 5, 0)):
            raise RuntimeError(
                "entry scale reads are placed for the two-body gfx950 loop only")

        from .InstructionEmitter import InstructionEmitter

        def make_emitter(config):
            return InstructionEmitter(
                writer, kernel, config,
                tileInfoA, tileInfoB, dtileInfo,
                self.vgprTilesA, self.vgprTilesB,
                scaleTileInfoA, scaleTileInfoB,
                self.vgprTilesSA, self.vgprTilesSB,
                tensorParametersA=tensorParametersA,
                tensorParametersB=tensorParametersB,
            )

        emitter = make_emitter(self.config)

        # Rebuild all loop variants from current _emitted (which now has
        # vgpr_tile_maps populated by assign_vgpr_tiles, unlike the stale
        # copies from build()).
        self.build_preloop()
        self.build_ngll()
        if self.config.pgr == 3:
            self.build_ngll(first=True)
        self.build_nll()
        self.build_tailloop_pgr0()

        emitter.populate(self._preloop_emitted, unroll_iter=0)

        self._emitted_per_unroll = []
        self._ngll_first_per_unroll = []
        self._ngll_per_unroll = []
        self._nll_per_unroll = []
        for ui in range(self.unroll_factor):
            em_copy = copy.deepcopy(self._emitted)
            emitter.populate(em_copy, unroll_iter=ui)
            self._emitted_per_unroll.append(em_copy)

            if self.config.pgr == 3:
                ngll_first_copy = copy.deepcopy(self._ngll_first_emitted)
                emitter.populate(ngll_first_copy, unroll_iter=ui)
                self._ngll_first_per_unroll.append(ngll_first_copy)

            ngll_copy = copy.deepcopy(self._ngll_emitted)
            emitter.populate(ngll_copy, unroll_iter=ui)
            self._ngll_per_unroll.append(ngll_copy)

            nll_copy = copy.deepcopy(self._nll_emitted)
            emitter.populate(nll_copy, unroll_iter=ui)
            self._nll_per_unroll.append(nll_copy)

        # The four-deep tail is built here rather than in build() so it sees the
        # same post-assign_vgpr_tiles state the other variants do. It has no
        # per-unroll copies: covering both DepthU is the whole point, so there
        # is no parity left to alternate and unroll_iter 0 is the only one.
        self.build_tail_merged()
        if self._tail_own_peaks is not None:
            # The mainloop is fully emitted by now, so its tile registers are
            # dead and the four-deep body can have them back. Same trade the
            # tail loop makes in _realloc_tail_tiles_flat: a second layout in
            # the same registers rather than a wider one in more of them.
            self._realloc_tail_tiles_flat(writer, self._tail_own_peaks)
        if self._tail_merged_emitted is not None:
            # Emitted through its own scheduler's config, not this one's. The
            # LDS offset a ds_read gets is k modulo numSubIterK/numUnroll, so
            # emitting a four-deep body against the two-deep config sends its
            # last two k-steps off the end of the buffer instead of back to the
            # start of the other one. The physical tile lists are shared, so the
            # registers it names are still this kernel's.
            tailEmitter = make_emitter(self._tail_merged_scheduler.config)
            tailEmitter.populate(self._tail_merged_emitted, unroll_iter=0)
            if self._tail_prime_emitted is not None:
                # Same emitter as the body it primes: the reads have to name the
                # reallocated tiles, and resolve their LDS offsets against the
                # four-deep config, exactly as the body's own reads do.
                tailEmitter.populate([[self._tail_prime_emitted]], unroll_iter=0)

        if self.config.lrLookahead >= 2:
            self._assign_counted_lgkm_waits()

        self._emitter = emitter

    def _assign_counted_lgkm_waits(self):
        """Count the lgkm wait of every MFMA of each body against the bodies that can run before it.

        The entry points follow emitMainAndExitLoops: the preloop falls into
        copy 0 of the mainloop and may skip to the NGLL / NLL that follows
        copy uf-1 (index 0 of either); copy ui exits to NGLL ui+1 (pgr 2) and
        to NLL ui+1, entered from that NGLL or, at pgr 1, from the copy.  At
        pgr 3 the copy exits to the first of two NGLL bodies, which leads to
        the second and that to the NLL; the preloop skips to any of the three.
        """
        uf = self.unroll_factor
        pgr = self.config.pgr
        preloop = self._preloop_emitted
        mains, nglls, nlls = self._emitted_per_unroll, self._ngll_per_unroll, self._nll_per_unroll
        for ui in range(uf):
            fromPreloop = [preloop] if ui == 0 else []
            assignCountedLgkmWaits(mains[ui], [mains[(ui - 1) % uf]] + fromPreloop)
            before = mains
            if pgr == 3:
                nglls1 = self._ngll_first_per_unroll
                assignCountedLgkmWaits(nglls1[ui], [mains[(ui - 1) % uf]] + fromPreloop)
                assignCountedLgkmWaits(nglls[ui], [nglls1[(ui - 1) % uf]] + fromPreloop)
                before = nglls
            elif pgr == 2:
                assignCountedLgkmWaits(nglls[ui], [mains[(ui - 1) % uf]] + fromPreloop)
                before = nglls
            assignCountedLgkmWaits(nlls[ui], [before[(ui - 1) % uf]] + fromPreloop)

    # ── Print helpers ───────────────────────────────────────

    def print_lr(self, partitions: Optional[LogicalSchedule] = None) -> str:
        """Print place_LRs output in design doc format."""
        if partitions is None:
            partitions = self._partitions
        buf = io.StringIO()
        buf.write("MAINLOOP:\n")
        for pi, slots in enumerate(partitions):
            buf.write(f"  Partition {pi}:\n")
            self._print_lr_partition(buf, slots)
        return buf.getvalue()

    def _print_lr_partition(self, buf, slots):
        for slot in slots:
            buf.write(f"    subIterK={slot.subIterK}:\n")
            if slot.mfma:
                m = slot.mfma
                buf.write(f"      MFMAs (MT n, subIterK {m.subIterK}  ) "
                          f"A : {m.tileA.fmt_tiles()} , B : {m.tileB.fmt_tiles()}\n")
            for lr in slot.lrs:
                buf.write(f"      {lr}\n")
        return buf.getvalue()

    def print_vgpr(self) -> str:
        """Print assign_vgpr_tiles output: LRs + MFMAs with vgprTileId annotations."""
        partitions = self._partitions
        buf = io.StringIO()
        needs = getattr(self, 'needs_unrolling', None)
        factor = getattr(self, 'unroll_factor', 1)
        peaks = getattr(self, 'tile_peaks', {})
        buf.write(f"needsUnrolling: {needs}, "
                  f"unrollFactor: {factor}\n")
        peaks_str = ", ".join(f"{t}: {cnt}" for t, cnt in sorted(peaks.items()))
        buf.write(f"vgprTiles: {peaks_str}\n")
        for ui in range(factor):
            if factor > 1:
                buf.write(f"MAINLOOP (unroll {ui}):\n")
            else:
                buf.write("MAINLOOP:\n")
            for pi, slots in enumerate(partitions):
                buf.write(f"  Partition {pi}:\n")
                for slot in slots:
                    buf.write(f"    subIterK={slot.subIterK}:\n")
                    if slot.mfma:
                        m = slot.mfma
                        tiles_str = ""
                        parts = []
                        for tensor in self.tensors:
                            maps = m.vgpr_tile_maps.get(tensor)
                            if maps:
                                parts.append(f"{tensor}:" + str(maps[ui]))
                        if parts:
                            tiles_str = " " + ", ".join(parts)
                        buf.write(f"      MFMAs (MT n, subIterK {m.subIterK}  ) "
                                  f"A : {m.tileA.fmt_tiles()} , "
                                  f"B : {m.tileB.fmt_tiles()}{tiles_str}\n")
                    for lr in slot.lrs:
                        tile_str = ""
                        if lr.vgpr_tile_map:
                            tile_str = f" tiles:{lr.vgpr_tile_map[ui]}"
                        buf.write(f"      {lr}{tile_str}\n")
        return buf.getvalue()

    def print_gr(self) -> str:
        """Print place_GRs output: LRs + MFMAs + GR placements, all partitions."""
        partitions = self._partitions
        buf = io.StringIO()
        buf.write("MAINLOOP:\n")
        for pi, slots in enumerate(partitions):
            buf.write(f"  Partition {pi}:\n")
            for slot in slots:
                buf.write(f"    subIterK={slot.subIterK}:\n")
                if slot.mfma:
                    m = slot.mfma
                    buf.write(f"      MFMAs (MT n, subIterK {m.subIterK}  ) "
                              f"A : {m.tileA.fmt_tiles()} , "
                              f"B : {m.tileB.fmt_tiles()}\n")
                for lr in slot.lrs:
                    buf.write(f"      {lr}\n")
                for gr in slot.grs:
                    buf.write(f"      GR {gr.tensor} (MT {fmt_mt(gr.mtIteration)}, "
                              f"subIterK {gr.tiles.fmt_k()}) "
                              f"ids {gr.tiles.fmt_tiles()}\n")
        return buf.getvalue()

    def print_deps(self) -> str:
        """Print annotate_deps output: placements with their before-dependencies."""
        buf = io.StringIO()
        buf.write("MAINLOOP:\n")
        for pi, slots in enumerate(self._partitions):
            buf.write(f"  Partition {pi}:\n")
            for slot in slots:
                buf.write(f"    subIterK={slot.subIterK}:\n")
                if slot.mfma:
                    self._print_placement_with_deps(buf, slot.mfma, slot)
                for lr in slot.lrs:
                    self._print_placement_with_deps(buf, lr, slot)
                for gr in slot.grs:
                    self._print_placement_with_deps(buf, gr, slot)
        return buf.getvalue()

    def _print_placement_with_deps(self, buf, placement, slot: SubIterKSlot):
        """Print a placement label followed by its deps."""
        buf.write(f"      {placement}\n")
        if placement.deps:
            buf.write("        deps:\n")
            for dep in placement.deps:
                dep_str = self._format_dep_ref(dep)
                buf.write(f"            - {dep_str}\n")

    def print_remove_deps(self) -> str:
        """Print remove_cross_deps output: placements with preOps and remaining deps."""
        buf = io.StringIO()
        buf.write("MAINLOOP:\n")
        for pi, slots in enumerate(self._partitions):
            buf.write(f"  Partition {pi}:\n")
            for slot in slots:
                buf.write(f"    subIterK={slot.subIterK}:\n")
                if slot.mfma:
                    self._print_placement_with_preops(buf, slot.mfma, slot)
                for lr in slot.lrs:
                    self._print_placement_with_preops(buf, lr, slot)
                for gr in slot.grs:
                    self._print_placement_with_preops(buf, gr, slot)
        return buf.getvalue()

    def print_group_lr_gr(self) -> str:
        """Print group_lr_gr output: placements with chained deps and merged preOps."""
        buf = io.StringIO()
        buf.write("MAINLOOP:\n")
        for pi, slots in enumerate(self._partitions):
            buf.write(f"  Partition {pi}:\n")
            for slot in slots:
                buf.write(f"    subIterK={slot.subIterK}:\n")
                if slot.mfma:
                    self._print_placement_with_preops(buf, slot.mfma, slot)
                for lr in slot.lrs:
                    self._print_placement_with_preops(buf, lr, slot)
                for gr in slot.grs:
                    self._print_placement_with_preops(buf, gr, slot)
        return buf.getvalue()

    def _print_placement_with_preops(self, buf, placement, slot: SubIterKSlot):
        """Print a placement label followed by its preOps, deps, and postOps."""
        buf.write(f"      {placement}\n")
        if placement.preOps:
            buf.write("        preOps:\n")
            for op in placement.preOps:
                buf.write(f"            - {op}\n")
        if placement.deps:
            buf.write("        deps:\n")
            for dep in placement.deps:
                dep_str = self._format_dep_ref(dep)
                buf.write(f"            - {dep_str}\n")
        if placement.postOps:
            buf.write("        postOps:\n")
            for op in placement.postOps:
                buf.write(f"            - {op}\n")
    

    def _format_dep_ref(self, dep: Dep) -> str:
        """Format a Dep for display."""
        p = dep.ref
        slot = p.subIterK_slot if hasattr(p, 'subIterK_slot') else '?'
        part = p.partition if hasattr(p, 'partition') else 0
        kind = 'LR' if isinstance(p, LRPlacement) else 'GR'
        uid = f" uid={p.unrollId}" if isinstance(p, GRPlacement) and p.unrollId else ""
        mt = f" (MT{dep.mt_offset})" if dep.mt_offset != 0 else ""
        return f"{kind} {p.tensor} @P{part}:subIterK={slot}{uid}{mt}"


    def print_emit(self, all_partitions: Optional[EmittedSchedule] = None) -> str:
        """Print emit output: EmittedModule list with before-links."""
        if all_partitions is None:
            all_partitions = self._emitted
        buf = io.StringIO()
        buf.write("MAINLOOP:\n")
        for pi, partition_emitted in enumerate(all_partitions):
            buf.write(f"  Partition {pi}:\n")
            for k, emitted in enumerate(partition_emitted):
                buf.write(f"    subIterK={k}:\n")
                for em in emitted:
                    before_str = f" <- [{em.before}]" if em.before is not None else ""
                    buf.write(f"      [{em.moduleId:2d}] {em.opType:10s} {em.source}{before_str}\n")
        return buf.getvalue()

    def _dep_uid_suffix(self, src) -> str:
        """uid tag for multi-DU dep-path dumps.

        Surfaces which double-buffer (unrollId) each lr/gr/lr_inc/gr_inc targets,
        so an inc that advances one uid's pointer is not mistaken for a bug when a
        following same-MT read belongs to a different uid. Display-only: derived
        purely from the placement/op and never consulted by codegen. Returns ""
        for single-DU configs so their dumps are unchanged.
        """
        if not self._is_multi_du():
            return ""
        if isinstance(src, GRPlacement):
            return f" uid={src.unrollId}"
        if isinstance(src, (GRIncOp, LRIncOp)):
            return f" uid={src.unrollId}"
        if isinstance(src, LRPlacement):
            per_uid_k = self._per_uid_k(src.tensor)
            return f" uid={src.tiles.subIterK_start // per_uid_k}"
        return ""

    def print_emit_dep_order(self, all_partitions: Optional[EmittedSchedule] = None) -> str:
        """Print emit output as dependency paths (same decomposition as _extractPathsFromBeforeDeps)."""
        from .InstructionScheduler import extractPathsFromBeforeDeps
        if all_partitions is None:
            all_partitions = self._emitted
        buf = io.StringIO()
        buf.write("MAINLOOP (dependency paths):\n")
        for pi, partition_emitted in enumerate(all_partitions):
            buf.write(f"  Partition {pi}:\n")
            for k, emitted in enumerate(partition_emitted):
                buf.write(f"    subIterK={k}:\n")
                mfmaIdx, paths, preMfmaPaths = extractPathsFromBeforeDeps(emitted)
                em = emitted[mfmaIdx]
                buf.write(f"      MFMA: [{em.moduleId:2d}] {em.source}")
                if em.before is not None:
                    buf.write(f" <- [{em.before}]")
                buf.write("\n")
                for i, path in enumerate(preMfmaPaths):
                    buf.write(f"      preMFMA path {i}:\n")
                    for idx in path:
                        src = emitted[idx].source
                        buf.write(f"        [{emitted[idx].moduleId:2d}] {emitted[idx].opType:10s} {src}{self._dep_uid_suffix(src)}\n")
                for i, path in enumerate(paths):
                    buf.write(f"      path {i}:\n")
                    for idx in path:
                        src = emitted[idx].source
                        buf.write(f"        [{emitted[idx].moduleId:2d}] {emitted[idx].opType:10s} {src}{self._dep_uid_suffix(src)}\n")
        return buf.getvalue()
