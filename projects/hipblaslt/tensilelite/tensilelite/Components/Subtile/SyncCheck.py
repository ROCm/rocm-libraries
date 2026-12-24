# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check an emitted subtile main loop against the hazards it was built from.

LogicalScheduler annotates every placement with the placements it must wait
for (LogicalScheduler.annotate_deps): an LR on the GRs that filled its LDS, a
GR on the LRs that read what it overwrites.  Later passes turn those into
s_waitcnt and s_barrier and the instruction scheduler reorders around them.
This replays the emitted loop body and checks each annotated hazard is still
covered:

  GR -> LR   every load of the GR has retired (vmcnt) in the waves that issue
             it and a barrier follows that before each ds_read of the LR
  LR -> GR   every ds_read of the LR has retired (lgkmcnt) and a barrier
             follows before each buffer_load of the GR

LR -> MFMA is not replayed: ScheduleChecks.checkLocalReadsRetireBeforeMfmas
holds each MFMA to the ds_reads of its operand VGPRs.

All waves run the same program, so a barrier publishes exactly what one wave
has waited for when it reaches it.  Buffer loads retire in issue order on
vmcnt, ds_reads on lgkmcnt.  Only those are counted: a counter <= N implies
at most N of the modeled operations are outstanding, so leaving the others
out can only make a wait look weaker than it is, never hide a hazard.
The body is replayed several times so a hazard across iterations meets both
ends; consumers are checked once every producer they can name lies inside the
replay.
"""

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

from .InstructionPredicates import _lgkmCount, _vmCount

# Instruction kinds the replay distinguishes.
LOAD, READ, WAIT, BARRIER = "load", "read", "wait", "barrier"


@dataclass
class Event:
    """One instruction of the loop body.

    copy:      unroll copy (loop iteration within the body) it belongs to;
               less numCopies for one the next pass of the body issues
    kind:      one of the kinds above
    owner:     key of the placement that emitted it (loads and reads)
    deps:      for each instruction of a consumer, its hazards as
               (producer key, mt_offset)
    vmcnt/lgkmcnt: a wait's counts, None where it does not wait on that counter
    """
    copy: int
    kind: str
    owner: Optional[Hashable] = None
    deps: Sequence[Tuple[Hashable, int]] = ()
    vmcnt: Optional[int] = None
    lgkmcnt: Optional[int] = None
    text: str = ""


def waitEvent(copy, inst):
    """The event of an s_waitcnt, at the vmcnt and lgkmcnt gfx9 waits for."""
    return Event(copy=copy, kind=WAIT, vmcnt=_vmCount(inst), lgkmcnt=_lgkmCount(inst))


@dataclass
class _Counter:
    """In-order outstanding operations of one wait counter."""
    queue: List[Tuple[Hashable, int]] = field(default_factory=list)
    issued: Dict[Tuple[Hashable, int], int] = field(default_factory=dict)

    def issue(self, tag):
        self.queue.append(tag)
        self.issued[tag] = self.issued.get(tag, 0) + 1

    def wait(self, keep):
        del self.queue[:max(0, len(self.queue) - keep)]

    def done(self, tag, total):
        """Whether all `total` operations of `tag` have issued and retired."""
        return self.issued.get(tag, 0) == total and tag not in self.queue


def checkLoopSync(events: Sequence[Event], numCopies: int, reps: int = 4):
    """Replay the loop body `reps` times.

    Iteration of an event = rep * numCopies + copy.  A consumer of iteration
    i depending on (producer, d) needs the producer's instance i + d: every
    load or read of it issued and retired.  An instance the loop body issues
    but has not by then is a hazard; a producer the body never issues raises.
    Returns (errors, stats).
    """
    stats = {"checked": 0}
    vm, lgkm = _Counter(), _Counter()
    # Loads or reads each producer issues per unroll copy.
    totals: Dict[Tuple[Hashable, int], int] = {}
    for ev in events:
        if ev.kind in (LOAD, READ):
            tag = (ev.owner, ev.copy % numCopies)
            totals[tag] = totals.get(tag, 0) + 1
    inLoop = {owner for owner, _ in totals}

    def total(tag):
        return totals.get((tag[0], tag[1] % numCopies), 0)

    published_loads, published_reads = set(), set()
    errors = []
    checkFrom = 2 * numCopies
    for rep in range(reps):
        for ev in events:
            it = rep * numCopies + ev.copy
            tag = (ev.owner, it)
            if ev.kind == WAIT:
                if ev.vmcnt is not None:
                    vm.wait(ev.vmcnt)
                if ev.lgkmcnt is not None:
                    lgkm.wait(ev.lgkmcnt)
                continue
            if ev.kind == BARRIER:
                published_loads.update(t for t in vm.issued if vm.done(t, total(t)))
                published_reads.update(t for t in lgkm.issued if lgkm.done(t, total(t)))
                continue
            if ev.deps and it >= checkFrom:
                for producer, d in ev.deps:
                    need = (producer, it + d)
                    if producer not in inLoop:
                        raise RuntimeError("SyncCheck: %s depends on %s, which the loop never issues"
                                           % (ev.text or ev.owner, producer))
                    stats["checked"] += 1
                    if ev.kind == READ:
                        ok, what = need in published_loads, "GR -> LR"
                    else:
                        ok, what = need in published_reads, "LR -> GR"
                    if not ok:
                        errors.append("%s: %s of iteration %u not covered at %s (iteration %u)"
                                      % (what, producer, it + d, ev.text or ev.owner, it))
            if ev.kind == LOAD:
                vm.issue(tag)
            elif ev.kind == READ:
                lgkm.issue(tag)
    return errors, stats
