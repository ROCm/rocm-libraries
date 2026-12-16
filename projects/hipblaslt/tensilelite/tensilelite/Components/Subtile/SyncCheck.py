# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check an emitted subtile main loop against the hazards it was built from.

LogicalScheduler annotates every placement with the placements it must wait
for (LogicalScheduler.annotate_deps): an LR on the GRs that filled its LDS, a
GR on the LRs that read what it overwrites, an MFMA on the LRs that load its
operands.  Later passes turn those into s_waitcnt and s_barrier and the
instruction scheduler reorders around them.  This replays the emitted loop
body and checks each annotated hazard is still covered:

  GR -> LR   every load of the GR has retired (vmcnt) in the waves that issue
             it and a barrier follows that before the LR's first ds_read
  LR -> GR   every ds_read of the LR has retired (lgkmcnt) and a barrier
             follows before the GR's first buffer_load
  LR -> MFMA every ds_read of the LR has retired before each MFMA of the
             consumer that reads a VGPR the LR writes

All waves run the same program, so a barrier publishes exactly what one wave
has waited for when it reaches it.  vmcnt and lgkmcnt retire in issue order.
Only buffer loads and ds_reads are counted: any other operation sharing a
counter retires in the same order, so leaving it out can only make a wait
look weaker than it is, never hide a hazard.
The body is replayed several times so a hazard across iterations meets both
ends; consumers are checked once every producer they can name lies inside the
replay.
"""

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

# Instruction kinds the replay distinguishes.
LOAD, READ, WAIT, BARRIER, MFMA, OTHER = "load", "read", "wait", "barrier", "mfma", "other"


@dataclass
class Event:
    """One instruction of the loop body.

    copy:      unroll copy (loop iteration within the body) it belongs to
    kind:      one of the kinds above
    owner:     key of the placement that emitted it (loads, reads, MFMAs)
    deps:      for the first instruction of a consumer, and for every MFMA of
               an MFMA consumer, its hazards as (producer key, mt_offset)
    regs:      VGPRs a ds_read writes or an MFMA reads; empty when unknown
    vmcnt/lgkmcnt: a wait's counts, None where it does not wait on that counter
    """
    copy: int
    kind: str
    owner: Optional[Hashable] = None
    deps: Sequence[Tuple[Hashable, int]] = ()
    vmcnt: Optional[int] = None
    lgkmcnt: Optional[int] = None
    regs: frozenset = frozenset()
    text: str = ""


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
    but has not by then is a hazard; a producer the body never issues is
    counted in stats as outside the loop (e.g. the preloop's).
    Returns (errors, stats).
    """
    stats = {"checked": 0, "outside": 0}
    vm, lgkm = _Counter(), _Counter()
    # Loads or reads each producer issues per unroll copy.
    totals: Dict[Tuple[Hashable, int], int] = {}
    for ev in events:
        if ev.kind in (LOAD, READ):
            totals[(ev.owner, ev.copy)] = totals.get((ev.owner, ev.copy), 0) + 1
    inLoop = {owner for owner, _ in totals}
    written: Dict[Hashable, set] = {}
    for ev in events:
        if ev.kind == READ:
            written.setdefault(ev.owner, set()).update(ev.regs)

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
                    if producer not in inLoop or it + d < 0:
                        stats["outside"] += 1
                        continue
                    if ev.kind == MFMA and ev.regs and written.get(producer) \
                            and not ev.regs & written[producer]:
                        continue
                    stats["checked"] += 1
                    if ev.kind == READ:
                        ok, what = need in published_loads, "GR -> LR"
                    elif ev.kind == LOAD:
                        ok, what = need in published_reads, "LR -> GR"
                    else:
                        ok, what = lgkm.done(need, total(need)), "LR -> MFMA"
                    if not ok:
                        errors.append("%s: %s of iteration %u not covered at %s (iteration %u)"
                                      % (what, producer, it + d, ev.text or ev.owner, it))
            if ev.kind == LOAD:
                vm.issue(tag)
            elif ev.kind == READ:
                lgkm.issue(tag)
    return errors, stats
