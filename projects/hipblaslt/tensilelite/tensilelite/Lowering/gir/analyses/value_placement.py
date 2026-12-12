# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
ValuePlacement -- where the defs of a single-register resource go.

A def is a STATIC marker: one program point, run by every path that reaches it, as many times as
that path reaches it.  So nothing read off the boundary it sits on can say whether it is right --
a block ENTRY looks like one marker and IS one per trip when that block is a loop header.  Only
walking the paths can tell the two apart, so that is what this does.

The solver walks every path from the entry carrying the value, takes the first access that is
entered with the wrong one, and tries each site that failing path crossed.  A site is kept only
when a re-walk shows that access fixed and no other access entered with a value it was not already
entered with.  A site that MOVES a still-wrong access has not placed the move, it has displaced it:
that path now needs a second marker for one transition, and a path carrying two markers for one
move is exactly the placement being rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from ..nodes import BLOCK_ENTRY, BLOCK_EXIT


BOTTOM = "bottom"      # nothing reaches / demands here yet
TOP    = "top"         # a genuine conflict -- reported, never silently resolved

#: Distinct values one node may be entered with before the walk calls the register divergent.  A
#: closed ring repeats; a loop whose defs do not close it drifts, and drifting is the one way a
#: path walk fails to terminate.
_VALUE_CAP = 16


def meet(a, b):
    """Lattice meet: BOTTOM is the identity, equal values agree, disagreement is TOP."""
    if a is BOTTOM:
        return b
    if b is BOTTOM:
        return a
    if a is TOP or b is TOP:
        return TOP
    return a if a == b else TOP


@dataclass(frozen=True)
class RequiredValue:
    """One required value at a program point, in that block's own frame."""
    block: str
    node:  object
    value: int


@dataclass(frozen=True)
class Placement:
    """A def that must happen, and the window it may occupy inside ONE block.

    `after`/`before` are opaque anchors (a body node, or BLOCK_ENTRY / BLOCK_EXIT).  Choosing the
    point inside the window is POLICY and belongs to PlacementPass, not here.
    """
    block:      str
    after:      object
    before:     object
    from_value: int
    to_value:   int
    at_exit:    bool = False       # True: sits at the block's EXIT, so it is on EVERY edge leaving
                                   # that block (one register, branch comes after).  False: an
                                   # in-block window between two accesses.


@dataclass(frozen=True)
class _Site:
    """One static program point: the window before access `index` of `block`.

    `index == len(accesses)` is the window after the last access, which is the block's EXIT; a
    block with no access has exactly one window, and it is both.
    """
    block: object
    index: int


class ValuePlacementSolver:
    """Solve def placement for one register.

    `accesses`   -- {node: [RequiredValue]} in program order.
    `preds`/`succs` -- the graph to solve over, ALREADY filtered (back edges included, unmodeled
                   paths excluded).  Back edges must appear in both, or the loop-carried def is
                   lost -- and the walk takes them, which is how a marker that fires once per trip
                   is told from one that fires once.
    `block_of`   -- node -> the BLOCK that emits it, when a caller expands one block into several
                   nodes (one per frame it runs under).  A marker is static, so it is on every
                   node of its block at once.  Identity by default, which is one node per block.
    `pins`       -- {node: step}.  An access this graph cannot see: a consumer runs PAST `node`
                   and reads `step` further on.  No value would be right -- the node is reached
                   in more than one frame -- so a pin states a STEP.  See `_pinned`.
    """

    def __init__(self, accesses, preds, succs, edge_delta, entry, entry_value, modulus=None,
                 block_of=None, pins=None):
        self._acc = accesses
        self._preds = preds
        self._succs = succs
        self._delta = edge_delta
        self._entry = entry
        self._entry_value = entry_value
        self._mod = modulus
        self._block_of = block_of or (lambda node: node)
        self._pins = {node: int(step) for node, step in (pins or {}).items()
                      if node in accesses and int(step)}
        self._head = {}
        for node in sorted(accesses, key=repr):
            self._head.setdefault(self._block_of(node), node)

    # ------------------------------------------------------------------ domain
    def _norm(self, v):
        return v if self._mod is None else v % self._mod

    def _fwd(self, v, p, b):
        """Re-express a value crossing p->b in b's frame."""
        return self._norm(v - self._delta(p, b))

    def _reqs(self, node):
        return [self._norm(a.value) for a in (self._acc.get(node) or ())]

    def _anchors(self, node):
        """The window boundaries of `node`: ENTRY, each access, EXIT."""
        return [BLOCK_ENTRY] + [a.node for a in (self._acc.get(node) or ())] + [BLOCK_EXIT]

    # ------------------------------------------------------------------ the walk
    def _step(self, steps, node, index, value, crossed):
        """Cross one window, applying the marker standing in it."""
        site = _Site(self._block_of(node), index)
        crossed.setdefault(site, set()).add(value)
        step = steps.get(site)
        return value if step is None else self._norm(value + step)

    def _walk(self, steps):
        """Carry the value along every path from the entry.

        Returns `(wrong, order, came, crossed)`.  `wrong[(node, index)]` is every value that
        access was entered with and should not have been; a wrong access CONTINUES with what it
        required, so one missing def is reported where it is missing instead of colouring every
        access behind it.  `came` records how each state was first reached -- that chain is the
        path, and only a site on it can change what the access at its end sees.
        """
        start = (self._entry, self._norm(self._entry_value))
        work, came = [start], {start: None}
        seen = {self._entry: {start[1]}}
        wrong, order, crossed = {}, [], {}
        while work:
            state = work.pop(0)
            node, value = state
            value = self._step(steps, node, 0, value, crossed)
            for index, req in enumerate(self._reqs(node)):
                if value != req:
                    key = (node, index)
                    if value not in wrong.setdefault(key, set()):
                        wrong[key].add(value)
                        order.append((key, state))
                    value = req
                value = self._step(steps, node, index + 1, value, crossed)
            for succ in self._succs.get(node, ()):
                if succ not in self._acc:
                    continue
                arrive = self._fwd(value, node, succ)
                bucket = seen.setdefault(succ, set())
                if arrive in bucket:
                    continue
                if len(bucket) >= _VALUE_CAP:
                    wrong.setdefault((succ, None), set()).add("diverged")
                    continue
                bucket.add(arrive)
                came[(succ, arrive)] = state
                work.append((succ, arrive))
        return wrong, order, came, crossed

    def _path_sites(self, came, state, index):
        """The sites the path to this failing access crossed BEFORE it, earliest first.

        Reading the candidates off the walk is the point: a site the path never runs through
        cannot change what the access at its end is entered with, and a site the path runs
        through TWICE is two executions of one marker -- which the re-walk then sees.
        """
        chain = []
        while state is not None:
            chain.append(state)
            state = came.get(state)
        chain.reverse()
        out, seen = [], set()
        for position, (node, _value) in enumerate(chain):
            last = index if position == len(chain) - 1 else len(self._reqs(node))
            for window in range(last + 1):
                site = _Site(self._block_of(node), window)
                if site not in seen:
                    seen.add(site)
                    out.append(site)
        return out

    @staticmethod
    def _improves(before, after, key):
        """Keep a candidate only when the access it was placed for stops seeing its wrong value
        and no access is entered with a value it was not already entered with."""
        for where, values in after.items():
            if not values <= before.get(where, set()):
                return False
        return after.get(key, set()) < before.get(key, set())

    # ------------------------------------------------------------------ placement
    def solve(self, on_conflict):
        """[Placement], deterministically ordered.  `on_conflict(kind, detail)` reports a move no
        static site can carry; it is expected to raise.

        Fewest markers, by only ever adding one when the walk still finds an access entered with
        the wrong value, and by preferring the site that leaves the fewest wrong behind -- then
        the EARLIEST one on the path, which is where the old value stops being live.
        """
        steps, refused = {}, set()
        while True:
            wrong, order, came, _crossed = self._walk(steps)
            target = next((item for item in order
                           if item[0][1] is not None and item[0] not in refused), None)
            if target is None:
                break
            (node, index), state = target
            want = self._reqs(node)[index]
            best = None
            for rank, site in enumerate(self._path_sites(came, state, index)):
                for got in sorted(wrong[(node, index)]):
                    trial = dict(steps)
                    move = self._norm(trial.pop(site, 0) + want - got)
                    if move:
                        trial[site] = move
                    after = self._walk(trial)[0]
                    if not self._improves(wrong, after, (node, index)):
                        continue
                    score = (sum(len(values) for values in after.values()), rank)
                    if best is None or score < best[0]:
                        best = (score, trial)
            if best is None:
                refused.add((node, index))
                source = came.get(state)
                self._report(on_conflict, node, source[0] if source else node,
                             sorted(wrong[(node, index)])[0], want)
                continue
            steps = best[1]
        return self._emit(steps) + self._pinned(steps)

    def _pinned(self, steps):
        """The step each pin asks for, on the edges into it.

        A node reached only on the way OUT of the graph runs no code, so it cannot host the step
        itself; the last windows every path crosses before it are its predecessors' exits.
        """
        crossed = self._walk(steps)[3]
        out = []
        for node, step in sorted(self._pins.items(), key=lambda kv: repr(kv[0])):
            for pred in sorted(self._preds.get(node, ()), key=repr):
                others = sorted(set(self._succs.get(pred, ())) - {node}, key=repr)
                if others:
                    raise RuntimeError(
                        "ValuePlacement: %r is pinned, but its predecessor %r also reaches %r, "
                        "so the step would run on a path that must not have it. Split the edge."
                        % (node, pred, others))
                anchors = self._anchors(pred)
                site = _Site(self._block_of(pred), len(anchors) - 2)
                arrive = self._norm(sorted(crossed.get(site) or (0,))[0] + steps.get(site, 0))
                out.append(Placement(self._block_of(pred), anchors[-2], BLOCK_EXIT,
                                     arrive, self._norm(arrive + step), at_exit=True))
        return out

    def _report(self, on_conflict, node, source, got, want):
        """A move no site on its path can carry.  A JOIN names the block and the predecessor that
        delivered the wrong value; anything else names the edge."""
        kind = "join" if len(self._preds.get(node, ())) > 1 else "edge"
        block, other = self._block_of(node), self._block_of(source)
        on_conflict(kind, (block, other, got, want) if kind == "join"
                    else (other, block, got, want))

    def _emit(self, steps):
        """The chosen sites as Placements, with the value each is entered with read off a final
        walk -- the one place that value is a fact rather than a fixpoint's opinion."""
        crossed = self._walk(steps)[3]
        out = []
        for site in sorted(steps, key=lambda s: (repr(s.block), s.index)):
            node = self._head.get(site.block, site.block)
            anchors = self._anchors(node)
            arrive = sorted(crossed.get(site) or (0,))[0]
            out.append(Placement(site.block, anchors[site.index], anchors[site.index + 1],
                                 arrive, self._norm(arrive + steps[site]),
                                 at_exit=(site.index == len(anchors) - 2)))
        return out
