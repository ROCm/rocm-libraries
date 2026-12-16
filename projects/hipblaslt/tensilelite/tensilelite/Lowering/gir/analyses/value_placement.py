# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
ValuePlacement -- where the defs of a single-register resource go.

A def is a STATIC marker: one program point, run by every path that reaches it, as many times as
that path reaches it.  So nothing read off the boundary it sits on can say whether it is right --
a block ENTRY looks like one marker and IS one per trip when that block is a loop header.  Only
walking the paths can tell the two apart, so that is what this does.

The frame graph is cut into PATHS, each from a producer (the last access, or the entry) to the
next consumer.  A pin is a consumer too: it marks a required endpoint, so it adds the path from the
last use to the exit.  A marker advances the register one step and a site holds at most one, so a
path requires exactly as many markers as the steps from what it carries to what its consumer
reads -- none between equal values.  Nothing steps backwards: a path wanting that is reported.

The search covers the paths that require markers.  It takes the first path still short of its
count and tries the sites on it, the site serving the most such paths first, then the earliest.
A site on a path already covered, or on a path requiring none, would give that path a marker more
than it needs, so it is never a candidate.  When the only sites left for a path are such places,
the search backs out and rejects the placement before; only when every placement is rejected is it
an error.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from ..nodes import BLOCK_ENTRY, BLOCK_EXIT


BOTTOM = "bottom"      # nothing reaches / demands here yet
TOP    = "top"         # a genuine conflict -- reported, never silently resolved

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
    """One static program point: the window before access `index` of `node`.

    `index == len(accesses)` is the window after the last access, which is the node's EXIT; a
    node with no access has exactly one window, and it is both.

    KEYED ON THE NODE, NOT ITS BLOCK.  A caller that expands one block into a node per frame has
    written out that many distinct program points, and the windows between them are places a
    marker can stand.  Collapsing them onto the block makes the window before frame 0's access
    and the window before frame 1's the same site, so a move BETWEEN two accesses of one block
    cannot be expressed at all -- it is reported as a self-edge no end can host.
    """
    node:  object
    index: int


@dataclass(frozen=True)
class _Path:
    """One producer -> consumer path: the sites it crosses, and how many markers it requires.

    `got` is what reaches the consumer with no marker on the way, `want` what it requires, and
    `chain` the nodes from the producer to the consumer, for the report.
    """
    sites:    tuple
    move:     int
    consumer: tuple
    chain:    tuple
    got:      int
    want:     int


class ValuePlacementSolver:
    """Solve def placement for one register.

    `accesses`   -- {node: [RequiredValue]} in program order.
    `preds`/`succs` -- the graph to solve over, ALREADY filtered (back edges included, unmodeled
                   paths excluded).  Back edges must appear in both, or the loop-carried def is
                   lost -- and the walk takes them, which is how a marker that fires once per trip
                   is told from one that fires once.
    `block_of`   -- node -> the BLOCK that emits it, when a caller expands one block into several
                   nodes (one per frame it runs under).  Identity by default, which is one node
                   per block.
    `pins`       -- {node: step}.  A required endpoint this graph cannot see: a consumer runs PAST
                   `node` and reads `step` further on than WHAT THAT PATH LAST PRODUCED.  It adds
                   the path from that producer to `node`; a sealed sink emits nothing, so its own
                   windows host no marker.
    `edge_trips` -- `(src, dst) -> trips`, the frame graph: which trip counts an edge admits.
                   Two arms written by different passes can be mutually exclusive, and the CFG
                   alone cannot say so -- it offers the walk paths no trip count takes, and a
                   marker placed for one of those is placed for nothing.  The walk carries the
                   trips still possible and drops an edge that leaves none.
    """

    def __init__(self, accesses, preds, succs, edge_delta, entry, entry_value, modulus=None,
                 block_of=None, pins=None, edge_trips=None):
        self._acc = accesses
        self._preds = preds
        self._succs = succs
        self._delta = edge_delta
        self._entry = entry
        self._entry_value = entry_value
        self._mod = modulus
        self._trips = edge_trips
        self._block_of = block_of or (lambda node: node)
        self._pins = {node: int(step) for node, step in (pins or {}).items()
                      if node in accesses and int(step)}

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

    def _walk_succs(self, node, trips, seen_blocks):
        """The successors a walk at `node` may take, with the trips and visit counts past each.

        A BLOCK MAY BE RE-ENTERED ONCE.  The second trip is what tells a marker that fires once
        per trip from one that fires once; a third repeats what the second already showed.
        """
        for succ in self._succs.get(node, ()):
            if succ not in self._acc or seen_blocks.get(self._block_of(succ), 0) >= 2:
                continue
            ahead = trips
            if self._trips is not None:
                admits = self._trips(self._block_of(node), self._block_of(succ))
                if admits is not None:
                    ahead = admits if trips is None else (trips & admits)
                    if not ahead:
                        continue      # no trip count takes this edge after this path
            nxt = dict(seen_blocks)
            nxt[self._block_of(succ)] = nxt.get(self._block_of(succ), 0) + 1
            yield succ, ahead, nxt

    # ------------------------------------------------------------------ the paths
    def _paths(self):
        """Every producer -> consumer path the frame graph takes, in discovery order."""
        out, seen = [], set()

        def record(sites, move, consumer, chain, got, want):
            key = (sites, move, consumer)
            if key not in seen:
                seen.add(key)
                out.append(_Path(sites, move, consumer, chain, got, want))

        start = self._norm(self._entry_value)
        work = [(self._entry, start, False, (), (self._entry,), None,
                 {self._block_of(self._entry): 1})]
        while work:
            node, value, produced, sites, chain, trips, seen_blocks = work.pop()
            sites += (_Site(node, 0),)
            reqs = self._reqs(node)
            for index, req in enumerate(reqs):
                record(sites, self._norm(req - value), (node, index), chain, value, req)
                value, produced = req, True
                sites, chain = (_Site(node, index + 1),), (node,)
            pin = self._pins.get(node)
            if pin is not None and produced:
                want = self._norm(value + pin)
                record(sites, self._norm(pin), (node, len(reqs)), chain, value, want)
            for succ, ahead, nxt in self._walk_succs(node, trips, seen_blocks):
                work.append((succ, self._fwd(value, node, succ), produced, sites,
                             chain + (succ,), ahead, nxt))
        return out

    # ------------------------------------------------------------------ placement
    def solve(self, on_conflict):
        """[Placement], deterministically ordered.  `on_conflict(kind, detail)` reports a path no
        placement can serve; it is expected to raise."""
        paths = self._paths()
        for path in paths:
            if path.move < 0:
                self._report(on_conflict, path)
                return []
        chosen, failed = self._search(paths)
        if chosen is None:
            self._report(on_conflict, failed)
            return []
        return self._emit(chosen)

    def _search(self, paths):
        """Give every path exactly the markers it requires, backtracking over the choices.

        Returns `(sites, None)`, or `(None, path)` with the path the deepest attempt could not
        cover.
        """
        need = [i for i, path in enumerate(paths) if path.move > 0]
        barred = {site for path in paths if path.move == 0 for site in path.sites}
        on = {}
        for i in need:
            for site, count in Counter(paths[i].sites).items():
                on.setdefault(site, []).append((i, count))

        placed = {i: 0 for i in need}
        chosen, failed = [], set()
        deepest = [(-1, None)]

        def short(j):
            return placed[j] < paths[j].move

        def candidates(i):
            out = []
            for position, site in enumerate(dict.fromkeys(paths[i].sites)):
                if site.node in self._pins or site in barred or site in chosen:
                    continue
                hits = on[site]
                if any(placed[j] + count > paths[j].move for j, count in hits):
                    continue
                out.append((-sum(1 for j, _count in hits if short(j)), position, site))
            out.sort(key=lambda item: item[:2])
            return [site for _hits, _position, site in out]

        def cover():
            key = frozenset(chosen)
            if key in failed:
                return False
            target = next((i for i in need if short(i)), None)
            if target is None:
                return True
            for site in candidates(target):
                chosen.append(site)
                for j, count in on[site]:
                    placed[j] += count
                if cover():
                    return True
                chosen.pop()
                for j, count in on[site]:
                    placed[j] -= count
            if len(chosen) > deepest[0][0]:
                deepest[0] = (len(chosen), paths[target])
            failed.add(key)
            return False

        if cover():
            return list(chosen), None
        return None, deepest[0][1]

    def _report(self, on_conflict, path):
        """A path no placement can serve.  A JOIN names the block and the predecessor that
        delivered the wrong value; anything else names the edge."""
        node = path.consumer[0]
        source = path.chain[-2] if len(path.chain) > 1 else node
        kind = "join" if len(self._preds.get(node, ())) > 1 else "edge"
        block, other = self._block_of(node), self._block_of(source)
        on_conflict(kind, (block, other, path.got, path.want) if kind == "join"
                    else (other, block, path.got, path.want))

    def _emit(self, chosen):
        """The chosen sites as Placements, with the value each is entered with read off a walk
        that carries the markers."""
        marked = set(chosen)
        arrive = {}
        work = [(self._entry, self._norm(self._entry_value), None,
                 {self._block_of(self._entry): 1})]
        while work:
            node, value, trips, seen_blocks = work.pop()
            for index, req in [(-1, None)] + list(enumerate(self._reqs(node))):
                if req is not None:
                    value = req
                site = _Site(node, index + 1)
                if site in marked:
                    arrive.setdefault(site, set()).add(value)
                    value = self._norm(value + 1)
            for succ, ahead, nxt in self._walk_succs(node, trips, seen_blocks):
                work.append((succ, self._fwd(value, node, succ), ahead, nxt))
        out = []
        for site in sorted(chosen, key=lambda s: (repr(s.node), s.index)):
            anchors = self._anchors(site.node)
            value = sorted(arrive.get(site) or (0,))[0]
            out.append(Placement(self._block_of(site.node),
                                 anchors[site.index], anchors[site.index + 1],
                                 value, self._norm(value + 1),
                                 at_exit=(site.index == len(anchors) - 2)))
        return out
