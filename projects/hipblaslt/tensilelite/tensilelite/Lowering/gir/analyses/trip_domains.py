# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
TripDomains -- the trip counts each CFG edge admits.

Two arms created by different scaffold passes are correlated when they test the same trip symbol:
`prologue` guards the peel on `T == 1` and `prologue_join` enters the steady loop on `T > 2`, so a
path through the PGR1 arm cannot reach `steady` at all.  Keying on the SYMBOL rather than on the
predicate is what lets the two passes stay ignorant of each other -- the domains intersect, and an
empty intersection is the exclusion.

The domain is a bounded enumeration of trip counts, matching what StinkyTofu already reasons in,
so the frame contract ships the answer rather than the condition.

An edge's domain says which trips MAY take it; its LIVE trips say which of those can still
finish the program.  A trip that a later loop never lets out has no path to the end, so every
edge on the way in refuses it -- that is how a branch arm is excluded from a loop it can enter
but never leave.
"""

from __future__ import annotations

from ..analysis import Analysis, AnalysisManager
from ..nodes import CondChain, CondGoto, Goto, successor_labels
from .cfg import BackEdges, NaturalLoops, outer_back_edges, predecessors, successors

#: Small enough to enumerate, large enough that every peel/drain literal has room above it.
TRIP_FLOOR = 4
TRIP_HEADROOM = 3


def _preds_of(block):
    """Every `(Pred, target)` the terminator guards, in arm order, plus its unguarded default."""
    term = block.term
    if isinstance(term, CondGoto):
        return [(term.pred, term.t_target)], term.f_target
    if isinstance(term, CondChain):
        return list(term.arms), term.default
    return [], None


def _outer_symbols(prog, outer_edges):
    return {
        pred.lhs
        for latch, _header in outer_edges
        for pred, _target in _preds_of(prog.blocks[latch])[0]
        if pred.lhs
    }


def _inner_loop_chain(prog, outer_edges, am=None):
    """Ordered block labels of the inner software-pipelined loop, header first.

    Derived purely from CFG back-edges and natural loops (no block roles).
    """
    analyses = am if am is not None else AnalysisManager()
    back = list(analyses.get(BackEdges(), prog))
    loops = analyses.get(NaturalLoops(), prog)
    preds = predecessors(prog)
    succ = successors(prog)
    for edge in back:
        header, latch = edge.header, edge.src
        if header not in prog.blocks or latch not in prog.blocks:
            continue
        if (latch, header) in outer_edges:
            continue
        if header == latch:
            return [header]
        members = loops.body(header)
        chain, label = [header], header
        while label != latch:
            out = [s for s in succ.get(label, ()) if s in members and s not in chain]
            if len(out) != 1:
                chain = []
                break
            nxt = out[0]
            if len([p for p in preds.get(nxt, ()) if p in members]) != 1:
                chain = []
                break
            chain.append(nxt)
            label = nxt
        if chain and header in successor_labels(prog.blocks[latch]):
            return chain
    return []


def trip_symbol(prog, am=None):
    """The one trip symbol the domains range over, or "" when the program names none.

    An outer loop tests its own tile count, which says nothing about the pipeline inside it.
    """
    outer_edges = outer_back_edges(prog, am)
    outer_syms = _outer_symbols(prog, outer_edges)
    for blk in prog.blocks.values():
        for pred, _t in _preds_of(blk)[0]:
            if pred.lhs and pred.lhs not in outer_syms:
                return pred.lhs
    return ""


def trip_limit(prog, am=None):
    """The enumeration bound: every literal a terminator tests, plus headroom, and two laps of
    the steady copies past the largest of them.

    The literals alone do not bound the loop.  A trip that crosses copy `p` needs a count above
    `p`, so with more copies than the bound the back edge admits no trip, and a walk that trusts
    the domains drops every path around it -- with them the advances the late copies owe.  Two
    laps because the placement walk re-enters a block once: its second lap must still reach
    every exit.
    """
    limit, top = TRIP_FLOOR, 0
    for blk in prog.blocks.values():
        for pred, _t in _preds_of(blk)[0]:
            if not pred.rhs.var:
                top = max(top, int(pred.rhs.const))
                limit = max(limit, top + TRIP_HEADROOM)
    outer_edges = outer_back_edges(prog, am)
    copies = len(_inner_loop_chain(prog, outer_edges, am))
    return max(limit, top + 2 * copies)


def _holds(pred, symbol, trip):
    """Does `pred` hold at this concrete trip count?  None when it is not a pure test of `symbol`.

    A symbol-relative bound relates two unknowns, so it narrows nothing and stays conservative."""
    if pred.lhs != symbol or pred.rhs.var:
        return None
    rhs = int(pred.rhs.const)
    return {">=": trip >= rhs, ">": trip > rhs, "==": trip == rhs,
            "<": trip < rhs, "<=": trip <= rhs, "!=": trip != rhs}[pred.op]


class TripDomainSet:
    """`{(src, dst): frozenset(trips)}`, plus the universe every domain is a subset of."""

    def __init__(self, universe, edges, live=None):
        self.universe = frozenset(universe)
        self._edges = dict(edges)
        self._live = dict(live or {})

    def admits(self, src, dst):
        """The trips that can take this edge; the universe when nothing narrows it."""
        return self._edges.get((src, dst), self.universe)

    def live(self, src, dst):
        """The admitted trips that can still reach the end of the program through this edge."""
        return self._live.get((src, dst), self.admits(src, dst))


class TripDomains(Analysis):
    """See module docstring.  Pure; returns a `TripDomainSet`."""

    def run(self, prog, am):
        symbol = trip_symbol(prog, am)
        universe = frozenset(range(1, trip_limit(prog, am) + 1))
        edges = {}
        if not symbol:
            return TripDomainSet(universe, edges)

        outer_edges = outer_back_edges(prog, am)
        steady_labels = _inner_loop_chain(prog, outer_edges, am)
        copy_count = max(1, len(steady_labels))

        for lab, blk in prog.blocks.items():
            if (isinstance(blk.term, CondGoto)
                    and blk.term.pred.lhs == symbol
                    and lab in steady_labels):
                term = blk.term
                sub = int(term.pred.rhs.const) if not term.pred.rhs.var else 0
                counts = {
                    trip: (trip - sub) // 1
                    for trip in universe
                }
                if copy_count > 1:
                    position = steady_labels.index(lab) + 1
                    copies = copy_count
                    _narrow(edges, lab, term.t_target,
                            {trip for trip, count in counts.items() if count > position})
                    _narrow(edges, lab, term.f_target,
                            {trip for trip, count in counts.items()
                             if count >= position and (count - position) % copies == 0})
                else:
                    _narrow(edges, lab, term.t_target,
                            {trip for trip, count in counts.items() if count > 1})
                    _narrow(edges, lab, term.f_target,
                            {trip for trip, count in counts.items() if count > 0})
                continue
            arms, default = _preds_of(blk)
            if not arms:
                continue
            # An ordered chain takes the FIRST satisfied arm, so an arm also requires that every
            # earlier one failed, and the default requires that all of them did.
            unmatched = set(universe)
            for pred, target in arms:
                taken = set()
                for trip in sorted(unmatched):
                    held = _holds(pred, symbol, trip)
                    if held is None:
                        taken = None
                        break
                    if held:
                        taken.add(trip)
                if taken is None:
                    unmatched = None
                    break
                _narrow(edges, lab, target, taken)
                unmatched -= taken
            if unmatched is None:
                continue
            if default is not None:
                _narrow(edges, lab, default, unmatched)
            elif isinstance(blk.term, CondGoto):
                _narrow(edges, lab, blk.term.f_target, unmatched)
        return TripDomainSet(universe, edges, _live_trips(prog, universe, edges))


def _narrow(edges, src, dst, domain):
    """A repeated `(src, dst)` -- two arms reaching one target -- admits the union."""
    if dst is None or isinstance(dst, Goto):
        return
    key = (src, dst)
    edges[key] = frozenset(domain) | edges.get(key, frozenset())


def _reach(seeds, steps):
    """Every node reachable from `seeds` along `steps`, a `{node: [node]}` map."""
    seen, pending = set(seeds), list(seeds)
    while pending:
        for nxt in steps.get(pending.pop(), ()):
            if nxt not in seen:
                seen.add(nxt)
                pending.append(nxt)
    return seen


def _live_trips(prog, universe, admitted):
    """`{(src, dst): trips}` that take the edge on some path from the entry to the end.

    A trip count is one fixed number here, and a loop's exit edges admit only the counts the loop
    can finish on, so a count no exit admits cannot leave the loop it entered.  The program's ends
    are its SINKS; a program with none keeps its plain domains.
    """
    edges = [(src, dst) for src, blk in prog.blocks.items()
             for dst in dict.fromkeys(successor_labels(blk))]
    ends = {dst for _src, dst in edges
            if dst not in prog.blocks or not successor_labels(prog.blocks[dst])}
    if not ends:
        return {}
    live = {}
    for trip in universe:
        taken = [edge for edge in edges if trip in admitted.get(edge, universe)]
        onward, backward = {}, {}
        for src, dst in taken:
            onward.setdefault(src, []).append(dst)
            backward.setdefault(dst, []).append(src)
        entered = _reach({prog.entry}, onward)
        finishing = _reach(ends, backward)
        for src, dst in taken:
            if src in entered and dst in finishing:
                live[(src, dst)] = live.get((src, dst), frozenset()) | {trip}
    return {edge: live.get(edge, frozenset()) for edge in edges}
