# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
CFG analyses : dominators, back-edges and the natural loops they induce.
"""

from __future__ import annotations

from ..edge_state import Assign
from ..nodes import successor_labels as _succ_labels
from ..analysis import Analysis, AnalysisManager


def successors(prog):
    """{label: [succ labels]} over existing blocks -- the exit included, it is one of them."""
    return {lab: [s for s in _succ_labels(blk) if s in prog.blocks]
            for lab, blk in prog.blocks.items()}


def reset_edges(prog, am=None):
    """Edges that cross from the end of one tile into the start of the next tile.

    Derived purely from CFG dominance (`outer_back_edges`), never block roles.
    """
    outer = outer_back_edges(prog, am)
    if not outer:
        return set()
    succ = successors(prog)
    resets = set()
    branching_latches = {
        latch for latch, _header in outer if len(succ.get(latch, ())) > 1
    }
    for latch in branching_latches:
        for dst in succ.get(latch, ()):
            if succ.get(dst):
                resets.add((latch, dst))
    for latch, header in outer:
        if latch not in branching_latches and header not in branching_latches:
            resets.add((latch, header))
    return resets


def tile_successors(prog):
    """`successors` within one tile: the outer back-edge is left out."""
    reset = reset_edges(prog)
    return {lab: [s for s in ss if (lab, s) not in reset]
            for lab, ss in successors(prog).items()}


def predecessors(prog):
    """{label: [predecessor labels]} derived only from terminators."""
    out = {label: [] for label in prog.blocks}
    for source, targets in successors(prog).items():
        for target in targets:
            out[target].append(source)
    return out


def reachable(prog, successors=successors):
    """{label: set(labels reachable from it, excluding itself unless via a cycle)}.

    Reachability, not dominance: some execution may run one block before another even where the
    first does not dominate the second.  Pass `tile_successors` to ask within one tile."""
    succ = successors(prog)
    out = {}
    for start in prog.blocks:
        seen, stack = set(), list(succ.get(start, ()))
        while stack:
            lab = stack.pop()
            if lab in seen:
                continue
            seen.add(lab)
            stack.extend(succ.get(lab, ()))
        out[start] = seen
    return out


class Dominators(Analysis):
    """Classic iterative dominator-set computation -> {label: set(dominator labels)}.
    dom(entry) = {entry}; dom(n) = {n} | (& dom(p) for reachable preds p)."""

    def run(self, prog, am):
        succ = successors(prog)
        preds = {lab: [] for lab in prog.blocks}
        for lab, ss in succ.items():
            for s in ss:
                preds[s].append(lab)

        entry = prog.entry
        labels = list(prog.blocks.keys())
        all_set = set(labels)
        dom = {lab: ({lab} if lab == entry else set(all_set)) for lab in labels}

        changed = True
        while changed:
            changed = False
            for lab in labels:
                if lab == entry:
                    continue
                rp = [p for p in preds[lab] if p in dom]
                if rp:
                    inter = set(dom[rp[0]])
                    for p in rp[1:]:
                        inter &= dom[p]
                else:
                    inter = set()
                new = {lab} | inter
                if new != dom[lab]:
                    dom[lab] = new
                    changed = True
        return dom


class BackEdge:
    """A CFG back-edge whose header dominates its source."""

    def __init__(self, src, header):
        self.src = src            # block LABEL the back-edge leaves from
        self.header = header      # block LABEL the back-edge targets (loop header)


class BackEdgeSet:
    """The back-edges of one program."""
    def __init__(self, edges):
        self._edges = list(edges)

    def __iter__(self):
        return iter(self._edges)

    def is_back_edge(self, src, target):
        return any(be.src == src and be.header == target for be in self._edges)


class BackEdges(Analysis):
    """Enumerate back-edges by DOMINANCE. A persistent second loop is admitted with
 no analysis change -- the R0 obligation."""

    def run(self, prog, am):
        dom = am.get(Dominators(), prog)
        edges = []
        for lab, blk in prog.blocks.items():
            for s in _succ_labels(blk):
                if s in prog.blocks and s in dom.get(lab, set()):
                    edges.append(BackEdge(lab, s))
        return BackEdgeSet(edges)


class NaturalLoopSet:
    """The natural loops of one program, as `{header: frozenset(member labels)}`."""

    def __init__(self, bodies, exiting):
        self._bodies = dict(bodies)
        self._exiting = frozenset(exiting)

    def __iter__(self):
        return iter(self._bodies.items())

    def body(self, header):
        """Every block in the loop headed by `header`; empty when it heads none."""
        return self._bodies.get(header, frozenset())

    @property
    def exiting(self):
        """Blocks inside a loop with a successor outside it -- the loop-exit branches.

        A latch is just an exiting block that also wraps, so it needs no case of its own, and an
        unrolled body whose copies each test the counter yields every one of them.
        """
        return self._exiting


class NaturalLoops(Analysis):
    """The natural loop of each back-edge, by REACHABILITY within the back-edge.

    A block belongs to the loop of `latch -> header` when it reaches the latch without passing
    through the header. Nothing asks what a block contains or is named, so a loop body the
    lowering unrolled into copies is one loop with many members, not a special shape.
    """

    def run(self, prog, am):
        back = am.get(BackEdges(), prog)
        preds = predecessors(prog)
        bodies = {}
        for edge in back:
            if edge.src not in prog.blocks or edge.header not in prog.blocks:
                continue
            # The header ends the walk, also when it is its own latch: what precedes it is
            # outside the loop.
            body = {edge.header, edge.src}
            pending = [] if edge.src == edge.header else [edge.src]
            while pending:
                for pred in preds.get(pending.pop(), ()):
                    if pred not in body:
                        body.add(pred)
                        pending.append(pred)
            bodies[edge.header] = bodies.get(edge.header, frozenset()) | frozenset(body)
        exiting = {lab for body in bodies.values() for lab in body
                   if any(succ not in body for succ in _succ_labels(prog.blocks[lab]))}
        return NaturalLoopSet(bodies, exiting)


def outer_back_edges(prog, am=None):
    """Back-edges of tile-level (outer) natural loops, derived purely from CFG and transfers.

    An inner software-pipelined loop never encloses another loop and never resets a rotating
    generation via `Assign` inside its loop body; an outer tile loop encloses an inner loop
    or contains an `Assign` reset edge inside its body.
    """
    analyses = am if am is not None else AnalysisManager()
    back = list(analyses.get(BackEdges(), prog))
    loops = analyses.get(NaturalLoops(), prog)
    bodies = {
        e.header: loops.body(e.header)
        for e in back
        if e.header in prog.blocks and e.src in prog.blocks
    }
    outer = set()
    for edge in back:
        if edge.header not in bodies:
            continue
        body = bodies[edge.header]
        encloses_loop = any(
            other < body for other_h, other in bodies.items() if other_h != edge.header
        )
        has_assign = any(
            isinstance(tr, Assign)
            for (u, v), attrs in prog.edge_attrs.items()
            if u in body and v in body
            for tr in attrs.transfers.values()
        )
        if encloses_loop or has_assign:
            outer.add((edge.src, edge.header))
    return outer
