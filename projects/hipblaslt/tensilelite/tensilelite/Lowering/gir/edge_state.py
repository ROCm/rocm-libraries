# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Per-edge GIR state: projected phase binds and derived per-Gen transfers.

The GIR knows nothing of LoopIR.  Lowering (``Lowering.loopir_to_gir``)
projects each edge's ``phase_bind`` once; ``gir.cfg_edit`` carries those binds
across CFG edits; and :func:`rederive_edge_state` derives everything else --
arm predicates, latch and loop-exit flags, per-Gen ``EdgeAttr``, phis -- from
the CFG and the stored binds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, MutableMapping


@dataclass(frozen=True)
class Absolute:
    """Phase bind: absolute generation expression / constant."""

    expr: Any


@dataclass(frozen=True)
class Relative:
    """Phase bind: loop-carried advance along an axis (a loop or a steady copy)."""

    axis: Any
    delta: int = 1


@dataclass(frozen=True)
class Identity:
    """Phase bind: no transfer on this gen for this edge."""


@dataclass
class EdgeSemantics:
    """The meaning of one CFG edge.

    ``phase_bind`` is **per-Gen** so decoupled PGRA/B need not stay in lockstep
    on the same structural edge; it and ``carried_axes`` are the LoopIR
    projection recorded by lowering.  ``pred`` (the terminator arm predicate; a
    tuple of negated arm predicates for a ``CondChain`` default), ``latch`` (a
    dominance back-edge) and ``exit`` (an edge leaving a natural loop) are
    derived from the CFG by :func:`rederive_edge_state` and never stated.

    Production passes never construct or edit this: they edit the CFG through
    ``gir.cfg_edit``, which moves or inherits the binds structurally.
    """

    pred: Any = None
    carried_axes: tuple = ()
    phase_bind: MutableMapping = field(default_factory=dict)
    latch: bool = False
    exit: bool = False
    #: Header of the loop this edge leaves (latch or exit), None when it leaves none.
    header: Any = None

    def copy(self) -> "EdgeSemantics":
        """A fresh edge with the same projected binds and no derived flags."""
        return EdgeSemantics(
            carried_axes=self.carried_axes, phase_bind=dict(self.phase_bind)
        )


@dataclass(frozen=True)
class Assign:
    value: Any


@dataclass(frozen=True)
class Advance:
    delta: int = 1


@dataclass
class EdgeAttr:
    """Derived per-Gen transfers on one CFG edge: Gen → Assign|Advance|Identity."""

    transfers: Mapping = field(default_factory=dict)

    def get(self, gen, default=None):
        return self.transfers.get(gen, default)


def _arms(term):
    """``(target, predicate)`` for every outgoing arm of a terminator, in order."""
    from .nodes import CondChain, CondGoto, terminator_targets

    if isinstance(term, CondGoto):
        return ((term.t_target, term.pred), (term.f_target, term.pred.negated()))
    if isinstance(term, CondChain):
        return (
            *((target, predicate) for predicate, target in term.arms),
            (
                term.default,
                tuple(predicate.negated() for predicate, _ in term.arms),
            ),
        )
    return tuple((target, None) for target in terminator_targets(term))


def _natural_loops(prog, back_edges):
    """{header: blocks of the natural loop} for every back-edge."""
    from .analyses.cfg import predecessors

    preds = predecessors(prog)
    loops = {}
    for edge in back_edges:
        body = loops.setdefault(edge.header, {edge.header})
        stack = [edge.src]
        while stack:
            label = stack.pop()
            if label in body:
                continue
            body.add(label)
            stack.extend(preds.get(label, ()))
    return loops


def cfg_edges(prog) -> dict:
    """``{(src, dst): arm predicate}`` for every CFG edge, in terminator order."""
    edges = {}
    for label, block in prog.blocks.items():
        for target, predicate in _arms(block.term):
            key = (label, target)
            if key in edges:
                raise RuntimeError(f"duplicate CFG edge {label}->{target}")
            edges[key] = predicate
    return edges


def derive_edge_flags(prog) -> dict:
    """Reconcile ``prog.edge_semantics`` with the CFG and derive its flags.

    The stored edge set must equal the CFG's edge set exactly: a pass that
    changed control flow without carrying the binds along is incomplete.  On
    every edge ``pred`` is the terminator arm's predicate, ``latch`` a dominance
    back-edge, and ``exit`` an edge from inside a natural loop to outside it.
    ``header`` names the loop a latch or an exit leaves, so the bind it owes can
    be read against what the bodies between that header and it already spent.
    """
    from .analysis import AnalysisManager
    from .analyses.cfg import BackEdges

    edges = cfg_edges(prog)
    stored = prog.edge_semantics
    if set(stored) != set(edges):
        raise RuntimeError(
            "edge semantics disagree with CFG: "
            f"missing={sorted(set(edges) - set(stored))}, "
            f"stale={sorted(set(stored) - set(edges))}"
        )
    back = AnalysisManager().get(BackEdges(), prog)
    loops = _natural_loops(prog, back)
    semantics = {}
    for (label, target), predicate in edges.items():
        meaning = stored[(label, target)]
        meaning.pred = predicate
        meaning.latch = back.is_back_edge(label, target)
        meaning.exit = any(
            label in body and target not in body for body in loops.values()
        )
        # The INNERMOST loop this edge leaves, so what it owes is read against the chain it
        # actually walked.  A latch leaves the loop it closes; an exit, the ones it steps out of.
        left = [header for header, body in loops.items()
                if label in body and (target not in body or back.is_back_edge(label, target))]
        meaning.header = min(left, key=lambda header: len(loops[header]), default=None)
        semantics[(label, target)] = meaning
    return semantics


def _spent_before_latch(edge_semantics: Mapping, gen, source, header) -> int:
    """Advance this gen already made on the way from `header` to `source`.

    The projection states a trip ONCE, on the body that closes the loop; the bodies between the
    header and it each state their own step as well.  Those steps are spent before the closing
    edge is taken, so what it still owes is the trip less them.  Derived from the edge set and
    the latch flags, both of which `derive_edge_flags` reads off the CFG.
    """
    forward = {}
    for (src, dst), meaning in edge_semantics.items():
        if not meaning.latch:
            forward.setdefault(src, []).append(dst)
    spent, seen = {header: 0}, [header]
    while seen:
        label = seen.pop()
        for dst in forward.get(label, ()):
            if dst in spent:
                continue
            bind = edge_semantics[(label, dst)].phase_bind.get(gen)
            if not isinstance(bind, Relative):
                continue
            spent[dst] = spent[label] + int(bind.delta)
            seen.append(dst)
    return spent.get(source, 0)


def trip_advance(prog, source, header, gens=None) -> int:
    """How far ONE trip of this loop advances -- the whole cycle, not just its closing edge.

    The latch states what it still OWES, the bodies before it having spent the rest, so anything
    re-framing a value across the back edge owes the sum of the two.  Reading the latch alone is
    the trip only while the loop is one block.
    """
    attrs = prog.edge_attrs.get((source, header))
    owed = getattr(attrs, "transfers", {})
    totals = [
        int(transfer.delta) + _spent_before_latch(
            prog.edge_semantics, gen, source, header)
        for gen, transfer in owed.items()
        if isinstance(transfer, Advance)
        and (gens is None or int(gen.id) in gens)
    ]
    return max(totals) if totals else 1


def derive_edge_attrs(edge_semantics: Mapping, gens: Mapping) -> dict:
    """Pure: EdgeSemantics × gens → complete per-Gen EdgeAttr per edge.

    A bind is keyed by the ``Gen`` it moves.  An absent bind is ``Identity``;
    any other bind type is a structural error, never a silent identity.

    An edge that LEAVES a copy chain -- the latch that wraps it, or an exit that steps out of
    it -- is bound to the span, and the bodies between the header and it have already spent part
    of that span.  So its advance is the span less what was spent, measured from the header the
    bind is stated against.  Composing the full span with the source's own phase instead counts
    those bodies twice, and the three exits of a three-copy chain then land three blocks apart
    when they all continue the same rotation by one.
    """
    out = {}
    for edge, semantics in edge_semantics.items():
        binds = semantics.phase_bind
        unknown = set(binds) - set(gens.values())
        if unknown:
            raise RuntimeError(
                f"{edge}: phase binds name gens the program does not own"
            )
        transfers = {}
        for gen in gens.values():
            bind = binds.get(gen)
            if bind is None or isinstance(bind, Identity):
                transfers[gen] = Identity()
            elif isinstance(bind, Absolute):
                transfers[gen] = Assign(int(bind.expr))
            elif isinstance(bind, Relative):
                delta = int(bind.delta)
                header = edge[1] if semantics.latch else semantics.header
                if (semantics.latch or semantics.exit) and header is not None:
                    delta -= _spent_before_latch(
                        edge_semantics, gen, edge[0], header)
                transfers[gen] = Advance(delta)
            else:
                raise TypeError(
                    f"{edge}: unknown phase bind {type(bind).__name__}"
                )
        out[edge] = EdgeAttr(transfers=transfers)
    return _forward_pins(out, gens)


def _forward_pins(out: dict, gens: Mapping) -> dict:
    """Carry a pin through a block that binds nothing for that Gen.

    A block its predecessors all enter at one absolute phase, and which states no bind of
    its own, leaves at that same phase: `Identity` is "this edge moves nothing", not "the
    phase is unknown here".  Without this a block inserted between a pin and its consumer
    -- a guard arm that only splits a path -- strands the pin, and the consumer is left
    with a relative edge and no origin.
    """
    sources = {}
    for source, target in out:
        sources.setdefault(target, []).append(source)
    changed = True
    while changed:
        changed = False
        for (source, _target), attr in out.items():
            for gen in gens.values():
                if not isinstance(attr.transfers.get(gen), Identity):
                    continue
                pins = {out[(before, source)].transfers.get(gen)
                        for before in sources.get(source, ())}
                pin = next(iter(pins)) if len(pins) == 1 else None
                if not isinstance(pin, Assign):
                    continue
                attr.transfers[gen] = Assign(pin.value)
                changed = True
    return out


def rederive_edge_state(prog):
    """Rebuild all derived edge state of ``prog``; the only writer of it.

    Keeps the projected phase binds, re-derives every edge's structural flags
    (:func:`derive_edge_flags`), per-Gen :class:`EdgeAttr`, and explicit join
    phis, then forces the transfer graph through the FrameMap fixpoint the
    contract consumes.
    """
    from .analysis import AnalysisManager
    from .analyses.cfg import predecessors
    from .analyses.frame_map import FrameMap
    from .nodes import GenPhi

    gens = getattr(prog, "gens", None) or {}
    semantics = derive_edge_flags(prog)
    attrs = derive_edge_attrs(semantics, gens)
    prog.edge_semantics = semantics
    prog.edge_attrs = attrs

    preds = predecessors(prog)
    latch_headers = {
        target
        for (_source, target), meaning in semantics.items()
        if meaning.latch
    }
    for label, block in prog.blocks.items():
        incoming_labels = tuple(preds.get(label, ()))
        if len(incoming_labels) < 2 and label not in latch_headers:
            block.phis = []
            continue
        phis = []
        for gen in gens.values():
            incoming = []
            for source in incoming_labels:
                transfer = attrs[(source, label)].get(gen)
                incoming.append((
                    source,
                    transfer.value if isinstance(transfer, Assign) else None,
                ))
            phis.append(GenPhi(gen=gen, incomings=tuple(incoming)))
        block.phis = phis

    AnalysisManager().get(FrameMap(), prog)
    prog.bump()
    return attrs
