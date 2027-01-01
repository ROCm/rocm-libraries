# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build the GIR frame facts handed to StinkyTofu."""

from __future__ import annotations

from dataclasses import dataclass, field

from .analysis import AnalysisManager
from .analyses.frame_map import FrameMap
from .analyses.lds_buffers import LdsBufferIds
from .analyses.cfg import (
    BackEdges,
    NaturalLoops,
    outer_back_edges,
    predecessors,
    reachable,
    reset_edges,
    successors,
)
from .analyses.trip_domains import TripDomains
from .edge_state import Advance, Assign, Identity
from .emit_plan import plan_program
from .nodes import (
    AbsolutePhase,
    CondChain,
    CondGoto,
    frame_contract_basis,
    Move,
    RelativePhase,
    successor_labels,
)


# --- the facts ---------------------------------------------------------------


@dataclass(frozen=True)
class Generation:
    """A rotating buffer: how deep it is, where it enters, how far each trip advances it."""
    id: int
    ring: int
    entry: int = 0
    advance: int = 0


@dataclass(frozen=True)
class Action:
    """One schedulable unit, and the action whose position its block is pinned to."""
    id: int
    kind: str
    anchor: int


@dataclass(frozen=True)
class SharedAccess:
    """One shared-memory touch an action makes."""
    action: int
    is_write: bool
    operand: int               # id of the (operand, region) pair this touch names
    ring: int
    gen: int = -1              # -1 = not bound to a generation
    gdelta: int = 0
    absolute: int = -1         # -1 = the generation is relative, not pinned
    cross_agent: bool = False


@dataclass(frozen=True)
class Edge:
    """A generation's phase arriving at `dst` from `src`.

    `relative` distinguishes the two ways GIR states it: a `transfer` forwards the predecessor's
    phase shifted by `delta`, an `incoming` pins it to an absolute `value`.
    """
    dst: int
    src: int
    gen: int
    value: int
    relative: bool


@dataclass(frozen=True)
class Requires:
    """An edge is takeable only when `gen` carries one of `values`.

    The mirror of `Edge`: `incoming` ASSIGNS a phase on an edge, `requires` CONSTRAINS one. A
    guard generation records which arm of a correlated branch ran, so a consuming edge can refuse
    the arms that cannot reach it.  Absence of a record constrains nothing.
    """
    dst:    int
    src:    int
    gen:    int
    values: tuple


@dataclass
class Contract:
    generations: dict = field(default_factory=dict)
    actions: dict = field(default_factory=dict)
    accesses: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    requires: list = field(default_factory=list)


# --- deriving the facts from a program ---------------------------------------


def _shared_refs(action):
    """The shared-memory refs one action touches: a destination writes, a source reads."""
    source = action.source
    if not isinstance(source, Move):
        return ()
    return (tuple((ref, True) for ref in source.dsts if ref.tile.space == "shared")
            or tuple((ref, False) for ref in source.srcs if ref.tile.space == "shared"))


def _generations(prog) -> dict:
    """Every rotating buffer the program names, with its ring, entry phase and per-trip advance."""
    entries = {gen.id: 0 for gen in prog.gens.values()}
    advances = {gen.id: 0 for gen in prog.gens.values()}
    for edge, attrs in prog.edge_attrs.items():
        semantics = prog.edge_semantics.get(edge)
        for gen, transfer in attrs.transfers.items():
            if isinstance(transfer, Assign):
                entries[gen.id] = int(transfer.value) % max(1, gen.ring)
            elif isinstance(transfer, Advance) and semantics is not None \
                    and semantics.latch:
                advances[gen.id] = (
                    int(transfer.delta) % max(1, gen.ring)
                )
    return {
        gen.id: Generation(
            gen.id,
            max(1, int(gen.ring)),
            entries.get(gen.id, 0),
            advances.get(gen.id, 0),
        )
        for gen in prog.gens.values()
    }


def _term_preds(block):
    """Predicates tested by `block.term`, derived solely from the terminator AST."""
    term = block.term
    if isinstance(term, CondGoto):
        return (term.pred,)
    if isinstance(term, CondChain):
        return tuple(pred for pred, _target in term.arms)
    return ()


def _tile_succ(prog, resets):
    """`successors(prog)` with inter-tile `resets` removed."""
    return {
        lab: [s for s in ss if (lab, s) not in resets]
        for lab, ss in successors(prog).items()
    }


def _anchor_actions(prog, plans, label, first, seen=(), resets=None):
    """The action ids that stand for `label` on an incoming (`first`) or outgoing edge.

    The FIRST action is a block's canonical identity: ST scheduling may reorder physical
    instructions, so an outgoing frame must never depend on whichever action is emitted last.
    An empty block forwards the question to its neighbours. When `resets` is given, forwarding
    stops at those inter-tile edges so intra-tile guards do not bleed across a tile boundary.
    """
    if label in seen:
        return ()
    actions = plans.get(label, ())
    if actions:
        return (actions[0].action_id,)
    if resets is not None:
        if first:
            neighbours = _tile_succ(prog, resets).get(label, ())
        else:
            neighbours = tuple(
                p for p in predecessors(prog).get(label, ()) if (p, label) not in resets)
    else:
        neighbours = (
            successors(prog).get(label, ())
            if first
            else predecessors(prog).get(label, ())
        )
    out = set()
    for neighbour in neighbours:
        if neighbour in prog.blocks:
            out.update(
                _anchor_actions(prog, plans, neighbour, first, tuple(seen) + (label,),
                                resets=resets))
    return tuple(sorted(out))


def _region_of(operand, regions):
    """The one region a frame instance selects, or -1 for the whole operand.

    `frame_region_instances_of` already enumerates one instance per physical agent, so an instance
    names a single region. A MAY-set would have to widen every consumer, so refuse instead."""
    axes = [tuple(sorted(axis)) for axis in (regions or ())]
    if not axes:
        return -1
    if len(axes) > 1 or len(axes[0]) != 1:
        raise RuntimeError(
            "frame contract: operand %r selects %r, but one instance must name one region. "
            "Widen the contract to a region set rather than dropping the extra values."
            % (operand, axes))
    return int(axes[0][0])


def _gens_by_region(prog):
    """`(operand, region) -> gen id` from Program-owned generations."""
    return {
        (str(operand), int(region)): int(gen.id)
        for (operand, region), gen in prog.gens.items()
    }


def _storage_id(operand, region, storage_ids):
    """The id of one `(operand, region)` pair, allocated on first sight.

    Whether an operand is region-split is a property of `region_axes`, so a region of -1 and a
    concrete region never name the same operand and an id compared for equality says everything
    the pair did."""
    return storage_ids.setdefault((operand, region), len(storage_ids))


def _accesses_of(
    action,
    storage,
    distributed,
    by_region,
    storage_ids,
    basis=0,
):
    """Every shared touch of one action, one `SharedAccess` per frame-region instance.

    An instance names ITS OWN region's generation.  A `Ref` carries one `gen`, so a read spanning
    every region stamped them all with its own; a region whose reader and writer then sat on
    different generations had no rotation between them at all, which reads as a same-trip WAR
    against the write that recycles the very buffer being read."""
    out = []
    for ref, is_write in _shared_refs(action):
        operand = str(ref.tile.operand)
        relative = (
            ref.phase if isinstance(ref.phase, RelativePhase) else None
        )
        absolute = (
            ref.phase if isinstance(ref.phase, AbsolutePhase) else None
        )
        gen = None if relative is None else relative.gen
        for regions in storage.geometry.frame_region_instances_of(ref, is_write):
            region = _region_of(operand, regions)
            gen_id = -1 if gen is None else int(gen.id)
            if gen is not None and region >= 0:
                gen_id = by_region.get((operand, region), gen_id)
            out.append(SharedAccess(
                action=action.action_id,
                is_write=is_write,
                operand=_storage_id(operand, region, storage_ids),
                ring=max(1, int(storage.depth_of(ref.tile.operand))),
                gen=gen_id,
                gdelta=(
                    0 if relative is None else int(relative.delta)
                ) + int(basis),
                absolute=(
                    -1 if absolute is None else int(absolute.value)
                ),
                cross_agent=bool(distributed.get(ref.tile.operand))))
    return out


def _live_generations(prog, plans, accesses):
    """The buffer generations whose values can reach a physical shared-memory access.

    GIR edge state is deliberately complete, but the frame contract is an executable
    scheduling projection rather than a second CFG dump.  Carrying a dead generation into a
    terminal compute-only drain creates a frame transition with no shared-memory consumer and
    can perturb the scheduler.  Propagate uses backwards through canonical edge transfers so
    control-only forwarding blocks still carry every generation needed downstream.
    """
    owner = {
        action.action_id: label
        for label, block_actions in plans.items()
        for action in block_actions
    }
    live = {label: set() for label in prog.blocks}
    for access in accesses:
        label = owner.get(access.action)
        if label is not None and access.gen >= 0:
            live[label].add(int(access.gen))

    cfg_successors = successors(prog)
    changed = True
    while changed:
        changed = False
        for source in prog.blocks:
            before = len(live[source])
            for destination in cfg_successors.get(source, ()):
                if destination not in prog.blocks:
                    continue
                attrs = prog.edge_attrs.get((source, destination))
                if attrs is None:
                    continue
                transferable = {int(gen.id) for gen in attrs.transfers}
                live[source].update(live[destination] & transferable)
            changed |= len(live[source]) != before
    return live


def _compose_transfer(prev, step):
    """Compose two consecutive per-Gen edge transfers along a forwarding path."""
    if isinstance(step, Assign):
        return step
    if isinstance(step, Advance):
        if isinstance(prev, Assign):
            return Assign(int(prev.value) + int(step.delta))
        if isinstance(prev, Advance):
            return Advance(int(prev.delta) + int(step.delta))
        return step
    return prev


def _loop_carried_gens(prog, succ):
    """Gens that rotate across a cycle without being reset by an Assign.

    A Gen whose Advance edges lie only on acyclic paths (every cycle is cut by
    an Assign reset, as in a statically unrolled RAP section chain) has a
    unique static phase at every destination block and does not belong to an
    inner loop in StinkyTofu's CFG.
    """
    rotating = set()
    for gen in prog.gens.values():
        adv_edges = []
        adj = {}
        for src, dsts in succ.items():
            for dst in dsts:
                if dst not in prog.blocks:
                    continue
                attrs = prog.edge_attrs.get((src, dst))
                tr = attrs.transfers.get(gen, Identity()) if attrs is not None else Identity()
                if isinstance(tr, Assign):
                    continue
                adj.setdefault(src, []).append(dst)
                if isinstance(tr, Advance) and int(tr.delta) != 0:
                    adv_edges.append((src, dst))
        for src, dst in adv_edges:
            seen = set()
            stack = [dst]
            while stack:
                node = stack.pop()
                if node == src:
                    rotating.add(int(gen.id))
                    break
                if node in seen:
                    continue
                seen.add(node)
                stack.extend(adj.get(node, ()))
            if int(gen.id) in rotating:
                break
    return rotating


def _edges_of(prog, plans, live, am=None):
    """Project live canonical per-Gen edge transfers onto physical anchors.

    Walks across action-less forwarding blocks (such as ``tile_close``,
    ``tile_setup``, ``pap_guard``, or empty joins), composing their transfers
    and rebasing with the ACTUAL source and destination blocks' frame bases.
    """
    out = set()
    succ = successors(prog)
    all_gens = tuple(prog.gens.values())
    loop_carried = _loop_carried_gens(prog, succ)
    frame_map = (am if am is not None else AnalysisManager()).get(FrameMap(), prog)
    for source_label, source_actions in plans.items():
        if not source_actions:
            continue
        source_anchor = int(source_actions[0].action_id)
        source_basis = frame_contract_basis(prog, prog.blocks[source_label])
        # BFS/DFS through action-less blocks, composing transfers per Gen.
        start_state = {gen: Identity() for gen in all_gens}
        stack = [(source_label, start_state, (source_label,))]
        while stack:
            cur, state, path = stack.pop()
            for nxt in succ.get(cur, ()):
                if nxt not in prog.blocks:
                    continue
                attrs = prog.edge_attrs.get((cur, nxt))
                transfers = attrs.transfers if attrs is not None else {}
                composed = {
                    gen: _compose_transfer(state[gen], transfers.get(gen, Identity()))
                    for gen in all_gens
                }
                dst_actions = plans.get(nxt, ())
                if dst_actions:
                    destination_anchor = int(dst_actions[0].action_id)
                    destination_basis = frame_contract_basis(prog, prog.blocks[nxt])
                    live_here = live.get(nxt, ())
                    for gen, transfer in composed.items():
                        if int(gen.id) not in live_here:
                            continue
                        if isinstance(transfer, Assign):
                            value, relative = (
                                int(transfer.value) - destination_basis,
                                False,
                            )
                        elif isinstance(transfer, Advance):
                            if int(gen.id) not in loop_carried:
                                dst_phases = {
                                    f.of(int(gen.id))
                                    for f in frame_map.frames(nxt)
                                }
                                if len(dst_phases) == 1:
                                    value, relative = (
                                        next(iter(dst_phases)) - destination_basis,
                                        False,
                                    )
                                else:
                                    value, relative = (
                                        int(transfer.delta)
                                        + source_basis
                                        - destination_basis,
                                        True,
                                    )
                            else:
                                value, relative = (
                                    int(transfer.delta)
                                    + source_basis
                                    - destination_basis,
                                    True,
                                )
                        elif source_basis != destination_basis:
                            if int(gen.id) not in loop_carried:
                                dst_phases = {
                                    f.of(int(gen.id))
                                    for f in frame_map.frames(nxt)
                                }
                                if len(dst_phases) == 1:
                                    value, relative = (
                                        next(iter(dst_phases)) - destination_basis,
                                        False,
                                    )
                                else:
                                    value, relative = (
                                        source_basis - destination_basis,
                                        True,
                                    )
                            else:
                                value, relative = (
                                    source_basis - destination_basis,
                                    True,
                                )
                        else:
                            continue
                        out.add(Edge(
                            destination_anchor,
                            source_anchor,
                            int(gen.id),
                            value % max(1, int(gen.ring)),
                            relative,
                        ))
                elif nxt not in path:
                    stack.append((nxt, composed, path + (nxt,)))
    return sorted(out, key=lambda e: (e.relative, e.dst, e.src, e.gen, e.value))


#: A guard generation is not a buffer -- it never rotates, and 0 means the arm is undecided.
GUARD_UNDECIDED = 0


def _reachable_without(prog, blocked):
    """Blocks some execution reaches from the entry without running `blocked`.

    Every block, when the program names no entry: without one nothing is proven unreachable.
    """
    if prog.entry not in prog.blocks:
        return set(prog.blocks)
    succ = successors(prog)
    seen, stack = set(), [prog.entry]
    while stack:
        label = stack.pop()
        if label in seen or label == blocked:
            continue
        seen.add(label)
        stack.extend(succ.get(label, ()))
    return seen


def _guards_of(prog, plans, domains, first_free_gen, resets):
    """Guard generations for the branches whose ARM CHOICE some later edge can refuse.

    A branch whose arms all reach every consumer carries no information, so it gets no generation;
    allocating one per correlated branch is what lets the passes that build them stay ignorant of
    each other -- they agree on a generation id, never on a predicate. An edge refuses an arm when
    that arm's trips cannot take it AND still finish the program, so a branch choice constrains
    every later edge, loop entry, back edge and exit alike, by the one rule.
    """
    tile_succ = _tile_succ(prog, resets)

    # Frames are carried for consumers, so an edge reaching none consumes nothing and tells no
    # arm apart. Leaving the program is exactly that, and so is any other dead end.
    # The end of a tile is one too: every arm choice is forgotten on the way into the next.
    downstream = reachable(prog, lambda _p: tile_succ)
    acting = {lab for lab in prog.blocks if plans.get(lab)}

    def serves(label):
        return bool(({label} | set(downstream.get(label, ()))) & acting)

    def arms_of(label):
        return [(target, domains.admits(label, target))
                for target in dict.fromkeys(tile_succ.get(label, ())) if serves(target)]

    everywhere = [(lab, arms_of(lab)) for lab in prog.blocks]
    consuming = [(src, dst, domains.live(src, dst))
                 for src in prog.blocks
                 for dst in dict.fromkeys(tile_succ.get(src, ())) if serves(dst)]

    generations, incomings, requires = {}, [], []
    for label, arms in everywhere:
        if len(arms) < 2 or all(d == domains.universe for _t, d in arms):
            continue
        # Only worth a generation if some later edge can actually be reached by an arm it
        # REFUSES and also by an arm (or bypass) it ADMITS. Checking per-arm reachability avoids
        # allocating dead guards for arms whose CFG paths never converge at `src`.
        arm_reach = {t: {t} | set(downstream.get(t, ())) for t, _d in arms}
        bypass = _reachable_without(prog, label)
        direct_edges = {(label, t) for t, _d in arms}
        refusers = [
            (src, dst, edge) for src, dst, edge in consuming
            if (src, dst) not in direct_edges
            and any(src in arm_reach[t] and not (d & edge) for t, d in arms)
            and (src in bypass or any(src in arm_reach[t] and (d & edge) for t, d in arms))
        ]
        if not refusers:
            continue
        gen_id = first_free_gen + len(generations)
        generations[label] = (gen_id, arms)
        for index, (target, _domain) in enumerate(arms, start=1):
            for source in _anchor_actions(prog, plans, label, False, resets=resets):
                for destination in _anchor_actions(prog, plans, target, True, resets=resets):
                    incomings.append(Edge(int(destination), int(source), gen_id, index, False))
                    # The source is undecided before its first branch. If this edge is revisited
                    # after an arm value has propagated around the CFG, only that same arm may
                    # take it. This is a general guard rule; scaffold labels play no role here.
                    requires.append(Requires(
                        int(destination), int(source), gen_id,
                        (GUARD_UNDECIDED, index)))
        # `undecided` says the branch has not run yet, so a source reachable only THROUGH it
        # cannot be in that state; only one reachable around it keeps the value.
        for src, dst, edge in refusers:
            allowed = tuple(sorted(
                ([GUARD_UNDECIDED] if src in bypass else [])
                + [i for i, (_t, d) in enumerate(arms, start=1) if d & edge]))
            for source in _anchor_actions(prog, plans, src, False, resets=resets):
                for destination in _anchor_actions(prog, plans, dst, True, resets=resets):
                    requires.append(Requires(int(destination), int(source), gen_id, allowed))
    guard_gens = {gen_id: Generation(gen_id, len(arms) + 1, GUARD_UNDECIDED, 0)
                  for gen_id, arms in generations.values()}
    return guard_gens, incomings, requires


def _one_way_cycle(prog, outer_edges, analyses=None):
    """The inner loop's block cycle, when the CFG makes it a straight line, header first.

    Read off the BRANCHING alone: a step is the only way out of its source and the only way into
    its destination, and the walk closes on the header.  Nothing asks what a block CONTAINS, so
    two blocks that merely resemble each other are still two states, and a body that branches
    part-way is not a chain -- its state space is not the one below.
    """
    am = analyses if analyses is not None else AnalysisManager()
    back = am.get(BackEdges(), prog)
    loops = am.get(NaturalLoops(), prog)
    preds = predecessors(prog)
    succ = successors(prog)
    for edge in back:
        header, latch = edge.header, edge.src
        if header not in prog.blocks or latch not in prog.blocks:
            continue
        if (latch, header) in outer_edges:
            continue
        chain, label = [header], header
        members = loops.body(header)
        while label != latch:
            # "Only way out" means only way out THAT STAYS IN THE LOOP: a successor outside
            # the loop is leaving, even when an outer loop brings it back to the header later.
            out = [s for s in succ.get(label, ()) if s in members]
            if len(out) != 1 or out[0] in chain or len(preds.get(out[0], ())) != 1:
                chain = []
                break
            chain.append(out[0])
            label = out[0]
        if len(chain) > 1 and header in successor_labels(prog.blocks[latch]):
            return chain
    return []


def _steady_copy_guard(prog, plans, gen_id, outer_edges, analyses=None):
    """One-way control state for an unrolled copy chain.

    State 0 is the ONE-TIME entry into the header; state 1 is the header reached by wrapping.
    The frame graph is finite, so without that distinction those two are one node, and a fence
    that has to tell them apart is placed against a state space missing a state.
    """
    chain = _one_way_cycle(prog, outer_edges, analyses=analyses)
    if len(chain) <= 1:
        return {}, [], []

    incomings, requires = [], []
    preds = predecessors(prog)

    def edge(source_label, destination_label, source_values, destination_value):
        if destination_label not in successor_labels(prog.blocks[source_label]):
            return
        for source in _anchor_actions(prog, plans, source_label, False):
            for destination in _anchor_actions(prog, plans, destination_label, True):
                incomings.append(
                    Edge(int(destination), int(source), gen_id, int(destination_value), False))
                requires.append(
                    Requires(int(destination), int(source), gen_id,
                             tuple(int(value) for value in source_values)))

    first = chain[0]
    for predecessor in preds.get(first, ()):
        if predecessor not in chain:
            edge(predecessor, first, (0,), 0)
    for index, source in enumerate(chain[:-1]):
        edge(source, chain[index + 1], (0, 1) if index == 0 else (index + 1,), index + 2)
    edge(chain[-1], first, (len(chain),), 1)
    return {gen_id: Generation(gen_id, len(chain) + 1, 0, 0)}, incomings, requires


def _outer_prefetch_guard(prog, plans, resets, gen_id):
    """Correlate an outer-loop prefetch branch with the outer loop's back-edge and preheaders.

    Derived purely from CFG structure and terminator predicates (no block roles or names):
      - Preheaders: acting blocks with a non-reset edge into an outer-loop header.
      - Outer prefetch guards: interior `CondGoto` blocks testing an outer-latch symbol whose
        taken arm is an acting block leading directly to the fallthrough target.
      - When the two arms reconverge at an acting block before the outer latch, emit a 3-state
        guard (0=entry, 1=primed, 2=last-tile) correlating the taken arm with the back-edge and
        keeping preheaders at entry state 0.
      - When the two arms reconverge at an action-less close block directly into the outer latch,
        prune impossible transitions back into preheaders (from primed arms) and into either
        headers or preheaders (from unprimed fallthrough guards).
    """
    if not resets:
        return {}, [], []
    succ = successors(prog)
    preds = predecessors(prog)
    outer_latches = {src for src, _dst in resets}
    outer_headers = {dst for _src, dst in resets}

    # An outer header may either be reached directly by a cold preheader
    # (`cold -> header`, as in `fill_pap_cold_load -> fill_setup`) OR be an
    # action-less entry dispatcher branching around a cold preheader
    # (`header -> {cold -> setup, setup}`, as in `reuse_entry`).
    effective_headers = set(outer_headers)
    for header in outer_headers:
        if not plans.get(header):
            header_succs = set(succ.get(header, ()))
            for s in header_succs:
                if not plans.get(s) or any(
                    p in header_succs and plans.get(p) for p in preds.get(s, ())
                ):
                    effective_headers.add(s)

    preheader_pairs = [
        (cold, header)
        for header in sorted(effective_headers)
        for cold in preds.get(header, ())
        if (cold, header) not in resets
        and cold not in outer_latches
        and plans.get(cold)
    ]
    if not preheader_pairs:
        return {}, [], []

    outer_syms = {
        pred.lhs
        for latch in outer_latches
        for pred in _term_preds(prog.blocks[latch])
        if pred.lhs
    }
    guards = []
    for label, blk in prog.blocks.items():
        if label == prog.entry or label in outer_latches:
            continue
        term = blk.term
        if not isinstance(term, CondGoto) or term.pred.lhs not in outer_syms:
            continue
        t_target, f_target = term.t_target, term.f_target
        if (t_target in prog.blocks and f_target in prog.blocks
                and plans.get(t_target) and f_target in succ.get(t_target, ())):
            guards.append((label, t_target, f_target))
    if not guards:
        return {}, [], []

    cold_anchors = set()
    setup_anchors = set()
    for cold, header in preheader_pairs:
        cold_anchors.update(_anchor_actions(prog, plans, cold, True))
        setup_anchors.update(_anchor_actions(prog, plans, header, True))
    if not (cold_anchors and setup_anchors):
        return {}, [], []

    # Reconvergent acting join (e.g. a trailing drain after the prefetch diamond).
    if len(guards) == 1 and plans.get(guards[0][2]):
        guard_label, pref_label, join_label = guards[0]
        pref_anchors = _anchor_actions(prog, plans, pref_label, False)
        guard_anchors = _anchor_actions(prog, plans, guard_label, False)
        join_in = _anchor_actions(prog, plans, join_label, True)
        join_out = _anchor_actions(prog, plans, join_label, False)
        if not (pref_anchors and guard_anchors and join_in and join_out):
            return {}, [], []
        incomings, requires = [], []
        for src in pref_anchors:
            for dst in join_in:
                incomings.append(Edge(int(dst), int(src), gen_id, 1, False))
        for src in guard_anchors:
            for dst in join_in:
                incomings.append(Edge(int(dst), int(src), gen_id, 2, False))
        for src in join_out:
            for dst in sorted(setup_anchors):
                requires.append(Requires(int(dst), int(src), gen_id, (1,)))
                incomings.append(Edge(int(dst), int(src), gen_id, 0, False))
            for dst in sorted(cold_anchors):
                requires.append(Requires(int(dst), int(src), gen_id, (0,)))
        return {gen_id: Generation(gen_id, 3, GUARD_UNDECIDED, 0)}, incomings, requires

    # Direct latch exit (no acting block between the prefetch diamond and the outer latch).
    pref_anchors = set()
    guard_anchors = set()
    for guard_label, pref_label, _join_label in guards:
        pref_anchors.update(_anchor_actions(prog, plans, pref_label, False))
        guard_anchors.update(_anchor_actions(prog, plans, guard_label, False))
    if not (pref_anchors and guard_anchors):
        return {}, [], []
    requires = []
    for src in sorted(pref_anchors):
        for dst in sorted(cold_anchors):
            requires.append(Requires(int(dst), int(src), gen_id, (1,)))
    for src in sorted(guard_anchors):
        for dst in sorted(setup_anchors | cold_anchors):
            requires.append(Requires(int(dst), int(src), gen_id, (1,)))
    return {gen_id: Generation(gen_id, 2, GUARD_UNDECIDED, 0)}, [], requires


def _tile_resets(prog, plans, control_gens, resets):
    """Every control state back to its entry value on the edge into the next tile.

    A control generation says which arm this tile took, or which copy it is in.  Left alone it
    would arrive in the next tile still decided, and refuse the paths that tile can take.
    """
    if not control_gens or not resets:
        return []
    out = set()
    for close, setup in resets:
        for source in _anchor_actions(prog, plans, close, False):
            for destination in _anchor_actions(prog, plans, setup, True):
                out.update(
                    Edge(int(destination), int(source), gen.id, gen.entry, False)
                    for gen in control_gens.values())
    return sorted(out, key=lambda e: (e.dst, e.src, e.gen))


def build_contract(prog) -> Contract:
    """The frame facts of `prog`, with no GIR CFG topology in them."""
    analyses = AnalysisManager()
    storage = analyses.get(LdsBufferIds(), prog)
    if storage.unresolved:
        raise RuntimeError("frame contract: unresolved shared references %r"
                           % (storage.unresolved[:4],))
    plans = plan_program(prog)

    anchors = {action.action_id: block_actions[0].action_id
               for block_actions in plans.values() if block_actions
               for action in block_actions}

    distributed = prog.meta.get("agent_distributed", {}) or {}
    by_region = _gens_by_region(prog)
    storage_ids = {}
    contract = Contract(generations=_generations(prog))
    for label, block_actions in plans.items():
        for action in block_actions:
            contract.actions[action.action_id] = Action(
                action.action_id, action.kind, anchors[action.action_id])
            contract.accesses.extend(
                _accesses_of(
                    action,
                    storage,
                    distributed,
                    by_region,
                    storage_ids,
                    frame_contract_basis(prog, prog.blocks[label]),
                ))
    live = _live_generations(prog, plans, contract.accesses)
    contract.edges = _edges_of(prog, plans, live, am=analyses)
    domains = analyses.get(TripDomains(), prog)
    outer_edges = outer_back_edges(prog, analyses)
    resets = reset_edges(prog, analyses)
    first_free = max(contract.generations, default=-1) + 1
    guard_gens, guard_incomings, guard_requires = _guards_of(
        prog, plans, domains, first_free, resets)
    contract.generations.update(guard_gens)
    contract.edges = list(contract.edges) + guard_incomings
    contract.requires = guard_requires
    chain_gens, chain_incomings, chain_requires = _steady_copy_guard(
        prog, plans, max(contract.generations, default=-1) + 1, outer_edges, analyses=analyses)
    contract.generations.update(chain_gens)
    pap_gens, pap_incomings, pap_requires = _outer_prefetch_guard(
        prog, plans, resets, max(contract.generations, default=-1) + 1)
    contract.generations.update(pap_gens)
    contract.edges = (list(contract.edges) + chain_incomings + pap_incomings
                      + _tile_resets(prog, plans, {**guard_gens, **chain_gens}, resets))
    contract.requires = list(contract.requires) + chain_requires + pap_requires
    return contract


def install_frame_contract(prog, st_module):
    """Hand the contract to StinkyTofu as a STRUCT -- the one call the kernel writer makes.

    Only what belongs to no instruction travels: the generation table, the phi edges and the guard
    constraints.  Actions and the storage they touch ride on the instructions, and nothing is
    encoded, so there is no text format for a writer and a reader to disagree about.
    """
    from rocisa import GirFrameContract

    contract = build_contract(prog)
    out = GirFrameContract()
    for generation in sorted(contract.generations.values(), key=lambda g: g.id):
        out.addGeneration(id=generation.id, ring=generation.ring, entry=generation.entry)
    for edge in contract.edges:
        out.addIncoming(dst=edge.dst, src=edge.src, gen=edge.gen, value=edge.value,
                        relative=edge.relative)
    for need in contract.requires:
        out.addRequires(dst=need.dst, src=need.src, gen=need.gen, values=list(need.values))
    st_module.setGirFrameContract(out)
    return contract
