# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
SwapRegions -- physical-pointer swap placement, as a REAL forward
dataflow analysis over the GIR CFG.
"""

from __future__ import annotations

from ..nodes import (
    AbsolutePhase,
    BlockRoleKind,
    blocks_for_role,
    Mark,
    Move,
    RelativePhase,
)
from ..nodes import (
    copy_unit,
    descriptor_unit,
    first_shared_ref,
    read_operand,
    read_pointer_unit,
    Region,
    PendingMark,
    pin_steps,
    EARLIEST,
    MIDPOINT,
)
from .value_placement import RequiredValue, ValuePlacementSolver
from ..analysis import Analysis
from .trip_domains import TripDomains
from .cfg import BackEdges, reset_edges, successors
from ..edge_state import Advance


# The pointer value the scaffold establishes before the kernel body runs: both the TDM descriptor
# and LocalReadAddr are initialized to the first buffer.  A modeled fact, named rather than a bare
ENTRY_GENERATION = 0

# --------------------------------------------------------------------- hop access helpers
def _hop_access(prog, inst, hop):
    """`(unit, shared_ref)` if `inst` is a Move on `hop` ('ds_load'|'tensor_load'), else None.

 `unit` is the POINTER identity: on BOTH hops, the operands sharing one address register. One
 identity means one placement, so no emitter has to pick which swap carries a shared advance."""
    if not isinstance(inst, Move):
        return None
    if hop == "ds_load":
        op = read_operand(inst)
        if op is not None:
            return (read_pointer_unit(prog, op), first_shared_ref(inst.srcs))
    elif hop == "tensor_load":
        members, refs = copy_unit(inst)
        if members is not None:
            return (descriptor_unit(prog, members), refs[0])
    return None


def _ring_for_unit(prog, hop, unit):
    """The buffer ring depth for this (hop, unit) -- from the Gen a Ref names.

    One pointer carries one modulus, so grouped OPERANDS must rotate alike; within one operand
    the first ring still wins, as it always has.
    """
    first, byOperand = None, {}
    for blk in prog.blocks.values():
        for inst in blk.body:
            acc = _hop_access(prog, inst, hop)
            if acc is not None and acc[0] == unit:
                phase = acc[1].phase
                if isinstance(phase, RelativePhase):
                    g = phase.gen
                    first = max(1, g.ring) if first is None else first
                    byOperand.setdefault(
                        getattr(getattr(acc[1], "tile", None), "operand", None),
                        max(1, g.ring))
    if len(set(byOperand.values())) > 1:
        raise RuntimeError(
            "SwapRegions: the %s pointer %r is shared by operands with different ring depths %r, "
            "but one address register carries one modulus. Give them separate pointers, or equal "
            "LDS buffer counts." % (hop, unit, byOperand))
    return first if first is not None else 1


def _requirements(prog, blk, hop, unit, ring):
    """Ordered [(inst, required_generation)] for `blk`, in the BLOCK'S OWN chunk frame.

 A RelativePhase delta is normalized by the block's structural role basis.
 An absolute peel Ref names its generation outright."""
    if (
        hop == "tensor_load"
        and blk.block_role.kind is BlockRoleKind.PAP_PREFETCH
        and blocks_for_role(prog, BlockRoleKind.RAP_REUSE_GUARD)
    ):
        # Under RAP, PAP_PREFETCH runs after all current-tile reads/compute
        # finish, writes whichever LDS bank the TDM descriptor ended on, and
        # carries that bank into the next tile via papTdmSaveLdsBank/Restore.
        return []
    out = []
    for inst in blk.body:
        # A `buffer_pin` is a requirement with no access behind it: a conditionally-executed
        # successor uses the pointer, so the swap that serves it belongs on the common path.
        # One carrying a STEP instead is not a requirement at all: it is `pins`.
        if isinstance(inst, Mark) and inst.kind == "buffer_pin":
            if inst.at.get("hop") == hop and tuple(inst.at.get("unit") or ()) == tuple(unit) \
                    and inst.at.get("step") is None:
                out.append((inst, int(inst.at["gen"]) % ring))
            continue
        acc = _hop_access(prog, inst, hop)
        if acc is None or acc[0] != unit:
            continue
        ref = acc[1]
        if isinstance(ref.phase, RelativePhase):
            req = ref.phase.delta % ring
        elif isinstance(ref.phase, AbsolutePhase):
            req = ref.phase.value % ring
        else:
            continue                     # a ring-less access carries no pointer requirement
        out.append((inst, req))
    return out


def _units(prog, hop):
    """The distinct pointer identities on `hop`, in first-seen order."""
    units = []
    for blk in prog.blocks.values():
        for inst in blk.body:
            acc = _hop_access(prog, inst, hop)
            if acc is not None and acc[0] not in units:
                units.append(acc[0])
    return units


# --------------------------------------------------------------------- CFG edges
def _unemitted_edges(prog, headers=None):
    """Edges into a block NO BACKEND EMITS -- the only paths the placement problem may exclude.
 REPLACES `_loop_bypass_edges`, which recognised "a `CondGoto` whose taken side
 enters a loop header" and dropped the other side. Two things were wrong with that.

 The outer back-edge is left out as well: the tile setup rebuilds every pointer, so no
 placement has to bring one back to its first value.
 
    """
    return {(lab, s) for lab, targets in successors(prog).items() for s in targets
            if s in prog.blocks and prog.blocks[s].model_only} | reset_edges(prog)


def _unit_gens(prog, unit):
    """The Gens this pointer rotates: one per region of the operands it addresses."""
    members = set(unit) if isinstance(unit, tuple) else {unit}
    return {gen for (operand, _region), gen in prog.gens.items() if operand in members}


def _edge_delta(prog, src, dst, unit):
    """How far this pointer's frame shifts across `src`->`dst`, from the CANONICAL edge state.

    `EdgeAttr` is the one place the rotation of an edge is stated, and `FrameMap` is the fixpoint
    over it, so reading it here is what keeps this analysis and the frame the contract ships from
    being two derivations of one rule.  Deriving the shift from the blocks' chunk indices instead
    answers a different question -- which summation chunk a block's COPY fetches -- and the two
    stop agreeing the moment a loop body is unrolled into several copies.
    """
    attrs = prog.edge_attrs.get((src, dst))
    deltas = {int(transfer.delta)
              for gen, transfer in getattr(attrs, "transfers", {}).items()
              if gen in _unit_gens(prog, unit) and isinstance(transfer, Advance)}
    if len(deltas) > 1:
        raise RuntimeError(
            "SwapRegions: the %r pointer's gens rotate by %r on the edge %r->%r, but one address "
            "register carries one rotation. Give them separate pointers."
            % (unit, sorted(deltas), src, dst))
    # An Assign pins the target's phase outright, and the only blocks it comes from name their
    # own generation absolutely, so there is no shift between the two ends to express.
    return deltas.pop() if deltas else 0



def _edge_trips(prog, am):
    """`(src, dst) -> admitted trips`, or None when the program names no trip symbol.

    The CFG offers the walk every syntactic path; the frame graph says which of them a trip
    count actually takes.  Two arms written by different passes test the same symbol, so a
    path through one can be unreachable in the other, and a marker placed for it is placed
    for nothing.
    """
    try:
        domains = am.get(TripDomains(), prog)
    except Exception:
        return None
    if not domains.universe:
        return None
    return lambda src, dst: domains.live(src, dst)

def _tile_component_roots(prog, all_preds):
    """Independent tile-entry roots once ``reset_edges`` cut outer tile boundaries.

    Every non-RAP program has a single root (``prog.entry``).  Under RAP, the reuse
    tile's ``TILE_SETUP`` loses its incoming edge from ``RAP_REUSE_GUARD`` and starts
    its own independent component at ``ENTRY_GENERATION`` / chunk 0.
    """
    roots = []
    if prog.entry in prog.blocks:
        roots.append(prog.entry)
    for lab, blk in prog.blocks.items():
        if (
            lab not in roots
            and blk.block_role.kind in (BlockRoleKind.TILE_SETUP, BlockRoleKind.PAP_COLD_LOAD)
            and not all_preds.get(lab)
        ):
            roots.append(lab)
    return roots


def _reachable_nodes(root, all_succs):
    seen, stack = {root}, [root]
    while stack:
        cur = stack.pop()
        for nxt in all_succs.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


class SwapRegions(Analysis):
    def run(self, prog, am):
        back = am.get(BackEdges(), prog)
        succ = successors(prog)
        headers = {be.header for be in back}
        bypass = _unemitted_edges(prog, headers)

        # The FULL CFG the solver runs over: back edges INCLUDED (a loop-carried rotation is a real
        # edge and its def is the trip-bottom swap), edges into unemitted blocks excluded.
        all_preds = {lab: [] for lab in prog.blocks}
        all_succs = {lab: [] for lab in prog.blocks}
        for p, ss in succ.items():
            for t in ss:
                if (p, t) in bypass:
                    continue
                all_preds[t].append(p)
                all_succs[p].append(t)

        pending = []
        trips = _edge_trips(prog, am)
        for hop in ("ds_load", "tensor_load"):
            for unit in _units(prog, hop):
                pending += self._flow(prog, hop, unit, all_preds, all_succs, trips)
        return pending

    def _flow(self, prog, hop, unit, all_preds, all_succs, trips=None):
        """Place the swaps for ONE physical pointer, via the shared ValuePlacementSolver.

        This analysis owns only what is specific to this register -- which instructions access it,
        what generation each demands, how a value re-frames across an edge, and the ring modulus.
        WHERE the defs go is `value_placement`, so the rule cannot drift from GrIncrementRegions'.
        """
        ring = _ring_for_unit(prog, hop, unit)
        reqs = {lab: _requirements(prog, blk, hop, unit, ring)
                for lab, blk in prog.blocks.items()}
        if ring < 2 or not any(reqs.values()):
            return []                                  # in-place ring: the pointer never moves

        accesses = {lab: [RequiredValue(lab, inst, req) for inst, req in reqs[lab]]
                    for lab in prog.blocks}

        def on_conflict(kind, detail):
            blk, other, have, want = detail
            if kind == "join":
                raise RuntimeError(
                    f"SwapRegions: block {blk!r} is a JOIN whose predecessors leave the {hop} "
                    f"pointer for {unit!r} at different generations, so no single placement in "
                    f"{blk!r} is correct for both paths ({have!r} vs {want!r}) -- "
                    f"the critical edge must be split. "
                    f"Reported, not resolved by preferring a predecessor.")
            raise RuntimeError(
                f"SwapRegions: the {hop} pointer for {unit!r} must change from {have!r} to "
                f"{want!r} on the edge {blk!r}->{other!r}, but {blk!r} has other successors and "
                f"{other!r} has other predecessors, so neither end can host the swap without "
                f"executing it on a path that must not have it. Split the edge. "
                f"Reported, not resolved by preferring a side.")

        key = "operand" if hop == "ds_load" else "unit"
        all_pins = pin_steps(prog, "buffer_pin", unit, hop=hop)
        placed = []
        for root in _tile_component_roots(prog, all_preds):
            nodes = _reachable_nodes(root, all_succs)
            if not any(reqs[lab] for lab in nodes):
                continue
            sub_accesses = {lab: accesses[lab] for lab in nodes}
            sub_preds = {lab: [p for p in all_preds[lab] if p in nodes] for lab in nodes}
            sub_succs = {lab: [s for s in all_succs[lab] if s in nodes] for lab in nodes}
            sub_pins = {lab: step for lab, step in all_pins.items() if lab in nodes}
            solver = ValuePlacementSolver(
                sub_accesses, sub_preds, sub_succs,
                lambda a, b: _edge_delta(prog, a, b, unit),
                root, ENTRY_GENERATION, modulus=ring,
                pins=sub_pins,
                edge_trips=trips)
            placed.extend(solver.solve(on_conflict))
        # The Mark names the pointer the way its hop names pointers: a read swap belongs to an
        # operand (`operand`), a copy swap to the Phi movement (`unit`, a member tuple).  Carrying
        return [PendingMark(Mark("swap", {"hop": hop, "gen_from": pl.from_value,
                                          "gen_to": pl.to_value, key: unit,
                                          "steps": (pl.to_value - pl.from_value) % ring}),
                            Region(pl.block, after=pl.after, before=pl.before,
                                   policy=(MIDPOINT if hop == "ds_load" else EARLIEST)))
                for pl in placed]
