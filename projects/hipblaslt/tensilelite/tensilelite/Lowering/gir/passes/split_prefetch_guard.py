# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
SplitPrefetchGuardPass -- the peeled prefetch generation a short trip never consumes becomes its
own block, so the branch point is in the CFG rather than implied.
"""

from __future__ import annotations

from ..analyses.cfg import predecessors
from ..cfg_edit import CfgEdit
from ..nodes import (AbsolutePhase, BlockRole, BlockRoleKind, Bound, Mark, Mma, Move,
                     Pred, RelativePhase, blocks_for_role, copy_unit, first_shared_ref,
                     read_operand)
from .base import Pass
from .early_exit import _drain_chain
from .fold_short_path import folded
from .scaffold_map import _SCAFFOLD_LABEL


#: Only the last peeled generation is guardable; its BlockRole carries the generation.
_GUARDED_BLOCK, _SKIP_BLOCK, _JOIN_BLOCK = "prefetch_peel", "prefetch_skip", "prologue_join"
#: The second guard's arms, on the join's own edge into the steady loop.
_ENTRY_SKIP_BLOCK, _ENTRY_PEEL_BLOCK = "prefetch_skip_entry", "prefetch_entry"


def peel_generation(inst):
    """The peel generation a copy Move fetches, or None if `inst` is not a peel copy."""
    if not isinstance(inst, Move):
        return None
    members, dst_refs = copy_unit(inst)
    if members is None or not dst_refs:
        return None
    phase = dst_refs[0].phase
    if isinstance(phase, AbsolutePhase):
        return phase.value
    if isinstance(phase, RelativePhase):
        return phase.delta
    return None


def _copy_region(inst):
    """What tells one copy of a generation apart from its siblings: the source tile it walks."""
    return {coord for ref in inst.srcs for coord in ref.tile.coord}


def _reads_whole_generation(copies, body):
    """Does `body` read every buffer `copies` fill?

    A split descriptor walks several regions per generation and the join consumes only the first,
    so the rest are first read inside the loop -- where the short arm, which never filled them,
    still has to answer for the wait.
    """
    reads = {}
    for inst in body:
        operand = read_operand(inst)
        if operand is None:
            continue
        source = first_shared_ref(inst.srcs)
        if source is not None:
            reads.setdefault(operand, []).append(set(source.tile.coord))
    for inst in copies:
        members, _refs = copy_unit(inst)
        if members is None:
            continue
        region = _copy_region(inst)
        if not any(region <= seen
                   for operand in members for seen in reads.get(operand, ())):
            return False
    return True


def _guarded_generation(blk):
    """The last peel generation, when the block fills more than one; else None.

    Only the last is guardable: TensileLite's ladder tests one trip count, and a deeper peel needs
    the chain that #150 owns.  Under PAP chunk 0 lives in ``PAP_COLD_LOAD`` / ``PAP_PREFETCH``,
    so a peel-depth-2 prologue holds only generation 1.
    """
    gens = {g for g in (peel_generation(i) for i in blk.body) if g is not None}
    if len(gens) == 2:
        return max(gens)
    if gens == {1} and blk.block_role.count == 2:
        return 1
    return None


class SplitPrefetchGuardPass(Pass):
    """See module docstring.  Moves the last generation's copies -- and ONLY those -- into a
    guarded block; their `gr_increment` and copy-hop swaps stay on the path both arms take, so
    the two predecessors of the join leave the descriptor on the same chunk.
    """

    def run(self, prog, am):
        # A KEPT `T < M` arm is a second, scaffold-owned exit from the peel, and its unemitted
        # edges leave the placement solver free to route a value out and back through the guarded
        # block.  Only a folded program has the single peel exit this split assumes.
        if not folded(prog):
            return
        for entry in list(blocks_for_role(prog, BlockRoleKind.PROLOGUE)):
            self._split_prologue(prog, entry)

    def _split_prologue(self, prog, entry):
        gen = _guarded_generation(entry)
        if gen is None:
            return

        guarded = [i for i in entry.body if peel_generation(i) == gen]
        first = next(n for n, i in enumerate(entry.body) if peel_generation(i) == gen)
        keep = {id(i) for i in guarded}
        head, rest = entry.body[:first], [i for i in entry.body[first:] if id(i) not in keep]

        # THE ARMS DO NOT CONVERGE.  Pinning both to `gen` -- the chunk before the branch, the
        # buffer at the join -- says the skipped arm holds the generation it just skipped, so
        # every advance and every rotation placed afterwards rides on both arms and the short
        # trip reaches the tail one step past what it read.  The guarded copies already witness
        # the generation they fetch, on the chunk AND on the pointer, so the pins only repeated
        # it untruthfully; what the two arms leave is the solver's to read off the copies.

        # Taken == the short trip, which skips the generation -- the sense TensileLite's ladder uses.
        pred = Pred("T", "==", Bound(const=gen), _SCAFFOLD_LABEL["prefetch_guard"])
        with CfgEdit(prog) as cfg:
            # The join ends the prologue's LoopIR body: it takes over the terminator and the
            # prologue's handoff; the entry and both arms are interior to that body. When the
            # prologue head or tail has no actions of its own (e.g. PAP moved chunk-0 loads into
            # PAP_COLD_LOAD, or PLR == 0 left no trailing reads), anchor the empty block with a
            # guard_anchor so it keeps its own physical GirActionData identity and edges do not
            # collapse across it.
            has_head_act = any(
                isinstance(inst, (Move, Mma))
                or (isinstance(inst, Mark) and inst.kind == "guard_anchor")
                for inst in head
            )
            keep_head = head if has_head_act else [*head, Mark("guard_anchor", {})]
            join = cfg.split(entry.label, keep=keep_head, stem=_JOIN_BLOCK,
                             tail_body=rest or [Mark("guard_anchor", {})],
                             block_role=BlockRole.join(gen))
            # `role` names WHICH AGENTS run the block, and this guard is the scalar trip count:
            # every wave takes the same arm.  Narrowing it would read as a path some waves skip.
            # The skip arm carries no movement, but it is still a block of its own: an empty body
            # has no action to name it, so `_anchor_actions` forwards through it and nothing
            # downstream can say which GIR block a drain placed here belongs to. One anchor mark
            # gives it an identity.
            cfg.diamond(
                entry.label, pred,
                taken=dict(stem=_SKIP_BLOCK, body=[Mark("guard_anchor", {})],
                           block_role=BlockRole.prefetch_skip(gen)),
                fall_through=dict(stem=_GUARDED_BLOCK, body=guarded,
                                  block_role=BlockRole.prefetch_peel(gen, len(guarded))),
                join=join.label,
            )
            # The two arms merge at the join, so a buffer the join does not read is first read in
            # the loop -- with one predecessor carrying both arms' demands, and the strictest of
            # them is the short arm's, which filled fewer buffers. Without a drain chain to absorb
            # it there is nowhere else for that demand to go, so give the short arm an edge of its
            # own again on the way in: a block only it reaches is where its drain belongs.
            first_gen_copies = [i for i in head if peel_generation(i) is not None]
            if not first_gen_copies:
                # Under PAP, chunk-0 copies live in PAP_COLD_LOAD ahead of TILE_SETUP.
                preds = predecessors(prog)
                seen_b, stack_b = set(), list(preds.get(entry.label, ()))
                while stack_b:
                    lab = stack_b.pop()
                    if lab in seen_b or lab not in prog.blocks:
                        continue
                    seen_b.add(lab)
                    blk = prog.blocks[lab]
                    if blk.block_role.kind is BlockRoleKind.PAP_COLD_LOAD:
                        first_gen_copies.extend(
                            i for i in blk.body if peel_generation(i) is not None
                        )
                    elif blk.block_role.kind is BlockRoleKind.TILE_SETUP:
                        stack_b.extend(preds.get(lab, ()))
            if not _drain_chain(prog) and not _reads_whole_generation(
                    first_gen_copies, rest):
                cfg.diamond(
                    join.label, pred,
                    taken=dict(stem=_ENTRY_SKIP_BLOCK, body=[Mark("guard_anchor", {})],
                               block_role=BlockRole.prefetch_skip_entry(gen)),
                    fall_through=dict(stem=_ENTRY_PEEL_BLOCK,
                                      body=[Mark("guard_anchor", {})],
                                      block_role=BlockRole(BlockRoleKind.OTHER)),
                    join=join.term.target,
                )
