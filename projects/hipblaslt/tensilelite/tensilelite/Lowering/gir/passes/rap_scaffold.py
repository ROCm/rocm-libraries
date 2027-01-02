# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
RapScaffoldPass -- applies TensileLite's RAP+PAP scaffold assumptions to GIR.

LoopIR -> GIR lowering (``RapPipeline``) stays 100% faithful to LoopIR:
- ``fill_pap_guard`` and ``reuse_pap_guard`` emit LoopIR's two-arm ``CondChain``
  (next reuse tile vs next resident group).
- ``reuse_guard`` emits LoopIR's two-arm loop latch (next reuse tile vs next
  resident group) with no fabricated ``reuse_pap_cold_load`` block.

This pass encodes ONLY the two TensileLite scaffold assumptions and derives
every transformation from GIR:

1. Single PAP prefetch site per tile copy: TensileLite's
   ``setupPrefetchAcrossPersistentLoads`` emits one PAP prefetch block per copy
   and handles the next-reuse vs next-fill distinction dynamically via
   ``rapNullResidentTdmDescriptor``.  When all arms of a ``PAP_GUARD``
   ``CondChain`` carry equivalent copy bodies converging on the same
   ``TILE_CLOSE``, fold them into one ``PAP_PREFETCH`` block guarded by a
   single ``CondGoto`` on the outer loop symbol.
2. Reuse copy shares ``setupNewTile``'s cold-load branch: TensileLite's
   ``RAP_IterN`` re-runs ``setupNewTile``, which tests
   ``PersistentPrefetchState == 0`` before ``SK_PrefetchPrimedMerge``
   (``reuse_setup``).  When fill has a ``PAP_COLD_LOAD`` and reuse does not,
   derive reuse's cold-load ``Move``s by filtering fill's ``PAP_COLD_LOAD`` to
   operands actually loaded by the reuse copy, and insert a
   ``PersistentPrefetchState``-guarded ``reuse_entry`` dispatcher between
   ``reuse_guard`` and ``reuse_setup``.
"""

from __future__ import annotations

from dataclasses import replace

from ..cfg_edit import CfgEdit
from ..nodes import (
    BlockRole,
    BlockRoleKind,
    Bound,
    CondChain,
    CondGoto,
    Goto,
    Mark,
    Move,
    Pred,
    blocks_for_role,
)
from .base import Pass


def _move_signature(block):
    """Structural signature of all ``Move``s in ``block`` for arm equivalence checks."""
    return tuple(
        (inst.op, inst.srcs, inst.dsts, inst.unit, inst.next_tile)
        for inst in block.body
        if isinstance(inst, Move)
    )


def _filter_moves_for_operands(body, keep_operands):
    """Derive reuse-copy cold moves by keeping only refs for ``keep_operands``."""
    out = []
    for inst in body:
        if not isinstance(inst, Move):
            continue
        srcs = tuple(ref for ref in inst.srcs if ref.tile.operand in keep_operands)
        dsts = tuple(ref for ref in inst.dsts if ref.tile.operand in keep_operands)
        if not srcs or not dsts:
            continue
        unit = tuple(m for m in inst.unit if m in keep_operands) if inst.unit else ()
        out.append(replace(inst, srcs=srcs, dsts=dsts, unit=unit))
    return out


class RapScaffoldPass(Pass):
    """Apply TensileLite's RAP+PAP scaffold assumptions using derived GIR transforms."""

    def run(self, prog, am):
        if not blocks_for_role(prog, BlockRoleKind.RAP_REUSE_GUARD):
            return
        self._fold_pap_guards(prog)
        self._insert_reuse_cold_entry(prog)

    @staticmethod
    def _fold_pap_guards(prog):
        guards = [
            blk for blk in blocks_for_role(prog, BlockRoleKind.PAP_GUARD)
            if isinstance(blk.term, CondChain) and len(blk.term.arms) >= 2
        ]
        if not guards:
            return
        with CfgEdit(prog) as cfg:
            for guard in guards:
                term = guard.term
                arm_targets = [target for _pred, target in term.arms]
                if not all(
                    t in prog.blocks
                    and prog.blocks[t].block_role.kind is BlockRoleKind.PAP_PREFETCH
                    and prog.blocks[t].term == Goto(term.default)
                    for t in arm_targets
                ):
                    continue
                sigs = [_move_signature(prog.blocks[t]) for t in arm_targets]
                if any(s != sigs[0] for s in sigs[1:]):
                    raise RuntimeError(
                        f"RapScaffoldPass: PAP_GUARD {guard.label!r} arms differ "
                        "and cannot be folded into one scaffold prefetch site"
                    )
                stem = (
                    guard.label[:-6] + "_prefetch"
                    if guard.label.endswith("_guard")
                    else "pap_prefetch"
                )
                first_moves = [
                    inst for inst in prog.blocks[arm_targets[0]].body
                    if isinstance(inst, Move)
                ]
                merged = cfg.add_block(
                    stem,
                    body=[Mark("phase_boundary", {"phase": stem}), *first_moves],
                    term=Goto(term.default),
                    block_role=BlockRole.pap_prefetch(variant=guard.block_role.variant),
                )
                # Keep the outer persistent loop symbol from the fallback arm so
                # frame_contract._outer_prefetch_guard recognises the guard.
                outer_sym = term.arms[-1][0].lhs
                merged_pred = Pred(outer_sym, ">", Bound(const=0))
                cfg.merge_arms(guard.label, arm_targets, merged.label, merged_pred)
                cfg.remove(arm_targets)
                cfg.place_before(term.default, (merged.label,))

    @staticmethod
    def _insert_reuse_cold_entry(prog):
        fill_colds = blocks_for_role(prog, BlockRoleKind.PAP_COLD_LOAD, variant=0)
        reuse_colds = blocks_for_role(prog, BlockRoleKind.PAP_COLD_LOAD, variant=1)
        reuse_setups = blocks_for_role(prog, BlockRoleKind.TILE_SETUP, variant=1)
        reuse_guards = blocks_for_role(prog, BlockRoleKind.RAP_REUSE_GUARD)
        if not (fill_colds and not reuse_colds and reuse_setups and reuse_guards):
            return
        fill_cold = fill_colds[0]
        reuse_setup = reuse_setups[0]
        reuse_guard = reuse_guards[0]

        # Derive operands loaded by the reuse copy directly from its GIR Moves.
        reuse_loaded = {
            ref.tile.operand
            for blk in prog.blocks.values()
            if int(blk.block_role.variant) == 1
            and blk.block_role.kind in (BlockRoleKind.PROLOGUE, BlockRoleKind.RAP_SECTION)
            for inst in blk.body
            if isinstance(inst, Move) and inst.op in ("tensor_load", "ds_load", "global_load")
            for ref in inst.dsts
        }
        reuse_cold_moves = _filter_moves_for_operands(fill_cold.body, reuse_loaded)
        if not reuse_cold_moves:
            return

        with CfgEdit(prog) as cfg:
            reuse_cold = cfg.add_block(
                "reuse_pap_cold_load",
                body=reuse_cold_moves,
                term=Goto(reuse_setup.label),
                block_role=BlockRole.pap_cold_load(variant=1),
            )
            reuse_entry = cfg.add_block(
                "reuse_entry",
                body=[],
                term=CondGoto(
                    Pred(
                        "PersistentPrefetchState",
                        "==",
                        Bound(const=0),
                        label="SK_PrefetchPrimedMerge",
                    ),
                    reuse_cold.label,
                    reuse_setup.label,
                ),
                block_role=BlockRole(BlockRoleKind.OTHER, variant=1),
            )
            cfg.retarget(reuse_guard.label, reuse_setup.label, reuse_entry.label)
            cfg.place_before(reuse_setup.label, (reuse_entry.label, reuse_cold.label))
