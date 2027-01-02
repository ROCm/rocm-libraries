# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
FoldShortPathPass -- merge the `T < M` arm's value order into the emitted prologue/drain scaffold,
then remove the arm.
"""

from __future__ import annotations

from ..cfg_edit import CfgEdit
from ..nodes import EXIT, BlockRoleKind, CondGoto, Goto, Mma, Move


def _register_slots(refs):
    return {(r.tile.operand, getattr(r, "group", None), r.slot)
            for r in (refs or ()) if r.tile.space == "register"}


def _reads_own_value(body, producer, producer_pos, consumer_pos):
    """Does a wmma between `producer` and its WAR consumer read what `producer` delivers?"""
    if not isinstance(producer, Move):
        return False
    delivered = _register_slots(producer.dsts)
    if not delivered:
        return False
    return any(isinstance(node, Mma) and _register_slots(node.srcs) & delivered
               for node in body[producer_pos + 1:consumer_pos + 1])
from ..analyses.short_path import ShortPathFold, FOLD, SPLIT, UNSOUND, NA, VACUOUS
from .base import Pass


def folded(prog) -> bool:
    """Did the `T < M` arm get folded into the shared prologue/drain path?

    The question a consumer must ASK rather than assume.  True also when there was no arm to begin
    with (M == 0): the shared shape is then trivially what the Program has."""
    return not any(
        block.block_role.kind is BlockRoleKind.SHORT
        for block in prog.blocks.values()
    )


class FoldShortPathPass(Pass):
    """See module docstring.  The short arm is the value-order authority; this pass first transfers
    any ordering constraints exposed by the def-use proof, then deletes its blocks and retargets
    the CFG to the physical scaffold."""

    def run(self, prog, am):
        v = am.get(ShortPathFold(), prog)
        if v.verdict == NA:
            return

        # A SPLIT is not a kernel rejection: it is the proof identifying an early folded-path write
        # and every old-value consumer that write crossed. Transfer those exact constraints into
        # the drain bodies, then rerun the independent value proof before deleting the arm.
        limit = 1 + sum(len(block.body) for block in prog.blocks.values())
        for _round in range(limit):
            if v.verdict != SPLIT or not self._merge_short_ordering(prog, v):
                break
            am.invalidate()
            v = am.get(ShortPathFold(), prog)
        else:
            raise RuntimeError("short-path ordering merge did not converge")

        if v.verdict == UNSOUND:
            # EVERY unserved consumer, not just the first: which OPERANDS are unserved is the whole
            # diagnosis: A and B can be served while the MX scales are not.
            worst = "".join("      %r\n" % (u,) for u in (v.unbound or ())[:8])
            raise RuntimeError(
                f"the `T < M` path cannot be emitted in EITHER shape: {v.reason}.\n"
                f"  unserved consumers ({len(v.unbound or ())}):\n{worst}"
                f"  shape: peel_depth={max((b.block_role.count for b in prog.blocks.values() if b.block_role.kind is BlockRoleKind.PROLOGUE), default=0)!r} "
                f"inner_order={tuple(prog.meta.get('inner_axis_order') or ())} "
                f"mma_inputs={tuple(prog.meta.get('mma_inputs') or ())}\n"
                f"Folding would hide it behind a path that happens to work; emitting the arm would "
                f"ship known-broken code.  Fix the arm (it is built by `emit.build_ir`, not here) -- "
                f" for the two ways this has happened.")

        self._fold_arm(prog, v)

    @staticmethod
    def _merge_short_ordering(prog, verdict):
        """Sink each proven early write after its last old-value consumer.

        `ShortPathFold` supplies concrete producer/consumer nodes from the failed value pairs, so
        this transformation does not reconstruct logical values from register names or read
        metadata.  That distinction matters for a carrier read which fills several logical units:
        the next chunk has the same within-chunk coordinates but is still a different value.
        """
        by_block = {}
        for ordering in verdict.ordering:
            block = prog.blocks.get(ordering.block)
            if block is None:
                continue
            positions = {id(node): pos for pos, node in enumerate(block.body)}
            producer_pos = positions.get(id(ordering.producer))
            consumer_pos = positions.get(id(ordering.consumer))
            if producer_pos is None or consumer_pos is None or producer_pos >= consumer_pos:
                continue
            by_block.setdefault(ordering.block, []).append(
                (producer_pos, consumer_pos, ordering.producer, ordering.consumer))

        changed = False
        for label, constraints in by_block.items():
            block = prog.blocks[label]
            positions = {id(node): pos for pos, node in enumerate(block.body)}
            latest = {}
            for producer_pos, consumer_pos, producer, consumer in constraints:
                # WAR DEFERRAL MUST NOT BREAK RAW.  Moving the refill past a wmma that reads the
                # value this very read delivers leaves that wmma on the previous generation.
                if (prog.meta.get("vgpr_subdivided")
                        and _reads_own_value(block.body, producer, producer_pos, consumer_pos)):
                    continue
                prior = latest.get(id(producer))
                if prior is None or positions[id(prior)] < consumer_pos:
                    latest[id(producer)] = consumer

            movers = set(latest)
            after = {}
            for producer_id, consumer in latest.items():
                producer = next(node for node in block.body if id(node) == producer_id)
                after.setdefault(id(consumer), []).append(producer)
            for nodes in after.values():
                nodes.sort(key=lambda node: positions[id(node)])

            merged = []
            for node in block.body:
                if id(node) not in movers:
                    merged.append(node)
                merged.extend(after.get(id(node), ()))
            if any(left is not right for left, right in zip(block.body, merged)):
                block.body[:] = merged
                changed = True

        if changed:
            prog.bump()
        return changed

    def _fold_arm(self, prog, v):
        """FOLD/VACUOUS: rewire every edge into the short arm, then drop its blocks."""
        from .early_exit import _drain_entry

        assert v.verdict in (FOLD, SPLIT, VACUOUS), v.verdict
        short = set(v.short_blocks)
        first_drain = (
            _drain_entry(prog, v.folded_blocks[1])
            if len(v.folded_blocks) > 1 else EXIT
        )

        # The folded edge's frame is the source block's: rederivation projects it from the
        # source's LoopIR binding, whichever block the edge now lands on.
        with CfgEdit(prog) as cfg:
            for lab, blk in list(prog.blocks.items()):
                if lab in short:
                    continue
                t = blk.term
                if isinstance(t, CondGoto) and t.f_target in short:
                    cfg.retarget(lab, t.f_target, first_drain)
                elif isinstance(t, Goto) and t.target in short:
                    cfg.retarget(lab, t.target, first_drain)
            cfg.remove(short)


