# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
EarlyExitPass (G1/G3) -- give the CFG the `T < M` entries the scaffold actually takes.
"""

from __future__ import annotations

from ..cfg_edit import CfgEdit
from ..nodes import BlockRoleKind, CondGoto, Pred, Bound, blocks_for_role
from .base import Pass


def _drain_chain(prog):
    """The drain block LABELS in step order, or () when there is no chain to enter partway into.

    A Program may label its blocks anything (hand-built fixtures use
    ``d0``/``d1``); ``BlockRole(DRAIN, index)`` owns the ordering.
    """
    return tuple(
        block.label
        for block in blocks_for_role(prog, BlockRoleKind.DRAIN)
    )


def _drain_entry(prog, label):
    """The CFG entry block for drain stage ``label``.

    When PAP guards a drain stage with a ``PAP_GUARD`` predecessor, branches
    into that stage land on the guard so the next-tile prefetch runs on every
    path into the stage (including ``T == 1`` short entries).
    """
    for candidate, blk in prog.blocks.items():
        if blk.block_role.kind is BlockRoleKind.PAP_GUARD:
            if isinstance(blk.term, CondGoto) and blk.term.f_target == label:
                return candidate
    return label


class EarlyExitPass(Pass):
    """See module docstring.  Adds the `T < M` entry edges; touches no body."""

    def run(self, prog, am):
        drains = _drain_chain(prog)
        M = len(drains)
        if M < 2:
            return                          # no partially-drained variant to enter
        first_entry = _drain_entry(prog, drains[0])
        with CfgEdit(prog) as cfg:
            for lab, blk in list(prog.blocks.items()):
                t = blk.term
                # only the peel-validity guard: a two-way branch whose false arm is the chain
                # head and whose taken arm is the steady loop.  Identified STRUCTURALLY
                # (targets), never by label
                if not isinstance(t, CondGoto) or t.f_target != first_entry:
                    continue
                if t.t_target == lab:
                    continue                # a back edge, not the entry guard
                # T == k (k < M) refines the T <= M fall-through: enter the chain
                # M-k stages down, skipping the peels the short trip never fills.
                cfg.refine_arm(lab, first_entry, tuple(
                    (Pred(lhs=t.pred.lhs, op="==", rhs=Bound(const=k)),
                     _drain_entry(prog, drains[M - k]))
                    for k in range(1, M)
                ))


