# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""High-level CFG edits for GIR passes.

A pass changes control flow only through :class:`CfgEdit`: it adds, splits,
retargets, branches, refines and removes blocks, stating predicates and
targets and nothing else.  The projected phase binds already on
``Program.edge_semantics`` follow the edges structurally:

* an edge that moves (:meth:`CfgEdit.retarget`, :meth:`CfgEdit.split`) keeps
  its binds;
* an edge that is partitioned into several arms (:meth:`CfgEdit.refine_arm`,
  :meth:`CfgEdit.diamond`) gives each arm a copy of its binds;
* an edge inside a block that was carved up (``split``'s fall-through, the
  arms' way out of a ``diamond``) transfers nothing.

Derived state -- arm predicates, latch/exit flags, per-Gen ``EdgeAttr``, phis
-- is never written here; the edit session ends with
:func:`rederive_edge_state`, which recomputes all of it.
"""

from __future__ import annotations

from .edge_state import EdgeSemantics, rederive_edge_state
from .nodes import (
    Block,
    BlockRole,
    CondChain,
    CondGoto,
    Goto,
    terminator_targets,
)


class CfgEdit:
    """One CFG edit session over ``prog``; use as a context manager.

    ``with CfgEdit(prog) as cfg: ...`` applies the edits and, if any were made,
    rederives all edge state when the block exits normally.
    """

    def __init__(self, prog):
        self.prog = prog
        self.changed = False

    def __enter__(self):
        return self

    def __exit__(self, kind, _value, _traceback):
        if kind is None and self.changed:
            self.commit()
        return False

    def commit(self):
        self._check_targets()
        rederive_edge_state(self.prog)
        self.changed = False

    # -- blocks -------------------------------------------------------------

    def fresh_label(self, stem):
        if stem not in self.prog.blocks:
            return stem
        index = 1
        while f"{stem}_{index}" in self.prog.blocks:
            index += 1
        return f"{stem}_{index}"

    def add_block(
        self,
        stem,
        *,
        term,
        body=(),
        role="all",
        block_role=None,
        model_only=False,
    ):
        """Add a block under a fresh label derived from ``stem``; return it.

        A new block binds nothing: each of its outgoing edges transfers nothing.
        """
        block = Block(
            phase=self.fresh_label(stem),
            body=list(body),
            term=term,
            role=role,
            block_role=block_role or BlockRole(),
            model_only=model_only,
        )
        self.prog.add_block(block)
        for target in terminator_targets(term):
            self.prog.edge_semantics[(block.label, target)] = EdgeSemantics()
        self.changed = True
        return block

    def split(self, label, *, keep, stem, tail_body, block_role):
        """Split ``label`` into itself (``keep``) and a new tail (``tail_body``).

        The tail takes over the terminator and, with it, every outgoing edge
        and its binds; ``label`` falls through to it transferring nothing.
        """
        block = self.prog.blocks[label]
        tail = self.add_block(
            stem,
            term=block.term,
            body=tail_body,
            role=block.role,
            block_role=block_role,
        )
        for target in terminator_targets(block.term):
            self.prog.edge_semantics[(tail.label, target)] = (
                self.prog.edge_semantics.pop((label, target))
            )
        block.body = list(keep)
        block.term = Goto(tail.label)
        self.prog.edge_semantics[(label, tail.label)] = EdgeSemantics()
        return tail

    def remove(self, labels):
        """Delete blocks that no remaining block branches to."""
        labels = set(labels)
        for label, block in self.prog.blocks.items():
            if label in labels:
                continue
            dangling = labels.intersection(terminator_targets(block.term))
            if dangling:
                raise RuntimeError(
                    f"cannot remove {sorted(dangling)}: {label} still branches there"
                )
        for label in labels:
            del self.prog.blocks[label]
        self.prog.edge_semantics = {
            edge: meaning
            for edge, meaning in self.prog.edge_semantics.items()
            if edge[0] not in labels and edge[1] not in labels
        }
        self.changed = True

    # -- terminators --------------------------------------------------------

    def set_terminator(self, label, term):
        """Replace ``label``'s terminator with one over the same targets.

        Only predicates, labels and arm order may change; topology edits go
        through :meth:`retarget`, :meth:`refine_arm`, :meth:`split` and
        :meth:`diamond`, which say where each edge's binds go.
        """
        block = self.prog.blocks[label]
        before = set(terminator_targets(block.term))
        after = set(terminator_targets(term))
        if before != after:
            raise RuntimeError(
                f"{label}: set_terminator changes targets "
                f"{sorted(before)} -> {sorted(after)}"
            )
        block.term = term
        self.changed = True

    def retarget(self, label, old, new):
        """Send every arm of ``label`` that goes to ``old`` to ``new`` instead."""
        term = self.prog.blocks[label].term
        if isinstance(term, Goto):
            replaced = Goto(new if term.target == old else term.target)
        elif isinstance(term, CondGoto):
            replaced = CondGoto(
                term.pred,
                new if term.t_target == old else term.t_target,
                new if term.f_target == old else term.f_target,
            )
        elif isinstance(term, CondChain):
            replaced = CondChain(
                tuple(
                    (predicate, new if target == old else target)
                    for predicate, target in term.arms
                ),
                new if term.default == old else term.default,
                term.default_label,
            )
        else:
            raise RuntimeError(f"{label}: no arm to retarget")
        if replaced == term:
            return
        if (label, new) in self.prog.edge_semantics:
            raise RuntimeError(f"{label}: already branches to {new}")
        self.prog.edge_semantics[(label, new)] = (
            self.prog.edge_semantics.pop((label, old))
        )
        self.prog.blocks[label].term = replaced
        self.changed = True

    def branch(self, label, term):
        """Turn ``label``'s ``Goto`` into ``term``, which keeps that target.

        Each target ``term`` adds is a new edge and transfers nothing.
        """
        block = self.prog.blocks[label]
        if not isinstance(block.term, Goto):
            raise RuntimeError(f"{label}: only a Goto can be turned into a branch")
        if block.term.target not in terminator_targets(term):
            raise RuntimeError(f"{label}: branch drops the edge to {block.term.target}")
        for target in terminator_targets(term):
            self.prog.edge_semantics.setdefault((label, target), EdgeSemantics())
        block.term = term
        self.changed = True

    def refine_arm(self, label, target, cases):
        """Partition the arm of ``label`` that goes to ``target`` into ``cases``.

        ``cases`` is ``[(pred, new_target), ...]``: each is taken when its
        predicate holds, and ``target`` stays the default when none does.  The
        result is a ``CondChain`` with the cases first, then the terminator's
        other arms, then ``target`` as default.  Every new arm refines the same
        edge, so it inherits that edge's binds.
        """
        term = self.prog.blocks[label].term
        if isinstance(term, Goto):
            others = ()
        elif isinstance(term, CondGoto):
            others = ((term.pred, term.t_target),)
            if term.f_target != target:
                raise RuntimeError(
                    f"{label}: only the fall-through arm of a CondGoto can be refined"
                )
        elif isinstance(term, CondChain):
            others = term.arms
            if term.default != target:
                raise RuntimeError(
                    f"{label}: only the default arm of a CondChain can be refined"
                )
        else:
            raise RuntimeError(f"{label}: no arm to refine")
        if target not in terminator_targets(term):
            raise RuntimeError(f"{label}: no arm goes to {target}")
        source = self.prog.edge_semantics[(label, target)]
        for _predicate, new_target in cases:
            if new_target == target:
                continue
            if (label, new_target) in self.prog.edge_semantics:
                raise RuntimeError(f"{label}: already branches to {new_target}")
            self.prog.edge_semantics[(label, new_target)] = source.copy()
        self.prog.blocks[label].term = CondChain(
            (*cases, *others), target
        )
        self.changed = True

    def diamond(self, label, pred, *, taken, fall_through, join):
        """Replace ``label -> join`` with ``label -> {taken | fall_through} -> join``.

        ``taken`` and ``fall_through`` are ``dict(stem=..., body=...,
        block_role=...)``.  Both arms out of ``label`` refine the edge to
        ``join`` and inherit its binds; the arms' edges into ``join`` transfer
        nothing.  The new blocks are laid out in branch order -- fall-through,
        then taken -- immediately before ``join``.  Returns
        ``(taken_block, fall_through_block)``.
        """
        block = self.prog.blocks[label]
        if block.term != Goto(join):
            raise RuntimeError(f"{label}: a diamond needs a Goto({join})")
        source = self.prog.edge_semantics.pop((label, join))
        fall_block, taken_block = (
            self.add_block(
                arm["stem"],
                term=Goto(join),
                body=arm.get("body", ()),
                role=block.role,
                block_role=arm.get("block_role"),
            )
            for arm in (fall_through, taken)
        )
        self.place_before(join, (fall_block.label, taken_block.label))
        block.term = CondGoto(pred, taken_block.label, fall_block.label)
        for arm in (taken_block, fall_block):
            self.prog.edge_semantics[(label, arm.label)] = source.copy()
        self.changed = True
        return taken_block, fall_block

    def merge_arms(self, label, old_targets, new_target, pred):
        """Fold ``old_targets`` of a ``CondChain`` into a single ``CondGoto(pred, new_target, default)``.

        Every folded arm must carry identical edge semantics from ``label``; one copy is kept for
        ``(label, new_target)`` and the replaced arm edges are removed.
        """
        block = self.prog.blocks[label]
        if not isinstance(block.term, CondChain):
            raise RuntimeError(f"{label}: merge_arms requires a CondChain")
        old_set = set(old_targets)
        arm_targets = [target for _p, target in block.term.arms]
        if set(arm_targets) != old_set:
            raise RuntimeError(
                f"{label}: merge_arms targets {sorted(old_set)} do not match chain arms {sorted(arm_targets)}"
            )
        sems = [self.prog.edge_semantics[(label, t)] for t in arm_targets]
        if any(
            s.phase_bind != sems[0].phase_bind or s.carried_axes != sems[0].carried_axes
            for s in sems[1:]
        ):
            raise RuntimeError(f"{label}: cannot merge arms with different edge semantics")
        shared = sems[0].copy()
        for t in old_set:
            self.prog.edge_semantics.pop((label, t))
        self.prog.edge_semantics[(label, new_target)] = shared
        block.term = CondGoto(pred, new_target, block.term.default)
        self.changed = True

    def place_before(self, anchor, labels):
        blocks = self.prog.blocks
        moved = {label: blocks.pop(label) for label in labels}
        reordered = {}
        for label, block in blocks.items():
            if label == anchor:
                reordered.update(moved)
            reordered[label] = block
        blocks.clear()
        blocks.update(reordered)

    def _check_targets(self):
        """A terminator may name any existing block -- the exit is one of them."""
        for label, block in self.prog.blocks.items():
            for target in terminator_targets(block.term):
                if target not in self.prog.blocks:
                    raise RuntimeError(f"{label} branches to unknown block {target}")
