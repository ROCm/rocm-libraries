# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
ScaffoldMapPass (the LoopIR->TensileLite-scaffold mapping) -- the ONE place that maps the GENERIC,
backend-agnostic control flow (the peel-validity guard, the steady back-edge, the drain chain) onto
TensileLite's favored scaffold LABELS (`toPGR1`, `LoopEndL`, `NoGlobalLoadLoop_k`).
"""

from __future__ import annotations

from dataclasses import replace

from ..cfg_edit import CfgEdit
from ..nodes import BlockRoleKind, CondGoto, CondChain
from .early_exit import _drain_chain, _drain_entry
from ..analyses.cfg import NaturalLoops
from .base import Pass


# generic CFG-role -> TensileLite scaffold label.  ONE table; no per-kernel literal, no name test.
_SCAFFOLD_LABEL = {
    "peel_validity": "toPGR1",     # prologue -> steady entry guard, TWO-WAY shape (M == 1): the
                                   # false arm IS the single drain, which is what TensileLite's
                                   # toPGR1 finalization does, so the name fits the whole guard.
    "short_entry":   "toPGR1",     # ...and with a CHAIN (M > 1) the name belongs to the arm that
                                   # skips every NGLL for the deepest drain step, which is the
                                   # branch TensileLite actually spells `toPGR1`.
    "back_edge":     "LoopEndL",   # steady loop-exit compare; loop_end plus the summation index char
    "loop_end":      "LoopEnd",    # KernelWriterAssembly appends the index char and NTA/NTB suffixes
    # a multi-exit header's guarded exits: typed early-exits taken before the loop is
    # entered, each landing in a progressively-more-drained variant.  Indexed by ARM POSITION.
    "early_exit":    "NoGlobalLoadLoop",
    # the peeled generation a short trip skips; TensileLite spells the pair skipPGR<PGR>_1/_2 and
    # `open/closePrefetchGlobalRead2orMore` own both labels.
    "prefetch_guard": "skipPGR",
    # the outer loop's back-edge, back to the per-tile setup
    "tile_back_edge": "PersistentLoopStart",
}


def prefetch_guard_label(pgr, idx) -> str:
    """``skipPGR<pgr>_<idx>``, the pair ``open/closePrefetchGlobalRead2orMore`` emit."""
    return "%s%d_%d" % (_SCAFFOLD_LABEL["prefetch_guard"], int(pgr), int(idx))


def loop_end_label(loop_char, nta_suffix="", ntb_suffix="") -> str:
    """``LoopEnd<char>`` plus the adaptive NTA/NTB suffixes. ``rapLabel`` adds the reuse copy."""
    return "%s%s%s%s" % (_SCAFFOLD_LABEL["loop_end"], loop_char, nta_suffix, ntb_suffix)


def loop_end_exit_label(loop_char, parity, nta_suffix="", ntb_suffix="") -> str:
    """``LoopEnd<char>_<parity>exit`` plus the adaptive suffixes. ``parity`` is ``odd`` or ``even``."""
    return "%s_%sexit%s%s" % (loop_end_label(loop_char), parity, nta_suffix, ntb_suffix)


def peel_entry_label() -> str:
    """The prologue-to-steady guard. TensileLite spells it ``toPGR1``."""
    return _SCAFFOLD_LABEL["peel_validity"]


def peel_entry_end_label(suffix) -> str:
    """``toPGR1end_<suffix>``, the label after the peel guard's drain."""
    return "%send_%s" % (peel_entry_label(), suffix)


def early_exit_label(index=None) -> str:
    """``NoGlobalLoadLoop``, or ``NoGlobalLoadLoop_<index>`` when the drain chain is indexed."""
    base = _SCAFFOLD_LABEL["early_exit"]
    if index is None:
        return base
    return "%s_%d" % (base, int(index))


def _label_guard_arms(cfg, loops):
    """Give each unlabelled guard arm the scaffold's own name for it."""
    prog = cfg.prog
    for lab, blk in list(prog.blocks.items()):
        t = blk.term
        kind = blk.block_role.kind
        if kind in (
            BlockRoleKind.PERSIST_GUARD,
            BlockRoleKind.PAP_GUARD,
            BlockRoleKind.RAP_REUSE_GUARD,
        ):
            continue                                # the tile scheduler owns this branch
        if isinstance(t, CondChain):
            if any(p.label for p, _tgt in t.arms) or t.default_label:
                continue                            # already labelled
            drains = tuple(_drain_entry(prog, d) for d in _drain_chain(prog))
            deepest = drains[-1] if drains else None
            base = _SCAFFOLD_LABEL["early_exit"]
            arms = []
            for p, tgt in t.arms:
                if tgt == deepest and len(drains) > 1:
                    lbl = _SCAFFOLD_LABEL["short_entry"]
                elif tgt in drains:
                    lbl = f"{base}_{drains.index(tgt)}"
                else:
                    lbl = ""                        # fall-through into the loop body
                arms.append((replace(p, label=lbl) if lbl else p, tgt))
            # The chain's default is the T == M direct entrance into the first drain stage.
            # TensileLite spells that branch to the same LoopEndL scaffold label used by the
            # steady loop's eventual exit; it is a distinct incoming edge even though both land
            # on the same physical block.
            default_label = (_SCAFFOLD_LABEL["back_edge"]
                             if drains and t.default == drains[0] else "")
            cfg.set_terminator(lab, CondChain(tuple(arms), t.default, default_label))
            continue
        if not isinstance(t, CondGoto) or t.pred.label:
            continue                                # only label a bare (label-free) CondGoto
        # A CondGoto that branches out of a loop it is inside is the loop-exit compare; one that
        # is outside every loop guards the entry to it. Both read off the back-edges, so an
        # unrolled body whose copies each test the counter needs no special case.
        if kind is BlockRoleKind.TILE_CLOSE:
            role = "tile_back_edge"
        elif kind is BlockRoleKind.RAP_SECTION or lab in loops.exiting or t.f_target in tuple(
                _drain_entry(prog, d) for d in _drain_chain(prog)[:1]):
            # Skipping the loop for the first drain lands on the same LoopEndL as leaving it.
            role = "back_edge"
        else:
            role = "peel_validity"
        label = _SCAFFOLD_LABEL.get(role)
        if label:
            cfg.set_terminator(
                lab, CondGoto(replace(t.pred, label=label), t.t_target, t.f_target))


class ScaffoldMapPass(Pass):
    """Label each guard arm with the name TensileLite's scaffold already uses for it."""
    def run(self, prog, am):
        loops = am.get(NaturalLoops(), prog)
        with CfgEdit(prog) as cfg:
            _label_guard_arms(cfg, loops)
