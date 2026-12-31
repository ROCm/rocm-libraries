# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR frame contract StinkyTofu gets, and the one place that hands it over.

A contract has two authors: the loop model derives one from its GIR program
(`frame_contract.ProgramFrame`), and the recorder from a finished kernel body
(`GirFrame.Finalize.LegacyFrame`). Each keeps what only it needs next to a `FrameContract`, which
holds what StinkyTofu reads, so both say it in the same words. The facts name an instruction by its
action id and a block by its anchor, the id of the block's first action.
"""

from dataclasses import dataclass, field
from typing import NamedTuple


class Generation(NamedTuple):
    """A phase that takes `ring` values and is `entry` where control enters: which buffer of a
    rotating storage is current, or which arm a guard saw."""
    id: int
    ring: int
    entry: int = 0


class Incoming(NamedTuple):
    """The phase of `gen` on entering `dst` from `src`: `value` itself, or, when `relative`, the
    phase it had in `src` moved on by `value`."""
    dst: int
    src: int
    gen: int
    value: int
    relative: bool


class Requires(NamedTuple):
    """Control goes from `src` to `dst` only while `gen` has one of `values`.

    The mirror of `Incoming`, which SETS a phase on an edge where this CONSTRAINS one. A guard
    generation records which arm of a correlated branch ran, so a later edge can refuse the arms
    that cannot reach it. An edge without one is not constrained."""
    dst: int
    src: int
    gen: int
    values: tuple


class CfgEdge(NamedTuple):
    """Control passes from anchor `src` to anchor `dst` with no action in between, across a back
    edge when `back`."""
    src: int
    dst: int
    back: bool


class Text(NamedTuple):
    """`gen` has `phase` on the text path into the block of `anchor`.

    Paths can enter a block with different phases, but a memory token is one number, so the author
    of the code numbered the buffers along one path, the order the code is written in. Lowering a
    contract to tokens needs that choice; nothing else reads it."""
    anchor: int
    gen: int
    phase: int


@dataclass
class FrameContract:
    """What StinkyTofu is told about a kernel's frames beside the actions on its instructions."""
    #: generation id -> Generation.
    generations: dict = field(default_factory=dict)
    incomings: list = field(default_factory=list)
    requires: list = field(default_factory=list)
    #: Every `CfgEdge` of the kernel (`cfg_edges`). StinkyTofu refuses a transition missing from a
    #: contract that states any, and checks nothing for one that states none.
    cfgEdges: list = field(default_factory=list)
    #: A `Text` for each anchor and generation, or none when nothing lowers the contract to tokens.
    texts: list = field(default_factory=list)
    #: The labels the branches only some waves take jump to. StinkyTofu places no fence between such
    #: a branch and its label.
    divergentLabels: list = field(default_factory=list)


def cfg_edges(anchors, successors, back):
    """Every `CfgEdge` of a CFG, sorted: each way control passes from one anchored block to the
    next, through blocks with no action. Under GirFrameMode Own, StinkyTofu's edge check refuses a
    contract that does not state each of them.

    `anchors` is `{block: anchor}` for the blocks with an action, `successors` is `{block: its
    successor blocks}`, and `back` is the set of `(block, successor)` back edges."""
    out = set()
    for source, anchor in anchors.items():
        work = [(successor, (source, successor) in back) for successor in successors[source]]
        seen = set()
        while work:
            here, crossed = work.pop()
            if (here, crossed) in seen:
                continue
            seen.add((here, crossed))
            if here in anchors:
                out.add(CfgEdge(anchor, anchors[here], crossed))
                continue
            work.extend((successor, crossed or (here, successor) in back)
                        for successor in successors[here])
    return sorted(out)


def install_contract(stModule, contract):
    """Hand `contract` to `stModule`: its generations by id, then its incomings, requirements, CFG
    edges, text phases and wave-divergent labels in the order it holds them."""
    from rocisa import GirFrameContract
    out = GirFrameContract()
    for generation in sorted(contract.generations.values()):
        out.addGeneration(id=generation.id, ring=generation.ring, entry=generation.entry)
    for incoming in contract.incomings:
        out.addIncoming(dst=incoming.dst, src=incoming.src, gen=incoming.gen, value=incoming.value,
                        relative=incoming.relative)
    for need in contract.requires:
        out.addRequires(dst=need.dst, src=need.src, gen=need.gen, values=list(need.values))
    for edge in contract.cfgEdges:
        out.addEdge(src=edge.src, dst=edge.dst, back=edge.back)
    for text in contract.texts:
        out.addText(anchor=text.anchor, gen=text.gen, phase=text.phase)
    for label in contract.divergentLabels:
        out.addDivergentLabel(label=label)
    stModule.setGirFrameContract(out)
