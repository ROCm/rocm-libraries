# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Name the recorded actions of a kernel written without the loop model, and install its GIR frame
contract.

The recorder (`Recorder.py`) stamps each action with a provisional id as the writer emits it. The
writer emits code out of program order, and AdaptiveGemmNTAB and RAP emit some of it twice from one
snapshot, so only the finished kernel body says where each action lies. `nameActions` walks it in
program order over the span StinkyTofu analyses and splits that span into the basic blocks
StinkyTofu's CFGBuilderPass makes: a block starts at every label and after every branch. It numbers
the actions densely in program order, copies of one provisional action in different blocks being
different actions, and gives every action of a block the block's first action as its anchor.
`LegacyFrame.install` hands the contract to StinkyTofu. The only other contract a kernel written
without the loop model gets is the one `GirContract.py` builds for a 3-LDS TDM kernel the recorder
does not record, and a kernel gets one of the two at most.
"""

from dataclasses import dataclass, field

from .Recorder import GirFrameCheckError


@dataclass
class Block:
    """One basic block of the analysed span, as StinkyTofu's CFGBuilderPass makes it."""
    index: int
    label: str = ""  # its label, or "" for an entry or for the piece after a branch
    instructions: list = field(default_factory=list)
    #: (action id, provisional id) of each stamped instruction, in program order.
    actions: list = field(default_factory=list)

    @property
    def anchor(self):
        """The block's first action, which every action of the block names, or None."""
        return self.actions[0][0] if self.actions else None


@dataclass
class LegacyFrame:
    """The blocks and actions of a recorded kernel's analysed span."""
    kernelName: str
    blocks: list
    #: action id -> (its ActionRecord, its block).
    actions: dict

    def install(self, stModule):
        """Hand the contract to StinkyTofu."""
        from rocisa import GirFrameContract
        stModule.setGirFrameContract(GirFrameContract())


def _walk(item, names=()):
    """`(item, names of the modules enclosing it)` for every item under `item` that is not a module,
    in program order."""
    from rocisa.code import Module
    if isinstance(item, Module):
        inner = names + (item.name,)
        for child in item.items():
            yield from _walk(child, inner)
    else:
        yield item, names


def _isA(item, kinds):
    """Whether `item` is one of the rocisa classes `kinds`, or a LogicalLeaf standing for one."""
    from ...ir import sched_rocisa_view
    return isinstance(sched_rocisa_view(item), kinds)


def _holdsPrefetchLoad(item):
    from rocisa.instruction import (FLATReadInstruction, GLOBALLoadInstruction, MUBUFReadInstruction,
                                    TensorLoadToLds)
    kinds = (MUBUFReadInstruction, GLOBALLoadInstruction, FLATReadInstruction, TensorLoadToLds)
    return any(_isA(inner, kinds) for inner, _ in _walk(item))


def analysedSpan(body):
    """The items of `body` StinkyTofu analyses, in program order (ToStinkyTofuUtils.cpp): from the
    first top-level item holding a buffer, global, flat or tensor load through the last top-level
    `loopBody`, extended to the end of the last `noLoadLoopBody`."""
    from rocisa.code import Module
    top = body.items()
    start = next((index for index, item in enumerate(top) if _holdsPrefetchLoad(item)), None)
    loopBody = max((index for index, item in enumerate(top)
                    if isinstance(item, Module) and item.name == "loopBody"), default=None)
    if start is None or loopBody is None or start > loopBody:
        return []
    flat = [(index, item, names) for index, topItem in enumerate(top) for item, names in _walk(topItem)]
    first = next(position for position, (index, _, _) in enumerate(flat) if index == start)
    last = max(position for position, (index, _, _) in enumerate(flat) if index == loopBody)
    last = max([last] + [position for position, (_, _, names) in enumerate(flat)
                         if "noLoadLoopBody" in names])
    return [item for _, item, _ in flat[first:last + 1]]


def branchTarget(inst):
    """The label a branch jumps to, or "" for an indirect one; a long branch names it on its
    s_setpc_b64."""
    from ...ir import sched_rocisa_view
    branch = sched_rocisa_view(inst)
    return branch.labelName or getattr(branch, "longBranchLabel", "")


def splitBlocks(span):
    """The basic blocks of `span`: a block starts at every label and after every branch."""
    from rocisa.code import Label
    from rocisa.instruction import BranchInstruction
    from ...ir import sched_is_instruction
    blocks = [Block(0)]
    afterBranch = False
    for item in span:
        if isinstance(item, Label):
            if blocks[-1].instructions or blocks[-1].label:
                blocks.append(Block(len(blocks), item.getLabelName()))
            else:
                blocks[-1].label = item.getLabelName()
            afterBranch = False
        elif sched_is_instruction(item):
            if afterBranch:
                blocks.append(Block(len(blocks)))
                afterBranch = False
            blocks[-1].instructions.append(item)
            afterBranch = _isA(item, BranchInstruction)
    return blocks


def _kindOf(value):
    from rocisa.instruction import GirActionKind
    for kind in (GirActionKind.Other, GirActionKind.Ds, GirActionKind.Tensor, GirActionKind.Wmma):
        if kind.value == value:
            return kind
    raise GirFrameCheckError("GIR action kind %r is not a GirActionKind" % (value,))


def nameActions(writer, body):
    """Name the actions the recorder stamped in `body` and their anchors; returns the frame."""
    from ...ir import sched_is_instruction, sched_rocisa_view
    span = analysedSpan(body)
    inSpan = {id(item) for item in span}
    strays = [str(sched_rocisa_view(item)).split("//")[0].strip() for item in body.flatitems()
              if sched_is_instruction(item) and id(item) not in inSpan
              and item.getGirActionData() is not None]
    if strays:
        raise GirFrameCheckError("%s: %d instruction(s) carry GIR action data outside the region "
                                 "StinkyTofu analyses, such as %s"
                                 % (writer.states.kernelName, len(strays), strays[:3]))
    blocks = splitBlocks(span)
    records = writer.girActions.records
    actions = {}
    for block in blocks:
        stamped = [(inst, inst.getGirActionData()) for inst in block.instructions]
        stamped = [(inst, data) for inst, data in stamped if data is not None]
        named = {}
        for _, data in stamped:
            provisional = data["action_id"]
            if provisional not in named:
                named[provisional] = len(actions)
                actions[named[provisional]] = (records[provisional], block)
            block.actions.append((named[provisional], provisional))
        for (action, _), (inst, data) in zip(block.actions, stamped):
            inst.setGirActionData(action, block.anchor, _kindOf(data["kind"]), data["accesses"])
    return LegacyFrame(writer.states.kernelName, blocks, actions)
