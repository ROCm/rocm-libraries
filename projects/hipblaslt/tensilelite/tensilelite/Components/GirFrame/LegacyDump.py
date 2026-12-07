# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The frontend half of the GIR frame differential for a recorded kernel written without the loop
model.

It comes from the `LegacyFrame` that `Finalize.nameActions` derived from the finished kernel body,
as `DumpFormat` records with `mode=legacy` in the header and the tokens of each action. Its frames
are the ones a walk of the region's CFG reaches when every swap the recorder marked moves its
generations on by one, which is what the hardware addresses do; StinkyTofu derives its own from
the contract, so `FrameDiff` checks that the contract says what the swaps do.
"""

import os

from ...Common.GlobalParameters import globalParameters
from . import Finalize
from .DumpFormat import CONTRACT_BEGIN, CONTRACT_END, DUMP_MARKER, contractText, join
from .Recorder import recordsKernel


def blockNames(blocks):
    """The name StinkyTofu's CFGBuilderPass gives each block: its label, else the previous name
    with `_<n>` appended and made unique, the entry being `entry`."""
    used = {block.label for block in blocks if block.label}
    names, base, count = [], "entry", 0
    for position, block in enumerate(blocks):
        if block.label:
            base, count = block.label, 0
            names.append(block.label)
            continue
        if position == 0:
            names.append(base)
            continue
        count += 1
        candidate = "%s_%d" % (base, count)
        if candidate in used:
            suffix = 1
            while "%s_%d" % (candidate, suffix) in used:
                suffix += 1
            candidate = "%s_%d" % (candidate, suffix)
        used.add(candidate)
        base = candidate
        names.append(candidate)
    return names


def reachableFrames(frame):
    """`{block index: {phases}}`: each block's phases on entry, over the generations in id order,
    on every path from the region's entry."""
    generations = sorted(frame.generations.values())
    if not frame.blocks or not generations:
        return {}
    swaps = Finalize._swapsByBlock(frame.actions)
    advance = {block.index: tuple(swaps.get(block.index, {}).get((g.operand, g.stream), 0)
                                  for g in generations)
               for block in frame.blocks}
    rings = tuple(g.ring for g in generations)
    start = (frame.blocks[0], (0,) * len(generations))
    seen, work = {(0, start[1])}, [start]
    while work:
        block, phases = work.pop()
        after = tuple((phase + step) % ring
                      for phase, step, ring in zip(phases, advance[block.index], rings))
        for successor in block.successors:
            if (successor.index, after) not in seen:
                seen.add((successor.index, after))
                work.append((successor, after))
    out = {}
    for index, phases in seen:
        out.setdefault(index, set()).add(phases)
    return out


def _untagged(body):
    """`[(module name, class name)]` of the LDS instructions in the analysed span without GIR
    action data; `Finalize.checkCoverage` refuses any."""
    from rocisa.instruction import (DSBPermuteB32, DSLoadInstruction, DSStoreInstruction,
                                    TensorLoadToLds, TensorStoreFromLds)
    kinds = (DSLoadInstruction, DSStoreInstruction, TensorLoadToLds, TensorStoreFromLds)
    # An id names an item only while its wrapper lives: once the span's wrappers are freed, a
    # wrapper made for an item outside the span can take one of their ids.
    spanItems = Finalize.analysedSpan(body)
    span = {id(item) for item in spanItems}
    return [(names[-1] if names else "-", type(item).__name__)
            for item, names in Finalize._walk(body)
            if id(item) in span and isinstance(item, kinds)
            and not isinstance(item, DSBPermuteB32) and item.getGirActionData() is None]


def frontendDump(frame, body, kernelName="", numWaves=1):
    """The frontend records of a recorded kernel: `frame` named the actions of `body`."""
    names = blockNames(frame.blocks)
    generations = sorted(frame.generations.values())
    lines = ["%s side=frontend mode=legacy" % DUMP_MARKER,
             "kernel name=%s num_waves=%d loop_copies=1 steady=-" % (kernelName or "-", numWaves),
             "gens data=%s" % join(g.id for g in generations)]
    for block in frame.blocks:
        lines.append("block label=%s anchor=%s model_only=0 actions=%s succ=%s"
                     % (names[block.index], "-" if block.anchor is None else block.anchor,
                        join(sorted({action for action, _ in block.actions})),
                        join(names[successor.index] for successor in block.successors)))
    for source, destination, crossed in frame.edges:
        lines.append("edge src=%d dst=%d back=%d" % (source, destination, int(crossed)))
    instructions, tokens, accesses = {}, {}, {}
    tagged = 0
    for block in frame.blocks:
        for inst in block.instructions:
            data = inst.getGirActionData()
            if data is None:
                continue
            action = int(data["action_id"])
            instructions[action] = instructions.get(action, 0) + 1
            accesses.setdefault(action, len(data["accesses"]))
            memToken = inst.getMemToken()
            tokens.setdefault(action, set()).update(memToken.tokens if memToken is not None else ())
    for item in body.flatitems():
        if getattr(item, "getGirActionData", None) is not None and item.getGirActionData() is not None:
            tagged += 1
    for action, (record, block) in sorted(frame.actions.items()):
        kind = record.kind + ("." + record.stream if record.stream else "")
        lines.append("action id=%d kind=%s block=%s anchor=%d accesses=%d insts=%d tokens=%s"
                     % (action, kind, names[block.index], block.anchor, accesses.get(action, 0),
                        instructions.get(action, 0), join(sorted(tokens.get(action, ())))))
    for index, frames in sorted(reachableFrames(frame).items()):
        if frame.blocks[index].anchor is None:
            continue
        for phases in sorted(frames):
            lines.append("frame block=%s phases=%s"
                         % (names[index], join("%d:%d" % (g.id, phase)
                                               for g, phase in zip(generations, phases))))
    untagged = _untagged(body)
    lines.append("stat tagged=%d untagged_lds=%d" % (tagged, len(untagged)))
    for module, cls in untagged:
        lines.append("untagged module=%s type=%s" % (str(module).replace(" ", "_") or "-", cls))
    lines.append(CONTRACT_BEGIN)
    contract = contractText(frame.generations.values(), frame.incomings, frame.edges)
    lines.extend(contract.splitlines())
    lines.append(CONTRACT_END)
    return "\n".join(lines) + "\n"


def writeLegacyFrameDump(kernel, frame, body, path):
    """Write the frontend half of the GIR frame differential for a recorded kernel to `path`."""
    waves = int(kernel["MIWaveGroup"][0]) * int(kernel["MIWaveGroup"][1])
    text = frontendDump(frame, body, os.path.basename(path)[:-len(".frontend.gfd")], waves)
    with open(path, "w", encoding="utf-8") as dump:
        dump.write(text)


def frameDumpPaths(kernel, splitGSU):
    """`(frontend, backend)` GIR frame dump paths for this kernel, or None when the dump is off or
    the kernel carries no contract: it needs a family the recorder describes.

    Both files are removed first, because StinkyTofu appends one section per region function it
    analyses and a stale file would carry the previous run's sections."""
    directory = str(globalParameters.get("StinkyTofuGirFrameDumpDir") or "")
    if not directory or not recordsKernel(kernel):
        return None
    from ...SolutionStructs.Naming import getKernelFileBase
    os.makedirs(directory, exist_ok=True)
    base = os.path.join(directory, getKernelFileBase(splitGSU, kernel))
    paths = (base + ".frontend.gfd", base + ".backend.gfd")
    for path in paths:
        if os.path.exists(path):
            os.remove(path)
    return paths
