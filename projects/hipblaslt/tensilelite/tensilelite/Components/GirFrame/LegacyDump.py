# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The frontend half of the GIR frame differential for a recorded kernel written without the loop
model (`StinkyTofuGirFrameDumpDir`).

It renders the `LegacyFrame` that `Finalize.nameActions` derived from the finished kernel body, as
`DumpFormat` records with `mode=legacy` in the header and each action's tokens. Its frames are the
ones a walk of the region's CFG reaches when every marked swap moves its generations on by one,
which is what the hardware addresses do. StinkyTofu derives its own from the contract, so
`FrameDiff` checks that the contract says what the swaps do.
"""

import os
from dataclasses import dataclass, field

from .DumpFormat import CONTRACT_BEGIN, CONTRACT_END, DUMP_MARKER, contractText, join


def reachableFrames(frame):
    """`{block index: {phases}}`: each block's phases on entry, over the generations in id order,
    on every path from the region's entry."""
    generations = sorted(frame.generations.values())
    if not frame.blocks or not generations:
        return {}
    advance = {block.index: tuple(frame.swaps.get(block.index, {}).get((g.operand, g.stream), 0)
                                  for g in generations)
               for block in frame.blocks}
    rings = tuple(g.ring for g in generations)
    start = (0,) * len(generations)
    seen, work = {(0, start)}, [(frame.blocks[0], start)]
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


@dataclass
class _Facts:
    """An action as its instructions carry it: the GIR action data and the first of them, how many
    carry it, and the tokens they hold."""
    data: dict
    first: object
    count: int = 0
    tokens: set = field(default_factory=set)


def _actionFacts(frame):
    """`{action id: _Facts}` over the instructions of `frame`'s blocks."""
    out = {}
    for block in frame.blocks:
        for inst in block.instructions:
            data = inst.getGirActionData()
            if data is None:
                continue
            facts = out.setdefault(int(data["action_id"]), _Facts(data, inst))
            facts.count += 1
            memToken = inst.getMemToken()
            facts.tokens.update(memToken.tokens if memToken is not None else ())
    return out


def _blockRecords(frame):
    names = frame.names
    for block in frame.blocks:
        yield ("block label=%s anchor=%s model_only=0 actions=%s succ=%s"
               % (names[block.index], "-" if block.anchor is None else block.anchor,
                  join(sorted({action for action, _ in block.actions})),
                  join(names[successor.index] for successor in block.successors)))


def _edgeRecords(frame):
    for source, destination, crossed in frame.edges:
        yield "edge src=%d dst=%d back=%d" % (source, destination, int(crossed))


def _actionRecords(frame, facts):
    for action, (record, block) in sorted(frame.actions.items()):
        kind = record.kind + ("." + record.stream if record.stream else "")
        yield ("action id=%d kind=%s block=%s anchor=%d accesses=%d insts=%d tokens=%s"
               % (action, kind, frame.names[block.index], block.anchor,
                  len(facts[action].data["accesses"]), facts[action].count,
                  join(sorted(facts[action].tokens))))


def _frameRecords(frame):
    generations = sorted(frame.generations.values())
    for index, phases in sorted(reachableFrames(frame).items()):
        if frame.blocks[index].anchor is None:
            continue
        for phase in sorted(phases):
            yield ("frame block=%s phases=%s"
                   % (frame.names[index], join("%d:%d" % (g.id, p) for g, p in zip(generations, phase))))


def _statRecords(frame, facts):
    # Every stamped instruction lies in the span, so these are the instructions the converter
    # counts as tagged.
    yield ("stat tagged=%d untagged_lds=%d"
           % (sum(f.count for f in facts.values()), len(frame.untagged)))
    for module, cls in frame.untagged:
        yield "untagged module=%s type=%s" % (str(module).replace(" ", "_") or "-", cls)


def _contractRecords(frame):
    yield CONTRACT_BEGIN
    yield from contractText(frame.generations.values(), frame.incomings, frame.edges).splitlines()
    yield CONTRACT_END


def frontendDump(frame, kernelName="", numWaves=1):
    """The frontend records of a recorded kernel's GIR frame."""
    facts = _actionFacts(frame)
    lines = ["%s side=frontend mode=legacy" % DUMP_MARKER,
             "kernel name=%s num_waves=%d loop_copies=1 steady=-" % (kernelName or "-", numWaves),
             "gens data=%s" % join(g.id for g in sorted(frame.generations.values()))]
    lines += _blockRecords(frame)
    lines += _edgeRecords(frame)
    lines += _actionRecords(frame, facts)
    lines += _frameRecords(frame)
    lines += _statRecords(frame, facts)
    lines += _contractRecords(frame)
    return "\n".join(lines) + "\n"


def writeLegacyFrameDump(kernel, frame, path):
    """Write the frontend half of the GIR frame differential for a recorded kernel to `path`."""
    waves = int(kernel["MIWaveGroup"][0]) * int(kernel["MIWaveGroup"][1])
    text = frontendDump(frame, os.path.basename(path)[:-len(".frontend.gfd")], waves)
    with open(path, "w", encoding="utf-8") as dump:
        dump.write(text)
