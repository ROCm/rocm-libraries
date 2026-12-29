# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Two views of a recorded kernel's GIR frame, for a kernel written without the loop model. Both
render the `LegacyFrame` that `Finalize.nameActions` derived from the finished kernel body.

- `frontendDump`, the frontend half of the GIR frame differential (`StinkyTofuGirFrameDumpDir`):
  `DumpFormat` records with `mode=legacy` in the header and each action's tokens. Its frames are
  the ones a walk of the region's CFG reaches when every marked swap moves its generations on by
  one, which is what the hardware addresses do. StinkyTofu derives its own from the contract, so
  `FrameDiff` checks that the contract says what the swaps do.
- `girText`, the frame as a GIR program (`OutputLoopIR`), rendered by the `gir_text` that writes a
  loop-model kernel's `.gir`: a block per basic block, an access as a move of buffers named by
  generation and delta, a swap as a mark, and a block's swaps as a phase bind on every edge that
  leaves it, from which GIR derives the transfers and the phis. It shows the frame derived from
  the kernel, not a program the kernel was generated from.
"""

import os
from dataclasses import dataclass, field

from ...Lowering import gir_text
from ...Lowering.gir import nodes
from ...Lowering.gir.edge_state import EdgeSemantics, Relative, rederive_edge_state
from .DumpFormat import CONTRACT_BEGIN, CONTRACT_END, DUMP_MARKER, contractText, join
from .Recorder import ACCESS, FENCE, OPERANDS, READ_STREAM, SWAP, TENSOR_STREAM


def reachableFrames(frame):
    """`{block index: {phases}}`: each block's phases on entry, over the generations in id order,
    on every path from the region's entry."""
    generations = sorted(frame.contract.generations.values())
    if not frame.blocks:
        return {}
    advance = {block.index: tuple(frame.swaps.get(block.index, {}).get(frame.streams[g.id], 0)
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
        yield ("block label=%s anchor=%s actions=%s succ=%s"
               % (names[block.index], "-" if block.anchor is None else block.anchor,
                  join(sorted({action for action, _ in block.actions})),
                  join(names[successor.index] for successor in block.successors)))


def _edgeRecords(frame):
    for edge in frame.contract.cfgEdges:
        yield "edge src=%d dst=%d back=%d" % edge


def _actionRecords(frame, facts):
    for action, (record, block) in sorted(frame.actions.items()):
        kind = record.kind + ("." + record.stream if record.stream else "")
        yield ("action id=%d kind=%s block=%s anchor=%d accesses=%d insts=%d tokens=%s"
               % (action, kind, frame.names[block.index], block.anchor,
                  len(facts[action].data["accesses"]), facts[action].count,
                  join(sorted(facts[action].tokens))))


def _frameRecords(frame):
    generations = sorted(frame.contract.generations.values())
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
    yield from contractText(frame.contract).splitlines()
    yield CONTRACT_END


def frontendDump(frame, kernelName="", numWaves=1):
    """The frontend records of a recorded kernel's GIR frame."""
    facts = _actionFacts(frame)
    lines = ["%s side=frontend mode=legacy" % DUMP_MARKER,
             "kernel name=%s num_waves=%d loop_copies=1 steady=-" % (kernelName or "-", numWaves),
             "gens data=%s" % join(sorted(frame.contract.generations))]
    lines += _blockRecords(frame)
    lines += _edgeRecords(frame)
    lines += _actionRecords(frame, facts)
    lines += _frameRecords(frame)
    lines += _statRecords(frame, facts)
    lines += _contractRecords(frame)
    return "\n".join(lines) + "\n"


def writeLegacyFrameDump(kernel, frame, path):
    """Write the frontend half of the GIR frame differential for a recorded kernel to `path`."""
    waves = kernel["NumThreads"] // kernel["WavefrontSize"]
    text = frontendDump(frame, os.path.basename(path)[:-len(".frontend.gfd")], waves)
    with open(path, "w", encoding="utf-8") as dump:
        dump.write(text)


# --- the frame as a GIR program ------------------------------------------------------------------

#: Per stream: the space an access moves the operand's LDS buffer from or to, and its GIR op.
_MOVES = {READ_STREAM: ("register", "ds_load"), TENSOR_STREAM: ("global", "tensor_load")}
_WRITE_MOVE = ("register", "ds_store")
#: The axis a block's swaps advance its generations along in the GIR view.
_SWAP_AXIS = "swap"


def _phase(access, gens):
    if access["gen"] >= 0:
        return nodes.RelativePhase(gens[access["gen"]], access["gdelta"])
    if access["absolute"] >= 0:
        return nodes.AbsolutePhase(access["absolute"])
    return None


def _move(record, data, gens):
    """An access as a GIR move: the LDS buffers it names, by generation and delta or by absolute
    generation, and the other side named by the storage when that is not an operand's."""
    shared = tuple(nodes.Ref(nodes.Tile(OPERANDS[a["operand"]], "shared"), phase=_phase(a, gens))
                   for a in data["accesses"])
    space, op = _MOVES.get(record.stream, _WRITE_MOVE)
    owner = OPERANDS[data["accesses"][0]["operand"]] if record.rotating else record.storage
    other = (nodes.Ref(nodes.Tile(owner, space)),)
    if record.stream == READ_STREAM:
        return nodes.Move(srcs=shared, dsts=other, op=op)
    return nodes.Move(srcs=other, dsts=shared, op=op)


def _body(block, frame, facts, gens):
    """A block's actions in program order: a move per access, a mark per swap or other action."""
    from ...ir import sched_rocisa_view
    out = []
    for action in dict.fromkeys(action for action, _ in block.actions):
        record, data = frame.actions[action][0], facts[action].data
        if record.kind == SWAP:
            out.append(nodes.Mark("swap", {"stream": record.stream,
                                           "operands": "+".join(record.members)}))
        elif record.kind == FENCE:
            guards = ["%s.%s" % (OPERANDS[access["operand"]], record.streamOf(index))
                      if record.streamOf(index) else OPERANDS[access["operand"]]
                      for index, access in enumerate(data["accesses"])]
            out.append(nodes.Mark("fence", {"guards": "+".join(guards) or "-"}))
        elif record.kind == ACCESS and data["accesses"]:
            out.append(_move(record, data, gens))
        else:
            # An access that names no buffer, or an LDS instruction with no access to realize.
            first = sched_rocisa_view(facts[action].first)
            at = {"inst": str(first).split("//")[0].split()[0]}
            at.update((key, value) for key, value in (("stream", record.stream),
                                                      ("storage", record.storage)) if value)
            out.append(nodes.Mark(record.kind, at))
    return out


def _terminator(block, frame):
    from rocisa.instruction import (SCBranchExecNZ, SCBranchExecZ, SCBranchSCC0, SCBranchSCC1,
                                    SCBranchVCCNZ, SCBranchVCCZ)
    from .Finalize import _isA, branchTarget
    conditions = {SCBranchSCC0: ("SCC", "=="), SCBranchSCC1: ("SCC", "!="),
                  SCBranchVCCZ: ("VCC", "=="), SCBranchVCCNZ: ("VCC", "!="),
                  SCBranchExecZ: ("EXEC", "=="), SCBranchExecNZ: ("EXEC", "!=")}
    successors = [frame.names[successor.index] for successor in block.successors]
    if not successors:
        return nodes.Return()
    last = block.instructions[-1] if block.instructions else None
    condition = next((c for cls, c in conditions.items() if _isA(last, cls)), None)
    if condition and len(set(successors)) == 2:
        return nodes.CondGoto(nodes.Pred(*condition, label=branchTarget(last)),
                              successors[0], successors[1])
    return nodes.Goto(successors[0])


def girProgram(frame):
    """`frame` as a GIR Program: each block's swaps as a phase bind on every edge that leaves it,
    from which GIR derives the transfers and the phis."""
    generations, streams = sorted(frame.contract.generations.values()), frame.streams
    gens = {g.id: nodes.Gen(g.id, g.ring) for g in generations}
    facts = _actionFacts(frame)
    names = frame.names
    prog = nodes.Program(entry=names[0] if names else "entry",
                         meta={"buffer_depths": {streams[g.id][0]: g.ring for g in generations}},
                         gens={("%s.%s" % streams[g.id], 0): gens[g.id] for g in generations})
    for block in frame.blocks:
        prog.add_block(nodes.Block(phase=names[block.index], body=_body(block, frame, facts, gens),
                                   term=_terminator(block, frame)))
    for block in frame.blocks:
        swaps = frame.swaps.get(block.index, {})
        binds = {gens[g.id]: Relative(_SWAP_AXIS, swaps[streams[g.id]] % g.ring)
                 for g in generations if swaps.get(streams[g.id], 0) % g.ring}
        label = names[block.index]
        for target in nodes.successor_labels(prog.blocks[label]):
            prog.edge_semantics[(label, target)] = EdgeSemantics(
                carried_axes=(_SWAP_AXIS,) if binds else (), phase_bind=dict(binds))
    rederive_edge_state(prog)
    return prog


def girText(frame):
    """`frame` as `.gir` text: `girProgram` rendered by the `gir_text` that renders a loop-model
    kernel's GIR, without the contract. GIR would derive that from its own numbering of the
    actions, not the recorder's, and StinkyTofu gets the recorder's contract."""
    generations = " ".join("gen%d=%s.%s" % (gen, *frame.streams[gen])
                           for gen in sorted(frame.contract.generations))
    return ("# GIR view of a recorded kernel's frame: Finalize derived it from the finished body of\n"
            "# a kernel written without the loop model; it is not a program the kernel came from.\n"
            "# kernel: %s\n"
            "# generations: %s\n" % (frame.kernelName, generations or "-")
            + gir_text(girProgram(frame), contract=False))
