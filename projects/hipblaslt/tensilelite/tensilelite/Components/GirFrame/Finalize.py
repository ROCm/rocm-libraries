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

The frame follows the swaps the recorder marked. Each stream of each operand's LDS address is a
generation of the buffers that operand rotates through (`LdsStorageMap.ringOf`), and its phase on
entering a block is the number of its swaps control has run through, so a phase is what the hardware
address says on every path. The tokens
were chosen along the program-order path to a block, its reference path (`referencePredecessors`),
so an access names its token as a delta from the swaps on that path, its block's text frame. Every
anchor transition carries a relative incoming of the swaps in the block it leaves, and is declared
as an edge. The contract also states each block's text frame, so StinkyTofu can turn a generation
and delta back into the token.

Where the writer keeps its workgroup barriers, each one between the first and the last item of the
span is an action too, a fence that names the buffers it guards in its own block's text frame.

`Attach` hands the contract to StinkyTofu; a kernel written without the loop model gets no other.
"""

from dataclasses import dataclass, field

from ...Lowering.gir.st_contract import FrameContract, Generation, Incoming, Text, cfg_edges
from .Divergence import branchTarget, waveDivergentBranches
from .Recorder import (ACCESS, ANCHOR, FENCE, NOTE, OPERANDS, READ_STREAM, RESET, SWAP,
                       TENSOR_STREAM, UNSECTIONED, WRITE_STREAM, ActionRecord, GirFrameCheckError,
                       addressStreams, dropNotes, dropTokens, recorderOf)

#: Generation ids follow the operands, then these streams.
STREAMS = (READ_STREAM, TENSOR_STREAM, WRITE_STREAM)


@dataclass(eq=False)
class Block:
    """One basic block of the analysed span, as StinkyTofu's CFGBuilderPass makes it."""
    index: int
    label: str = ""  # its label, or "" for an entry or for the piece after a branch
    instructions: list = field(default_factory=list)
    #: (action id, provisional id) of each stamped instruction, in program order.
    actions: list = field(default_factory=list)
    successors: list = field(default_factory=list, repr=False)

    @property
    def anchor(self):
        """The block's first action, which every action of the block names, or None."""
        return self.actions[0][0] if self.actions else None


@dataclass
class LegacyFrame:
    """The blocks and actions of a recorded kernel's analysed span, and the contract StinkyTofu gets
    for it."""
    kernelName: str
    blocks: list
    #: action id -> (its ActionRecord, its block).
    actions: dict
    #: action id -> the LDS buffers its instructions name (`ActionRecord.buffers`).
    buffers: dict = field(default_factory=dict)
    #: The name StinkyTofu gives each block (`blockNames`), by block index.
    names: list = field(default_factory=list)
    #: (module name, class name) of each LDS instruction of the span without GIR action data. K1
    #: refuses any, so only a kernel emitted with K1 off has one: the GIR frame differential's
    #: fault injection turns it off to check that FrameDiff finds a missing stamp on its own.
    untagged: list = field(default_factory=list)
    #: Its generations are the streams below, `entry` being a stream's phase where control enters
    #: the rotating loop, and its incomings are all relative.
    contract: FrameContract = field(default_factory=FrameContract)
    #: generation id -> the (operand, stream) of the LDS address whose buffer it says.
    streams: dict = field(default_factory=dict)
    #: block index -> {(operand, stream): the swaps the recorder marked in the block}.
    swaps: dict = field(default_factory=dict)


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


def spanWithModules(body):
    """`[(item, names of the modules enclosing it)]` for the items of `body` StinkyTofu analyses,
    in program order: from the first top-level item holding a buffer, global, flat or tensor load
    through the last top-level `loopBody` (the converter's `loopWithPrefetch` group), extended to
    the end of the last `noLoadLoopBody`. Gfx1250Backend's region adaptor runs the GIR frame passes
    on that one range."""
    from rocisa.code import Module
    top = body.items()
    start = next((index for index, item in enumerate(top) if _holdsPrefetchLoad(item)), None)
    loopBody = max((index for index, item in enumerate(top)
                    if isinstance(item, Module) and item.name == "loopBody"), default=None)
    if start is None or loopBody is None or start > loopBody:
        return []
    flat = [(index, item, names) for index, topItem in enumerate(top)
            for item, names in _walk(topItem, (body.name,))]
    first = next(position for position, (index, _, _) in enumerate(flat) if index == start)
    last = max(position for position, (index, _, _) in enumerate(flat) if index == loopBody)
    last = max([last] + [position for position, (_, _, names) in enumerate(flat)
                         if "noLoadLoopBody" in names])
    return [(item, names) for _, item, names in flat[first:last + 1]]


def takeTrailingFills(body):
    """Move what `body` holds from behind its last `loopBody` up to its last action into that module,
    when no no-load loop follows. PrefetchAcrossPersistent then fills the next tile's first buffer
    there: ReuseAcrossPersistent behind its reuse copy, HalfPLR in one block behind its loop, which
    the copies of the loop body jump to. StinkyTofu's region ends with the last `loopBody`, so it
    would not see that fill. Only for a kernel GIR owns, whose fences it places itself. Returns how
    many items it moved."""
    from rocisa.code import Module
    from ...ir import sched_is_instruction
    top = body.items()
    names = [item.name if isinstance(item, Module) else "" for item in top]
    if "loopBody" not in names or any("noLoadLoopBody" in inner
                                      for item in top for _, inner in _walk(item)):
        return 0
    last = len(names) - 1 - names[::-1].index("loopBody")
    acting = [index for index in range(last + 1, len(top))
              if any(sched_is_instruction(leaf) and leaf.getGirActionData() is not None
                     for leaf, _ in _walk(top[index]))]
    if not acting:
        return 0
    for item in top[last + 1:acting[-1] + 1]:
        top[last].add(item)
    body.setItems(top[:last + 1] + top[acting[-1] + 1:])
    return acting[-1] - last


def clusterHandshakeBarriers(body):
    """`{id: barrier}` of the workgroup barriers of `body` that belong to a cluster handshake: those
    in a module that holds a cluster-scope barrier itself. Every wave must have finished its reads
    before the elected one releases a peer's LDS buffer, so the barrier has to stay ahead of the
    cluster signal, where a fence GIR places next to the fill would not be."""
    from rocisa.code import Module
    from ...ir import sched_is_barrier, sched_rocisa_view
    found, modules = {}, [body]
    while modules:
        items = modules.pop().items()
        modules += [item for item in items if isinstance(item, Module)]
        barriers = [item for item in items if sched_is_barrier(item)]
        if any(sched_rocisa_view(item).clusterScope for item in barriers):
            found.update((id(item), item) for item in barriers
                         if not sched_rocisa_view(item).clusterScope)
    return found


def handOver(frame, handshakes=()):
    """Hand the region of `frame` to GIR, for a legacy kernel it owns: no workgroup barrier may be
    left between GIR's first and last action, since GIR's fence placement would take it for a fence
    it did not place, and the region's instructions lose their memory tokens, which the GIR action
    data replaces. `handshakes` holds the ids of the barriers that stay
    (`clusterHandshakeBarriers`), which GIR takes for the fences they are. Returns how many
    instructions lost their tokens."""
    from ...ir import sched_is_barrier, sched_rocisa_view
    span = [inst for block in frame.blocks for inst in block.instructions]
    actions = [index for index, inst in enumerate(span) if inst.getGirActionData() is not None]
    if actions:
        left = [_text(inst) for inst in span[actions[0]:actions[-1]]
                if sched_is_barrier(inst) and not sched_rocisa_view(inst).clusterScope
                and id(inst) not in handshakes]
        if left:
            raise GirFrameCheckError("%s: %d workgroup barrier(s) left where GIR places the LDS "
                                     "fences, such as %s" % (frame.kernelName, len(left), left[:3]))
    return dropTokens(span)


def isBranch(inst):
    """Whether `inst` ends a block. A call (s_swappc_b64) lowers to no branch, so control runs on
    past it."""
    from rocisa.instruction import BranchInstruction, SSwapPCB64
    return _isA(inst, BranchInstruction) and not _isA(inst, SSwapPCB64)


def fallsThrough(inst):
    """Whether control can reach the next block after `inst`, the last instruction of a block, or
    None for a block that holds only its label."""
    from rocisa.instruction import (SCBranchExecNZ, SCBranchExecZ, SCBranchSCC0, SCBranchSCC1,
                                    SCBranchVCCNZ, SCBranchVCCZ, SEndpgm)
    conditional = (SCBranchSCC0, SCBranchSCC1, SCBranchVCCZ, SCBranchVCCNZ, SCBranchExecZ,
                   SCBranchExecNZ)
    if _isA(inst, SEndpgm):
        return False
    return inst is None or not isBranch(inst) or _isA(inst, conditional)


def splitBlocks(span):
    """The basic blocks of `span`, linked: a block starts at every label and after every branch,
    and its successors are its branch's target when that label lies in the span, then the next
    block when control falls through."""
    from rocisa.code import Label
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
            afterBranch = isBranch(item)
    byLabel = {block.label: block for block in blocks if block.label}
    for block in blocks:
        last = block.instructions[-1] if block.instructions else None
        if last is not None and isBranch(last) and branchTarget(last) in byLabel:
            block.successors.append(byLabel[branchTarget(last)])
    for block, after in zip(blocks, blocks[1:]):
        if fallsThrough(block.instructions[-1] if block.instructions else None):
            block.successors.append(after)
    return blocks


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


def backEdges(blocks):
    """`{(latch index, header index)}`: the edges StinkyTofu's loop detection takes for back edges,
    those a depth-first walk from the entry, in successor order, finds into a block it has not
    left."""
    if not blocks:
        return set()
    onPath, done, back = set(), set(), set()
    stack = [(blocks[0], iter(blocks[0].successors))]
    onPath.add(blocks[0].index)
    while stack:
        block, successors = stack[-1]
        successor = next(successors, None)
        if successor is None:
            stack.pop()
            onPath.discard(block.index)
            done.add(block.index)
        elif successor.index in onPath:
            back.add((block.index, successor.index))
        elif successor.index not in done:
            onPath.add(successor.index)
            stack.append((successor, iter(successor.successors)))
    return back


def anchorTransitions(blocks, back):
    """Every `CfgEdge` between the anchored blocks of `blocks`, `back` being its `backEdges`."""
    return cfg_edges({block.index: block.anchor for block in blocks if block.anchor is not None},
                     {block.index: [successor.index for successor in block.successors]
                      for block in blocks}, back)


def loops(blocks, back):
    """`[(header index, body indices)]`, one natural loop per back edge as StinkyTofu's loop
    detection collects it: the header, and every block that reaches the latch without passing
    through the header."""
    predecessors = {block.index: [] for block in blocks}
    for block in blocks:
        for successor in block.successors:
            predecessors[successor.index].append(block.index)
    out = []
    for latch, header in sorted(back):
        body = {header, latch}
        work = [latch] if latch != header else []
        while work:
            for predecessor in predecessors[work.pop()]:
                if predecessor not in body:
                    body.add(predecessor)
                    work.append(predecessor)
        out.append((header, frozenset(body)))
    return out


def innermostLoops(blocks, natural):
    """`{block index: loop}`: the smallest of `natural` holding each block that lies in one."""
    out = {}
    for block in blocks:
        containing = [loop for loop in natural if block.index in loop[1]]
        if containing:
            out[block.index] = min(containing, key=lambda loop: len(loop[1]))
    return out


def rotatingBlocks(blocks, loopOf, swaps, actions):
    """The blocks that say which loop holds the generations: those in a loop that have a marked swap.

    ExpandPointerSwap's two loop copies reach their buffers by offset, and when local writes fill
    those too, only the exits of the loop swap. No loop then moves a phase, so any one of them can
    hold the generations and the others, such as AdaptiveGemmNTAB's copies of the main loop, pass
    them through: it is the first loop with an access of a buffer that rotates."""
    swapping = {index for index in swaps if index in loopOf}
    accessed = {block.index for record, block in actions.values()
                if record.kind == ACCESS and record.rotating and block.index in loopOf}
    if swapping or not accessed:
        return swapping
    first = loopOf[min(accessed)]
    return {index for index in accessed if loopOf[index] == first}


def rotatingLoop(blocks, loopOf, rotating, kernelName=""):
    """The loop the generations rotate in, which `rotating` (`rotatingBlocks`) lies in.

    StinkyTofu maps each generation to one loop and restarts the generation at `entry` wherever
    control enters that loop's header. An incoming at the header itself overrides the restart, so
    the header must hold an action. A loop the swaps do not run in, such as CompactLoopStore's in
    the optimized no-load loop's global write, only holds storages that do not rotate."""
    found = {loopOf[index] for index in rotating}
    if len(found) != 1:
        raise GirFrameCheckError("%s: the marked swaps lie in %d loops, but each LDS address stream "
                                 "is one generation and rotates in one StinkyTofu loop"
                                 % (kernelName, len(found)))
    loop = next(iter(found))
    header = blocks[loop[0]]
    if header.anchor is None:
        raise GirFrameCheckError("%s: the generations rotate in the loop at %s but its header holds "
                                 "no action, so StinkyTofu would restart every generation on "
                                 "entering it"
                                 % (kernelName, header.label or "block %d" % header.index))
    return loop


def checkLoopMapping(contract, streams, accessed, blockOf, loopOf, loop, kernelName=""):
    """Refuse a contract StinkyTofu would map a generation of to another loop than `loop`.

    StinkyTofu takes the one loop a generation's incomings land in, else the loop most of its
    accesses lie in. `accessed` names the blocks of each generation's accesses, `streams` the LDS
    address it follows."""
    for gen in contract.generations:
        landing = {loopOf.get(blockOf[incoming.dst].index)
                   for incoming in contract.incomings if incoming.gen == gen} - {None}
        voters = {loopOf.get(index) for index in accessed.get(gen, ())} - {None}
        if landing != {loop} and voters != {loop}:
            raise GirFrameCheckError("%s: generation %s.%s lands in %d loops and its accesses do "
                                     "not tie it to the loop its swaps rotate in"
                                     % (kernelName, *streams[gen], len(landing)))


def referencePredecessors(blocks, back, detours=frozenset(), rotating=frozenset()):
    """`{block index: predecessor index}`: the block each block's reference path comes from, of
    its predecessors that control reaches and that do not reach it by a back edge the one latest
    in program order, but one behind a block of `rotating` before one that skips them all.

    The reference path is the program-order path to a block. It runs every loop once, so where
    fused all-to-all writes the code a skipped main loop runs behind the loop, it still comes down
    the loop, whose swaps `rotating` holds. Past a branch whose arms rejoin it comes down the arm
    written last, but not down one of `detours`, the blocks holding a swap the tokens do not
    follow, while another arm rejoins it. An arm that never reaches the block, such as the
    optimized no-load loop that leaves through the global write, is not on it, and neither is code
    control never reaches, such as the tile-mapping code the cluster PAP handoff branches over,
    which falls through into the label the branch jumps to."""
    live = reachable(blocks)
    out = {}
    for block in blocks:
        if block.index not in live:
            continue
        for successor in block.successors:
            if (block.index, successor.index) not in back:
                out.setdefault(successor.index, []).append(block.index)
    behind, work = set(rotating), list(rotating)
    while work:
        source = work.pop()
        for successor in blocks[source].successors:
            if (source, successor.index) not in back and successor.index not in behind:
                behind.add(successor.index)
                work.append(successor.index)
    return {index: max(predecessors,
                       key=lambda source: (source not in detours, source in behind, source))
            for index, predecessors in out.items()}


def reachable(blocks, start=0):
    """The indices of the blocks control reaches from block `start`, the span's entry by default."""
    if not blocks:
        return set()
    seen, work = {start}, [blocks[start]]
    while work:
        for successor in work.pop().successors:
            if successor.index not in seen:
                seen.add(successor.index)
                work.append(successor)
    return seen


def _swapsByBlock(actions):
    """`{block index: {(operand, stream): swaps}}` of the swaps the recorder marked."""
    swaps = {}
    for record, block in actions.values():
        if record.kind == SWAP:
            counts = swaps.setdefault(block.index, {})
            for member in record.members:
                counts[(member, record.stream)] = counts.get((member, record.stream), 0) + 1
    return swaps


def _generationsOf(actions, stamped, ringOf):
    """`{(operand, stream): Generation}` for every stream a swap moves or a rotating access names."""
    keys = {key for counts in _swapsByBlock(actions).values() for key in counts}
    for block, pairs in stamped.items():
        for (action, _), (_, data) in zip(block.actions, pairs):
            record = actions[action][0]
            keys.update((OPERANDS[access["operand"]], record.streamOf(index))
                        for index, access in enumerate(data["accesses"]) if record.streamOf(index))
    ordered = sorted(keys, key=lambda key: (OPERANDS.index(key[0]), STREAMS.index(key[1])))
    return {key: Generation(index, ringOf(key[0])) for index, key in enumerate(ordered)}


def textFrames(blocks, references, swaps, generations):
    """`{block index: {generation id: phase}}`: the swaps of each generation on the reference
    path to the block, before it."""
    frames = {}
    for block in blocks:
        chain, index = [], block.index
        while index not in frames and index in references and index not in chain:
            chain.append(index)
            index = references[index]
        frames.setdefault(index, {generation.id: 0 for generation in generations.values()})
        for index in reversed(chain):
            reference = references[index]
            frame = dict(frames[reference])
            for key, count in swaps.get(reference, {}).items():
                generation = generations[key]
                frame[generation.id] = (frame[generation.id] + count) % generation.ring
            frames[index] = frame
    return frames


def _framed(access, stream, generations, frame):
    """`access` named as a delta from `frame`, the text frame of its block, when its storage
    rotates in `stream`; one that does not rotate ("") keeps its absolute slot."""
    if not stream:
        return dict(access)
    generation = generations[(OPERANDS[access["operand"]], stream)]
    return dict(access, gen=generation.id, absolute=-1,
                gdelta=(access["absolute"] - frame[generation.id]) % generation.ring)


def _kindOf(value):
    from rocisa.instruction import GirActionKind
    for kind in (GirActionKind.Other, GirActionKind.Ds, GirActionKind.Tensor, GirActionKind.Wmma,
                 GirActionKind.Fence, GirActionKind.Anchor):
        if kind.value == value:
            return kind
    raise GirFrameCheckError("GIR action kind %r is not a GirActionKind" % (value,))


def _text(inst):
    from ...ir import sched_rocisa_view
    return str(sched_rocisa_view(inst)).split("//")[0].strip()


def ldsInstructions(spanModules):
    """`[(module name, instruction)]` of the LDS instructions of a `spanWithModules` list: ds reads
    and writes, tensor_load_to_lds and tensor_store_from_lds. A ds_bpermute touches no LDS memory
    and is not one."""
    from rocisa.instruction import (DSBPermuteB32, DSLoadInstruction, DSStoreInstruction,
                                    TensorLoadToLds, TensorStoreFromLds)
    kinds = (DSLoadInstruction, DSStoreInstruction, TensorLoadToLds, TensorStoreFromLds)
    return [(names[-1] if names else "-", item) for item, names in spanModules
            if _isA(item, kinds) and not _isA(item, DSBPermuteB32)]


def checkCoverage(lds, kernelName=""):
    """K1: every LDS instruction of the span (`ldsInstructions`) carries GIR action data, so an
    access no entry point described cannot slip past StinkyTofu."""
    missing = [inst for _, inst in lds if inst.getGirActionData() is None]
    if missing:
        raise GirFrameCheckError("%s: %d of the %d LDS instructions in the region StinkyTofu "
                                 "analyses carry no GIR action data, such as %s"
                                 % (kernelName, len(missing), len(lds),
                                    [_text(inst) for inst in missing[:3]]))


def checkAddressWrites(span, records, kernel, kernelName=""):
    """K5: once a stream of an operand has been accessed or swapped, only a marked swap or TDM
    descriptor rebuild writes its LDS address, so a helper that marks nothing cannot move a phase
    behind the frame's back. A write before then sets the address the stream starts from, and so does
    one ahead of the first action of a later compute section, which starts its streams afresh.
    `records` maps each provisional action id to its ActionRecord."""
    from ...ir import sched_is_instruction
    used, unmarked, section, sectionStart = set(), [], 0, 0
    for item in span:
        if not sched_is_instruction(item):
            continue
        data = item.getGirActionData()
        if data is None:
            if used.intersection(addressStreams(item, kernel)):
                unmarked.append(item)
            continue
        record = records[data["action_id"]]
        if record.kind in UNSECTIONED:
            continue
        if record.section != section:
            # The writes since the last action set this section's addresses.
            del unmarked[sectionStart:]
            used, section = set(), record.section
        sectionStart = len(unmarked)
        if record.kind == SWAP:
            used.update((member, record.stream) for member in record.members)
        elif record.rotating:
            used.update((OPERANDS[access["operand"]], record.stream)
                        for access in data["accesses"])
    if unmarked:
        raise GirFrameCheckError("%s: %d instruction(s) write an LDS address the frame already "
                                 "follows without being marked as a swap, such as %s"
                                 % (kernelName, len(unmarked),
                                    [_text(item) for item in unmarked[:3]]))


def checkResets(blocks, records, kernelName=""):
    """K5 after a reset: a TDM descriptor rebuild that puts its sets back at buffer 0 takes their
    tensor streams out of the frame, so no access of those streams in its compute section may follow
    it on any path."""
    for block in blocks:
        for position, inst in enumerate(block.instructions):
            data = inst.getGirActionData()
            if data is None or records[data["action_id"]].kind != RESET:
                continue
            section = records[data["action_id"]].section
            reset = {(member, TENSOR_STREAM) for member in records[data["action_id"]].members}
            after = list(block.instructions[position + 1:])
            for index in sorted(set().union(*(reachable(blocks, successor.index)
                                              for successor in block.successors))):
                after += blocks[index].instructions
            for later in after:
                laterData = later.getGirActionData()
                record = records[laterData["action_id"]] if laterData is not None else None
                if record is None or record.kind != ACCESS or not record.rotating \
                        or record.section != section:
                    continue
                if reset & {(OPERANDS[access["operand"]], record.stream)
                            for access in laterData["accesses"]}:
                    raise GirFrameCheckError("%s: %s accesses an LDS stream that %s put back at "
                                             "buffer 0, which the frame does not follow"
                                             % (kernelName, _text(later), _text(inst)))


#: What K6 calls an access of a stream, and what holds the LDS address it goes to.
_ADDRESSED_BY = {TENSOR_STREAM: ("fills", "descriptor"), READ_STREAM: ("reads", "read address"),
                 WRITE_STREAM: ("writes", "write address")}


def checkTokenPhases(blocks, stamped, actions, generations, frames, kernelName=""):
    """K6: a TDM fill writes the buffer its descriptor points at, and an LDS read reads the one its
    address points at, or `ActionRecord.ahead` buffers past it, so its token names that buffer:
    the phase of its stream on entering its block, moved on by the swaps the block makes before the
    access and by `ahead`. The frame derives each access's gdelta from its token, so a token one
    swap behind the address would otherwise pass for an access of the other buffer, and StinkyTofu
    would order the wrong pair."""
    wrong = []
    for block in blocks:
        moved, swapped = {}, set()
        for (action, _), (inst, data) in zip(block.actions, stamped[block]):
            record = actions[action][0]
            if record.kind == SWAP:
                if action not in swapped:
                    swapped.add(action)
                    for member in record.members:
                        moved[(member, record.stream)] = moved.get((member, record.stream), 0) + 1
                continue
            if record.kind != ACCESS or not record.rotating or record.stream not in _ADDRESSED_BY:
                continue
            verb, address = _ADDRESSED_BY[record.stream]
            for access in data["accesses"]:
                key = (OPERANDS[access["operand"]], record.stream)
                generation = generations[key]
                points = (frames[block.index][generation.id] + moved.get(key, 0)
                          + record.ahead) % generation.ring
                if access["absolute"] % generation.ring != points:
                    wrong.append("%s %s buffer %d of %s, its %s buffer %d"
                                 % (_text(inst), verb, access["absolute"], key[0], address, points))
    if wrong:
        raise GirFrameCheckError("%s: %d TDM fill(s) or LDS read(s) carry the token of another LDS "
                                 "buffer than the one their address points at, such as %s"
                                 % (kernelName, len(wrong), wrong[:3]))


def checkFixedPhases(blocks, stamped, actions, ringOf, kernelName=""):
    """K6 for a kernel whose swaps lie in no loop, as when ReuseAcrossPersistent unrolls its main loop:
    each access goes to one buffer however control got there, so its token names that buffer itself
    and StinkyTofu needs no generation. Follow the swaps along every path, not only the reference
    path, and refuse an access that goes to another buffer on one of them. A compute section sets its
    LDS addresses first, so its streams start at buffer 0."""
    wrong, work = {}, [(0, 0, frozenset())]
    seen = set(work)
    while work:
        index, section, phases = work.pop()
        phases, swapped = dict(phases), set()
        for (action, _), (inst, data) in zip(blocks[index].actions, stamped[blocks[index]]):
            record = actions[action][0]
            if record.kind in UNSECTIONED:
                continue
            if record.section != section:
                section, phases = record.section, {}
            if record.kind == SWAP and action not in swapped:
                swapped.add(action)
                for member in record.members:
                    key = (member, record.stream)
                    phases[key] = (phases.get(key, 0) + 1) % ringOf(member)
            if record.kind != ACCESS or not record.rotating or record.stream not in _ADDRESSED_BY:
                continue
            verb, address = _ADDRESSED_BY[record.stream]
            for access in data["accesses"]:
                operandName = OPERANDS[access["operand"]]
                ring = ringOf(operandName)
                points = (phases.get((operandName, record.stream), 0) + record.ahead) % ring
                if access["absolute"] % ring != points:
                    wrong["%s %s buffer %d of %s, its %s buffer %d on one path"
                          % (_text(inst), verb, access["absolute"], operandName, address, points)] = True
        for successor in blocks[index].successors:
            state = (successor.index, section, frozenset(phases.items()))
            if state not in seen:
                seen.add(state)
                work.append(state)
    if wrong:
        raise GirFrameCheckError("%s: %d TDM fill(s) or LDS read(s) carry the token of another LDS "
                                 "buffer than the one their address points at, such as %s"
                                 % (kernelName, len(wrong), list(wrong)[:3]))


def fillOf(block, records):
    """Map each local write of `block` to the first one of the fill it is part of, both by their
    provisional ids. Each wave writes its own part of a buffer, with as many stores as its share
    takes, so no fence belongs between them. A fill ends where its write address swaps and where the
    buffer is read: a store past either belongs to a later one."""
    first, open_ = {}, {}
    for inst in block.instructions:
        data = inst.getGirActionData()
        if data is None:
            continue
        record = records[data["action_id"]]
        if record.kind != ACCESS:
            for member in record.members if record.stream == WRITE_STREAM else ():
                open_ = {key: value for key, value in open_.items() if key[0] != member}
            continue
        slots = [(OPERANDS[access["operand"]], access["absolute"]) for access in data["accesses"]]
        if record.stream == WRITE_STREAM:
            for slot in slots:
                first.setdefault(data["action_id"], open_.setdefault(slot, data["action_id"]))
        else:
            for slot in slots:
                open_.pop(slot, None)
    return first


def describeFences(writer, body, span):
    """Settle the barriers of a kernel that keeps the writer's: every workgroup barrier of `span`
    is a fence, one that names no buffer guarding nothing. StinkyTofu does not analyse the code
    outside `span`, so a barrier there loses its data."""
    from rocisa.instruction import GirActionKind
    from ...ir import sched_is_barrier
    records = writer.girActions.records
    inSpan = {id(item) for item in span}
    for item in body.flatitems():
        if not sched_is_barrier(item) or id(item) in inSpan:
            continue
        data = item.getGirActionData()
        if data is not None and records[data["action_id"]].kind in (FENCE, NOTE):
            item.clearGirActionData()
    checkFences(span, records, writer.states.kernelName)
    for item in _workgroupBarriers(span):
        if item.getGirActionData() is None:
            action = writer.girActions.add(ActionRecord(FENCE))
            item.setGirActionData(action, action, GirActionKind.Fence, [])


def _workgroupBarriers(span):
    from ...ir import sched_is_barrier, sched_rocisa_view
    return [item for item in span
            if sched_is_barrier(item) and not sched_rocisa_view(item).clusterScope]


def checkFences(span, records, kernelName=""):
    """Every buffer a workgroup barrier of `span` names is one of an access that needs the barrier.
    Otherwise it would come from nothing the contract describes. `records` maps each provisional
    action id to its ActionRecord."""
    wrong = []
    for item in _workgroupBarriers(span):
        data = item.getGirActionData()
        if data is None:
            continue
        named = set(records[data["action_id"]].buffers or ())
        guarded = {access["absolute"] for access in data["accesses"]}
        if named != guarded:
            wrong.append("%s naming buffers %s but guarding %s"
                         % (_text(item), sorted(named), sorted(guarded)))
    if wrong:
        raise GirFrameCheckError("%s: %d workgroup barrier(s) in the region StinkyTofu analyses "
                                 "name a buffer no described access explains, such as %s"
                                 % (kernelName, len(wrong), wrong[:3]))


def checkLowering(frame, records):
    """The contract gives StinkyTofu every token of a lowered kernel, so each instruction must get
    from it the LDS buffers the recorder noted, which the barrier planner went by. This derives the
    tokens as `GirLowerToMemTokenPass` does: each access of a generation from its block's text frame
    and its own delta, any other from its slot. `records` maps each provisional action id to its
    ActionRecord."""
    phase = {(text.anchor, text.gen): text.phase for text in frame.contract.texts}
    wrong = []
    for block in frame.blocks:
        stamped = [(inst, inst.getGirActionData()) for inst in block.instructions]
        stamped = [(inst, data) for inst, data in stamped if data is not None]
        for (_, provisional), (inst, data) in zip(block.actions, stamped, strict=True):
            given = {access["absolute"] if access["absolute"] >= 0
                     else (phase[(data["anchor_action"], access["gen"])] + access["gdelta"])
                     % access["ring"] for access in data["accesses"]}
            noted = set(records[provisional].buffers or ())
            if given != noted:
                wrong.append("%s: the contract gives tokens %s but the recorder %s"
                             % (_text(inst), sorted(given), sorted(noted)))
    if wrong:
        raise GirFrameCheckError("%s: %d instruction(s) of a lowered kernel would get the token of "
                                 "another LDS buffer than they name, such as %s"
                                 % (frame.kernelName, len(wrong), wrong[:3]))


def _labelParents(module):
    """`(module holding it, index, label)` for every label under `module`, in program order."""
    from rocisa.code import Label, Module
    for index, item in enumerate(module.items()):
        if isinstance(item, Module):
            yield from _labelParents(item)
        elif isinstance(item, Label):
            yield module, index, item


def anchorEmptyBlocks(writer, body):
    """Give each empty block that a branch of the span reaches a scheduling fence, placed right
    after its label, which emits nothing and carries an action of its own.

    StinkyTofu drops a block with no instruction into the block before it, so a path through it
    disappears from the frame analysis, and a guard arm may then name the wrong block. Such a block
    is a branch target or the fall-through of one, and gets an `ANCHOR` action. The GIR frame
    counter-flow refuses a kernel whose path reaches a consumer through it unfenced. Returns True
    when it inserted a fence."""
    from rocisa.instruction import GirActionKind, SSchedulingFence
    span = [item for item, _ in spanWithModules(body)]
    blocks = splitBlocks(span)
    # Only what control reaches from the start: an empty block it never reaches has no path for
    # StinkyTofu to lose, and an anchor there would be an action the frame cannot reach.
    live = reachable(blocks)
    reached = {successor.index for index in live for successor in blocks[index].successors}
    empty = {block.label for block in blocks
             if block.index in reached and block.label and not block.instructions}
    if not empty:
        return False
    for module, _, label in list(_labelParents(body)):
        if label.getLabelName() not in empty:
            continue
        # An earlier insertion in the same module moves the label, so find it again.
        items = list(module.items())
        index = next(position for position, item in enumerate(items) if item is label)
        action = writer.girActions.add(ActionRecord(ANCHOR))
        fence = SSchedulingFence(comment="GIR guard anchor")
        fence.setGirActionData(action, action, GirActionKind.Anchor, [])
        items.insert(index + 1, fence)
        module.setItems(items)
    return True


def divergentLabels(body, blocks, kernelName=""):
    """The labels of `blocks`, the blocks of `body`'s analysed span, that a branch only some waves take
    jumps to (`waveDivergentBranches`), in program order. The wave index a branch of the span tests
    can come from code ahead of the span, so this looks at the whole body."""
    leaves = [item for item, _ in _walk(body)]
    targets = {id(leaves[branch]): leaves[label].getLabelName()
               for branch, label in waveDivergentBranches(leaves).items()}
    inSpan = {block.label for block in blocks if block.label}
    out = []
    for position, block in enumerate(blocks):
        last = block.instructions[-1] if block.instructions else None
        if id(last) not in targets:
            continue
        label = targets[id(last)]
        if label in inSpan:
            out.append(label)
        elif any(after.anchor is not None for after in blocks[position + 1:]):
            raise GirFrameCheckError("%s: only some waves branch to %s, past the end of the region "
                                     "StinkyTofu analyses, so no fence may follow the branch"
                                     % (kernelName, label))
    return list(dict.fromkeys(out))


def nameActions(writer, body):
    """Name the actions the recorder stamped in `body`, their anchors and their frames; returns
    the frame and its contract."""
    from ...ir import sched_is_instruction, sched_rocisa_view
    kernelName = writer.states.kernelName
    anchorEmptyBlocks(writer, body)
    spanModules = spanWithModules(body)
    span = [item for item, _ in spanModules]
    if getattr(writer.states, "girFencing", False):
        describeFences(writer, body, span)
    # An access or barrier of the span that is only noted is one the contract misses: `checkFences`
    # has refused such a barrier, and `checkCoverage` refuses such an access.
    dropNotes(body, writer.girActions.records)
    inSpan = {id(item) for item in span}
    strays = [_text(item) for item in body.flatitems()
              if sched_is_instruction(item) and id(item) not in inSpan
              and item.getGirActionData() is not None]
    if strays:
        raise GirFrameCheckError("%s: %d instruction(s) carry GIR action data outside the region "
                                 "StinkyTofu analyses, such as %s"
                                 % (kernelName, len(strays), strays[:3]))
    records = writer.girActions.records
    lds = ldsInstructions(spanModules)
    checkCoverage(lds, kernelName)
    checkAddressWrites(span, records, writer.states.kernel, kernelName)

    blocks = splitBlocks(span)
    checkResets(blocks, records, kernelName)
    frame = LegacyFrame(kernelName, blocks, {}, names=blockNames(blocks),
                        untagged=[(module, type(sched_rocisa_view(inst)).__name__)
                                  for module, inst in lds
                                  if inst.getGirActionData() is None])
    actions = frame.actions
    stamped = {}
    for block in blocks:
        pairs = [(inst, inst.getGirActionData()) for inst in block.instructions]
        stamped[block] = [(inst, data) for inst, data in pairs if data is not None]
        named = {}
        fills = fillOf(block, records)
        for _, data in stamped[block]:
            provisional = fills.get(data["action_id"], data["action_id"])
            if provisional not in named:
                named[provisional] = len(actions)
                actions[named[provisional]] = (records[provisional], block)
            frame.buffers.setdefault(named[provisional], set()).update(
                records[data["action_id"]].buffers or ())
            block.actions.append((named[provisional], provisional))
    if not actions:
        return frame

    reached = reachable(blocks)
    unreached = [block for block in blocks if block.anchor is not None and block.index not in reached]
    if unreached:
        raise GirFrameCheckError("%s: control never reaches the actions at %s from the start of "
                                 "the region StinkyTofu analyses"
                                 % (kernelName, [block.label or block.index for block in unreached[:3]]))
    ringOf = recorderOf(writer).storages.ringOf
    back = backEdges(blocks)
    generations = _generationsOf(actions, stamped, ringOf)
    swaps = frame.swaps = _swapsByBlock(actions)
    detours = {block.index for record, block in actions.values() if record.detour}
    loopOf = innermostLoops(blocks, loops(blocks, back))
    rotating = rotatingBlocks(blocks, loopOf, swaps, actions)
    contract = frame.contract
    if not getattr(writer.states, "girFencing", False):
        contract.divergentLabels = divergentLabels(body, blocks, kernelName)
    if swaps and not rotating:
        checkFixedPhases(blocks, stamped, actions, ringOf, kernelName)
        for block in blocks:
            for (action, _), (inst, data) in zip(block.actions, stamped[block]):
                inst.setGirActionData(action, block.anchor, _kindOf(data["kind"]), data["accesses"])
        contract.cfgEdges = anchorTransitions(blocks, back)
        return frame
    sections = {record.section for record, _ in actions.values() if record.kind not in UNSECTIONED}
    if len(sections) > 1:
        raise GirFrameCheckError("%s: %d compute sections rotate their LDS buffers in a loop, but a "
                                 "generation follows one" % (kernelName, len(sections)))
    frames = textFrames(blocks, referencePredecessors(blocks, back, detours, rotating), swaps,
                        generations)
    checkTokenPhases(blocks, stamped, actions, generations, frames, kernelName)
    accessed = {}
    for block in blocks:
        for (action, _), (inst, data) in zip(block.actions, stamped[block]):
            record = actions[action][0]
            accesses = [_framed(access, record.streamOf(index), generations, frames[block.index])
                        for index, access in enumerate(data["accesses"])]
            if record.kind != FENCE:
                for access in accesses:
                    accessed.setdefault(access["gen"], set()).add(block.index)
            inst.setGirActionData(action, block.anchor, _kindOf(data["kind"]), accesses)

    contract.cfgEdges = anchorTransitions(blocks, back)
    if not generations:
        return frame
    frame.streams = {generation.id: key for key, generation in generations.items()}
    contract.texts = [Text(block.anchor, gen, phase) for block in blocks if block.anchor is not None
                      for gen, phase in sorted(frames[block.index].items())]
    if not swaps:
        # No marked swap, as in a PGR0 kernel, whose region is its loop body alone: every block
        # runs under the entry frame, so no loop has to hold a generation with an incoming.
        contract.generations = {generation.id: generation for generation in generations.values()}
        return frame
    loop = rotatingLoop(blocks, loopOf, rotating, kernelName)
    contract.generations = {
        generation.id: generation._replace(entry=frames[loop[0]][generation.id])
        for generation in generations.values()}
    # A transition that moves no phase needs no incoming, except into the rotating loop: there it
    # overrides the restart at the header, and it is what maps the generation to that loop.
    blockOf = {block.anchor: block for block in blocks if block.anchor is not None}
    incomings = set()
    for source, destination, _ in contract.cfgEdges:
        into = loopOf.get(blockOf[destination].index)
        for key, generation in generations.items():
            value = swaps.get(blockOf[source].index, {}).get(key, 0) % generation.ring
            if value or into == loop:
                incomings.add(Incoming(destination, source, generation.id, value, True))
    contract.incomings = sorted(incomings)
    checkLoopMapping(contract, frame.streams, accessed, blockOf, loopOf, loop, kernelName)
    return frame
