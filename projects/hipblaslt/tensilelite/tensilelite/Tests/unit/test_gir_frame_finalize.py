# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Naming a recorded kernel's actions: the span StinkyTofu analyses, its blocks and their edges, the
actions and anchors in program order, and the frame the marked swaps give them."""

import types

import pytest
import rocisa
from rocisa.code import Label, Module
from rocisa.container import DSModifiers, sgpr, vgpr
from rocisa.instruction import (DSBPermuteB32, DSLoadB64, DSStoreB32, Instruction, SBarrier,
                                 SBitcmp1B32, SBranch, SCBranchSCC0, SCBranchSCC1, SCmpEQU32,
                                 SEndpgm, SMovB32, SNop, SSetPCB64, SSwapPCB64, TensorLoadToLds,
                                 VMovB32)

from tensilelite.Components.GirFrame import Finalize, FrameDiff, LegacyDump, Recorder
from tensilelite.Components.GirFrame.Recorder import GirFrameCheckError
from tensilelite.Lowering.gir.st_contract import (CfgEdge, FrameContract, Generation, Incoming,
                                                  Text, install_contract)
from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit

A = Recorder.OPERANDS.index("A")


def _read(comment=""):
    return DSLoadB64(dst=vgpr(0, 2), src=vgpr(2), ds=DSModifiers(offset=0), comment=comment)


def _load():
    return TensorLoadToLds(sgpr(0, 4), sgpr(4, 8), None, None, comment="")


def _tdmAddressWrite():
    return SMovB32(dst=sgpr("tdmAGroup0+1"), src=0, comment="")


def _module(name, *items):
    module = Module(name)
    for item in items:
        module.add(item)
    return module


def _stamp(inst, provisional):
    return Recorder._stamp(inst, Recorder.Stamp(provisional, "Ds", ()))


def _writer(records, ring=2):
    states = types.SimpleNamespace(kernelName="k", numLDSBlk=ring, kernel={},
                                   ldsTokens=Recorder.LdsTokenState())
    return types.SimpleNamespace(states=states, girActions=types.SimpleNamespace(records=records))


class _Recording:
    """Stamps and records, as the recorder makes them, for a hand-written body."""

    def __init__(self, ring=2):
        self.records = {}
        self.ring = ring
        self.section = 0

    def _new(self, record):
        self.records[len(self.records)] = record._replace(section=self.section)
        return len(self.records) - 1

    def read(self, token, inst=None, ahead=0):
        action = self._new(Recorder.ActionRecord(Recorder.ACCESS, Recorder.READ_STREAM, True,
                                                 ahead=ahead, buffers=(token,)))
        access = {"is_write": False, "operand": A, "ring": self.ring, "gen": -1, "gdelta": 0,
                  "absolute": token, "cross_agent": True}
        return Recorder._attachTokens(inst or _read(), [token],
                                     Recorder.Stamp(action, "Ds", (access,)))

    def fill(self, token):
        action = self._new(Recorder.ActionRecord(Recorder.ACCESS, Recorder.TENSOR_STREAM, True,
                                                 buffers=(token,)))
        access = {"is_write": True, "operand": A, "ring": self.ring, "gen": -1, "gdelta": 0,
                  "absolute": token, "cross_agent": True}
        return Recorder._attachTokens(_load(), [token], Recorder.Stamp(action, "Tensor", (access,)))

    def write(self, token, ahead=0):
        action = self._new(Recorder.ActionRecord(Recorder.ACCESS, Recorder.WRITE_STREAM, True,
                                                 ahead=ahead, buffers=(token,)))
        access = {"is_write": True, "operand": A, "ring": self.ring, "gen": -1, "gdelta": 0,
                  "absolute": token, "cross_agent": True}
        return Recorder._attachTokens(DSStoreB32(dstAddr=vgpr(4), src=vgpr(5),
                                                 ds=DSModifiers(offset=0), comment=""),
                                      [token], Recorder.Stamp(action, "Ds", (access,)))

    def swap(self, stream, instructions=1, detour=False):
        """One swap of `stream`, marked on each of `instructions` instructions as `swap` marks
        the module a swap helper emits."""
        action = self._new(Recorder.ActionRecord(Recorder.SWAP, stream, True, ("A",),
                                                 detour=detour))
        data = Recorder.Stamp(action, "Other")
        marked = [Recorder._stamp(SNop(0, "swap"), data) for _ in range(instructions)]
        return marked[0] if instructions == 1 else _module("swap", *marked)

    def rebuild(self, keeps):
        kind = Recorder.REBUILD if keeps else Recorder.RESET
        action = self._new(Recorder.ActionRecord(kind, Recorder.TENSOR_STREAM, members=("A",)))
        return Recorder._stamp(_tdmAddressWrite(), Recorder.Stamp(action, "Other"))

    def epilogueRead(self):
        action = self._new(Recorder.ActionRecord(Recorder.ACCESS, Recorder.READ_STREAM, False))
        access = {"is_write": False, "operand": A, "ring": self.ring, "gen": -1, "gdelta": 0,
                  "absolute": 0, "cross_agent": True}
        return Recorder._stamp(_read(), Recorder.Stamp(action, "Ds", (access,)))


def _named(inst):
    data = inst.getGirActionData()
    return data["action_id"], data["anchor_action"], [
        {key: access[key] for key in ("gen", "gdelta", "absolute")} for access in data["accesses"]]


def test_the_span_runs_from_the_first_load_through_the_last_no_load_loop_body():
    setup, loop, nll, tail = _read("setup"), _read("loop"), _read("nll"), _read("tail")
    body = _module("body",
                   _module("prologue", SNop(0, "")),
                   _module("setupNewTile", _load(), setup),
                   _module("loopBody", loop),
                   _module("noLoadLoop", _module("noLoadLoopBody", nll), Label("toPGR1end", "")),
                   _module("tailLoop", tail))
    span = [item for item, _ in Finalize.spanWithModules(body)]
    assert [item.comment for item in span if isinstance(item, DSLoadB64)] == ["setup", "loop", "nll"]
    assert not any(isinstance(item, Label) for item in span)
    assert Finalize.spanWithModules(_module("body", _module("loopBody", loop))) == []


def test_a_block_starts_at_every_label_and_after_every_branch():
    far = SSetPCB64(sgpr(0, 2))
    far.longBranchLabel = "label_Far"
    span = [Label("A", ""), _read(), SCBranchSCC1(labelName="label_B", comment=""), _read(),
            Label("B", ""), Label("C", ""), far, _read(), SBranch(labelName="label_A", comment="")]
    blocks = Finalize.splitBlocks(span)
    assert [(block.label, len(block.instructions)) for block in blocks] \
        == [("label_A", 2), ("", 1), ("label_B", 0), ("label_C", 1), ("", 2)]
    assert [Finalize.branchTarget(inst) for inst in (span[2], far)] == ["label_B", "label_Far"]


def _successors(blocks):
    return [[successor.index for successor in block.successors] for block in blocks]


def test_successors_are_the_branch_target_then_the_next_block_when_control_falls_through():
    span = [_read(), SSwapPCB64(dst=sgpr(0, 2), src=sgpr(2, 2)), _read(),
            SCBranchSCC1(labelName="label_Out", comment=""),
            Label("L", ""), _read(), SCBranchSCC0(labelName="label_L", comment=""),
            _read(), SBranch(labelName="label_E", comment=""),
            Label("E", ""), SEndpgm(), Label("Dead", "")]
    blocks = Finalize.splitBlocks(span)
    assert [(block.label, len(block.instructions)) for block in blocks] \
        == [("", 4), ("label_L", 2), ("", 2), ("label_E", 1), ("label_Dead", 0)]
    assert _successors(blocks) == [[1], [1, 2], [3], [], []]


def test_the_walk_finds_the_back_edges_and_every_transition_between_anchors():
    span = [Label("E", ""), _read(), SCBranchSCC1(labelName="label_X", comment=""),
            Label("H", ""), _read(), SCBranchSCC0(labelName="label_H", comment=""),
            Label("M", ""), SNop(0, ""), Label("X", ""), _read()]
    blocks = Finalize.splitBlocks(span)
    for index, anchor in ((0, 0), (1, 1), (3, 2)):
        blocks[index].actions.append((anchor, anchor))
    back = Finalize.backEdges(blocks)
    assert _successors(blocks) == [[3, 1], [1, 2], [3], []]
    assert back == {(1, 1)}
    assert Finalize.loops(blocks, back) == [(1, frozenset({1}))]
    assert Finalize.anchorTransitions(blocks, back) \
        == [(0, 1, False), (0, 2, False), (1, 1, True), (1, 2, False)]


def test_a_fill_behind_the_last_loop_body_joins_the_region():
    """`takeTrailingFills` moves the code up to the last fill, and leaves what follows it."""
    rec = _Recording()
    refill, between, behind = rec.fill(0), SNop(0, "between"), SNop(0, "behind")
    body = _module("body", _module("setupNewTile", rec.fill(0)), _module("loopBody", rec.read(0)),
                   _module("closeLoop", between), _module("prefetch", refill), _module("store", behind))
    assert Finalize.takeTrailingFills(body) == 2 and Finalize.takeTrailingFills(body) == 0
    assert [item.name for item in body.items()] == ["setupNewTile", "loopBody", "store"]
    span = [item for item, _ in Finalize.spanWithModules(body)]
    assert refill in span and between in span and behind not in span
    assert refill in [inst for block in Finalize.nameActions(_writer(rec.records), body).blocks
                      for inst in block.instructions]


def test_a_no_load_loop_ends_the_region_behind_its_own_fills():
    rec = _Recording()
    body = _module("body", _module("loopBody", rec.fill(0), rec.read(0)),
                   _module("noLoadLoop", _module("noLoadLoopBody", rec.fill(0))))
    assert Finalize.takeTrailingFills(body) == 0 and len(body.items()) == 2


def _rotatingKernel():
    """A fill, a swap and a fill before the loop; a loop trip reading one buffer and filling it
    again, swapping both streams, the TDM address before the fill as at PrefetchGlobalRead 2; a
    drain read after it. Returns its stamped instructions."""
    rec = _Recording()
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    fill0, swap0, fill1 = rec.fill(0), rec.swap(tensor), rec.fill(1)
    read0, swap1, swap2, refill = rec.read(0), rec.swap(read), rec.swap(tensor), rec.fill(0)
    drain, swap3 = rec.read(1), rec.swap(read)
    body = _module("body",
                   _module("setupNewTile", fill0, swap0, fill1),
                   _module("loopBody", Label("LoopBeginL", ""), read0, swap1, swap2, refill,
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")),
                   _module("noLoadLoop", _module("noLoadLoopBody", drain, swap3)))
    return rec, body, (fill0, fill1, read0, refill, drain)


def test_a_region_without_a_swap_runs_every_generation_under_the_entry_frame():
    """A PGR0 kernel's region is its loop body alone: it fills a buffer and reads it, and the swaps
    lie outside it."""
    rec = _Recording()
    body = _module("body", _module("loopBody", rec.fill(0), rec.read(0)))
    frame = Finalize.nameActions(_writer(rec.records), body)
    assert [(*frame.streams[g.id], g.entry) for g in sorted(frame.contract.generations.values())] == [
        ("A", Recorder.READ_STREAM, 0), ("A", Recorder.TENSOR_STREAM, 0)]
    assert frame.contract.incomings == []


def test_a_kernel_without_a_generation_still_frames_each_reachable_block():
    """StinkyTofu writes a frame with no phases for each block of such a kernel, and so does the
    frontend."""
    rec, body, _ = _rotatingKernel()
    frame = Finalize.nameActions(_writer(rec.records), body)
    frame.contract.generations = {}
    assert LegacyDump.reachableFrames(frame) == {block.index: {()} for block in frame.blocks}


def test_the_frame_counts_the_swaps_on_the_way_and_names_each_token_from_its_block():
    rec, body, (fill0, fill1, read0, refill, drain) = _rotatingKernel()
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    frame = Finalize.nameActions(_writer(rec.records), body)
    readGen, tensorGen = 0, 1
    assert [_named(inst) for inst in (fill0, fill1, read0, refill, drain)] == [
        (0, 0, [{"gen": tensorGen, "gdelta": 0, "absolute": -1}]),
        (2, 0, [{"gen": tensorGen, "gdelta": 1, "absolute": -1}]),
        (3, 3, [{"gen": readGen, "gdelta": 0, "absolute": -1}]),
        (6, 3, [{"gen": tensorGen, "gdelta": 1, "absolute": -1}]),
        (7, 7, [{"gen": readGen, "gdelta": 0, "absolute": -1}])]
    assert frame.streams == {readGen: ("A", read), tensorGen: ("A", tensor)}
    assert frame.contract.generations == {readGen: (readGen, 2, 0), tensorGen: (tensorGen, 2, 1)}
    assert frame.contract.cfgEdges == [(0, 3, False), (3, 3, True), (3, 7, False)]
    # The phases the tokens were named from: a gdelta plus its block's text phase is the token.
    assert frame.contract.texts == [
        (0, readGen, 0), (0, tensorGen, 0), (3, readGen, 0), (3, tensorGen, 1), (7, readGen, 1),
        (7, tensorGen, 0)]
    assert frame.contract.incomings == [
        (3, 0, readGen, 0, True), (3, 0, tensorGen, 1, True), (3, 3, readGen, 1, True),
        (3, 3, tensorGen, 1, True), (7, 3, readGen, 1, True), (7, 3, tensorGen, 1, True)]


def test_three_buffers_turn_once_a_trip_and_a_skipped_loop_arrives_behind():
    """tdm3's ring: two fills before the loop, a trip reading the oldest buffer and filling the
    third, and a branch past the loop into the no-load loop. The tokens name the buffers of the
    path that runs the loop once. The skip reaches the no-load loop's read without the trip's read
    swap, so there the frame names the buffer the first fill wrote, one behind its token."""
    rec = _Recording(ring=3)
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    fill0, swap0, fill1, swap1 = rec.fill(0), rec.swap(tensor), rec.fill(1), rec.swap(tensor)
    read0, swap2, fill2, swap3 = rec.read(0), rec.swap(read), rec.fill(2), rec.swap(tensor)
    drain, swap4 = rec.read(1), rec.swap(read)
    body = _module("body",
                   _module("setupNewTile", fill0, swap0, fill1, swap1,
                           SCBranchSCC1(labelName="label_LoopEnd", comment="")),
                   _module("loopBody", Label("LoopBeginL", ""), read0, swap2, fill2, swap3,
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")),
                   _module("noLoadLoop",
                           _module("noLoadLoopBody", Label("LoopEnd", ""), drain, swap4)))
    frame = Finalize.nameActions(_writer(rec.records, ring=3), body)
    readGen, tensorGen = 0, 1
    assert [_named(inst) for inst in (fill0, fill1, read0, fill2, drain)] == [
        (0, 0, [{"gen": tensorGen, "gdelta": 0, "absolute": -1}]),
        (2, 0, [{"gen": tensorGen, "gdelta": 1, "absolute": -1}]),
        (4, 4, [{"gen": readGen, "gdelta": 0, "absolute": -1}]),
        (6, 4, [{"gen": tensorGen, "gdelta": 0, "absolute": -1}]),
        (8, 8, [{"gen": readGen, "gdelta": 0, "absolute": -1}])]
    assert frame.streams == {readGen: ("A", read), tensorGen: ("A", tensor)}
    assert frame.contract.generations == {readGen: (readGen, 3, 0), tensorGen: (tensorGen, 3, 2)}
    assert frame.contract.cfgEdges == [(0, 4, False), (0, 8, False), (4, 4, True), (4, 8, False)]
    assert frame.contract.incomings == [
        (4, 0, readGen, 0, True), (4, 0, tensorGen, 2, True), (4, 4, readGen, 1, True),
        (4, 4, tensorGen, 1, True), (8, 0, tensorGen, 2, True), (8, 4, readGen, 1, True),
        (8, 4, tensorGen, 1, True)]
    # (read, tensor) phases on entering the no-load loop: skipped, after one trip, after two.
    assert LegacyDump.reachableFrames(frame)[2] == {(0, 2), (1, 0), (2, 1)}


def test_the_frontend_dump_states_the_frames_the_swaps_reach_and_the_tokens():
    rec, body, _ = _rotatingKernel()
    frame = Finalize.nameActions(_writer(rec.records), body)
    (front,) = FrameDiff.parse(LegacyDump.frontendDump(frame, "k", 2))
    assert front.header == {"side": "frontend", "mode": "legacy"}
    assert [(b["label"], b["anchor"], b["succ"]) for b in front.of("block")] == [
        ("entry", "0", "label_LoopBeginL"),
        ("label_LoopBeginL", "3", "label_LoopBeginL,label_LoopBeginL_1"),
        ("label_LoopBeginL_1", "7", "-")]
    assert [(a["id"], a["tokens"]) for a in front.of("action")
            if not a["kind"].startswith("swap")] == [("0", "0"), ("2", "1"), ("3", "0"),
                                                     ("6", "0"), ("7", "1")]
    assert sorted((f["block"], f["phases"]) for f in front.of("frame")) == [
        ("entry", "0:0,1:0"), ("label_LoopBeginL", "0:0,1:1"), ("label_LoopBeginL", "0:1,1:0"),
        ("label_LoopBeginL_1", "0:0,1:1"), ("label_LoopBeginL_1", "0:1,1:0")]
    assert front.of("stat") == [{"tagged": "9", "untagged_lds": "0"}]
    assert ["gen", "0", "ring=2", "entry=0"] in front.contract
    assert ["incoming", "dst=3", "src=3", "gen=1", "value=1", "relative=1"] in front.contract


def test_with_k1_off_the_frontend_dump_names_an_lds_instruction_without_action_data(monkeypatch):
    monkeypatch.setattr(Finalize, "checkCoverage", lambda lds, kernelName="": None)
    rec, body, _ = _rotatingKernel()
    noLoadLoopBody = body.items()[-1].items()[0]
    noLoadLoopBody.add(_read("unstamped"))
    (front,) = FrameDiff.parse(LegacyDump.frontendDump(Finalize.nameActions(_writer(rec.records),
                                                                             body), "k", 2))
    assert front.of("stat")[0]["untagged_lds"] == "1"
    assert front.of("untagged") == [{"module": "noLoadLoopBody", "type": "DSLoadB64"}]


def test_the_gir_view_names_each_access_by_generation_and_each_block_s_swaps_as_its_transfer():
    rec, body, _ = _rotatingKernel()
    text = LegacyDump.girText(Finalize.nameActions(_writer(rec.records), body))
    assert "# generations: gen0=A.read gen1=A.tensor" in text
    blocks = {chunk.split(":", 1)[0]: chunk for chunk in text.split("\nBlock ")[1:]}
    # A Program always grows an exit block. A Return does not name it, so the renderer's
    # reverse postorder lists that unreachable block first.
    assert list(blocks) == ["end", "entry", "label_LoopBeginL", "label_LoopBeginL_1"]
    assert "phi:" not in blocks["end"] and "term: <none>" in blocks["end"]
    assert [line.strip() for line in blocks["label_LoopBeginL"].splitlines()] == [
        "label_LoopBeginL:",
        "phi:  gen0:A.read/r0 = phi(entry:forward, label_LoopBeginL:forward) ring=2",
        "phi:  gen1:A.tensor/r0 = phi(entry:forward, label_LoopBeginL:forward) ring=2",
        "ds_load     A.shared[gen0[v]] -> A.register",
        "Mark  swap {'stream': 'read', 'operands': 'A'}",
        "Mark  swap {'stream': 'tensor', 'operands': 'A'}",
        "tensor_load A.global -> A.shared[gen1[v+1]]",
        "term: CondGoto('SCC == 0' [label_LoopBeginL] -> label_LoopBeginL, else label_LoopBeginL_1)"]
    assert "phi:" not in blocks["entry"] and "phi:" not in blocks["label_LoopBeginL_1"]
    assert "term: Return" in blocks["label_LoopBeginL_1"] and "\ncontract:" not in text
    edges = text.split("\nedges:\n", 1)[1].split("\n\n", 1)[0]
    assert [line.strip() for line in edges.splitlines()] == [
        "entry -> label_LoopBeginL: pred=- axes=('swap',) flags=-",
        "gen0:A.read/r0: semantic=Identity transfer=Identity",
        "gen1:A.tensor/r0: semantic=Relative(swap,+1) transfer=Advance(+1)",
        "label_LoopBeginL -> label_LoopBeginL: pred=SCC == 0 axes=('swap',) flags=('latch',)",
        "gen0:A.read/r0: semantic=Relative(swap,+1) transfer=Advance(+1)",
        "gen1:A.tensor/r0: semantic=Relative(swap,+1) transfer=Advance(+1)",
        "label_LoopBeginL -> label_LoopBeginL_1: pred=SCC != 0 axes=('swap',) flags=('exit',)",
        "gen0:A.read/r0: semantic=Relative(swap,+1) transfer=Advance(+1)",
        "gen1:A.tensor/r0: semantic=Relative(swap,+1) transfer=Advance(+1)"]


def test_the_frame_past_the_loop_is_the_one_behind_it_when_the_skipped_loop_s_code_comes_last():
    """Fused all-to-all branches past a loop without trips to code of its own behind the loop. The
    tokens past both still count the loop's swap."""
    rec = _Recording()
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    body = _module("body",
                   _module("setupNewTile", rec.fill(0), rec.swap(tensor), rec.read(0),
                           SCBranchSCC1(labelName="label_Skip", comment="")),
                   _module("loopBody", Label("Begin", ""), rec.read(0), rec.fill(1),
                           rec.swap(tensor), rec.swap(read),
                           SCBranchSCC0(labelName="label_Begin", comment=""),
                           SBranch(labelName="label_Last", comment=""),
                           Label("Skip", ""), SNop(0, "nothing to switch to"), Label("Last", "")),
                   _module("noLoadLoop", _module("noLoadLoopBody", rec.read(1))))
    frame = Finalize.nameActions(_writer(rec.records), body)
    last = frame.blocks[-1].instructions[-1]
    (gen,) = [gen for gen, stream in frame.streams.items() if stream == ("A", read)]
    assert _named(last)[2] == [{"gen": gen, "gdelta": 0, "absolute": -1}]


def test_the_gir_view_marks_an_action_that_moves_no_buffer_with_its_instruction():
    rec = _Recording()
    mailbox = rec._new(Recorder.ActionRecord(Recorder.ACCESS, "", False, storage=Recorder.MAILBOX))
    unnamed = rec._new(Recorder.ActionRecord(Recorder.ACCESS, Recorder.READ_STREAM, False,
                                             storage=Recorder.EPILOGUE))
    body = _module("body",
                   _module("setupNewTile", Recorder._stamp(_load(), Recorder.Stamp(mailbox, "Tensor"))),
                   _module("loopBody", Recorder._stamp(_read(), Recorder.Stamp(unnamed, "Ds"))))
    text = LegacyDump.girText(Finalize.nameActions(_writer(rec.records), body))
    assert "# generations: -" in text
    assert "  Mark  access {'inst': 'tensor_load_to_lds', 'storage': 'mailbox'}" in text
    assert "  Mark  access {'inst': 'ds_read_b64', 'stream': 'read', 'storage': 'epilogue'}" in text


def test_a_branch_to_the_block_after_it_is_one_edge_of_the_gir_view():
    """GIR holds one edge per pair of blocks, so a branch that lands where it falls through is a
    Goto."""
    rec, body, _ = _rotatingKernel()
    (drainBody,) = body.items()[-1].items()
    for item in (SCBranchSCC1(labelName="label_Next", comment=""), Label("Next", ""), SNop(0, "")):
        drainBody.add(item)
    text = LegacyDump.girText(Finalize.nameActions(_writer(rec.records), body))
    assert "term: Goto(label_Next)" in text
    assert [line.strip() for line in text.splitlines() if " -> label_Next:" in line] == [
        "label_LoopBeginL_1 -> label_Next: pred=- axes=('swap',) flags=-"]


def test_an_arm_that_leaves_the_region_is_not_on_the_reference_path_to_a_later_block():
    rec = _Recording()
    read = Recorder.READ_STREAM
    optimized, regular = rec.read(1), rec.read(1)
    body = _module("body",
                   _module("setupNewTile", rec.fill(0)),
                   _module("loopBody", Label("LoopBeginL", ""), rec.read(0), rec.swap(read),
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")),
                   _module("noLoadLoop", SCBranchSCC1(labelName="label_Regular", comment=""),
                           _module("noLoadLoopBody", optimized, rec.swap(read),
                                   SBranch(labelName="label_GW_End", comment="")),
                           Label("Regular", ""),
                           _module("noLoadLoopBody", regular, rec.swap(read))))
    Finalize.nameActions(_writer(rec.records), body)
    assert [_named(inst)[2] for inst in (optimized, regular)] \
        == [[{"gen": 0, "gdelta": 0, "absolute": -1}]] * 2


def test_code_control_never_reaches_is_not_on_the_reference_path_to_the_label_it_falls_into():
    """The cluster PAP handoff branches over tile-mapping code, which falls through into the label
    the branch jumps to. The read after that label comes from the loop's last trip."""
    rec = _Recording()
    read = Recorder.READ_STREAM
    after = rec.read(1)
    body = _module("body",
                   _module("setupNewTile", rec.fill(0)),
                   _module("loopBody", Label("LoopBeginL", ""), rec.read(0), rec.swap(read),
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")),
                   _module("noLoadLoop", SBranch(labelName="label_Join", comment=""),
                           SNop(0, "never run"), Label("Join", ""),
                           _module("noLoadLoopBody", after, rec.swap(read))))
    Finalize.nameActions(_writer(rec.records), body)
    assert _named(after)[2] == [{"gen": 0, "gdelta": 0, "absolute": -1}]


def _loopBody(rec, *items):
    return _module("body", _module("setupNewTile", rec.fill(0)), _module("loopBody", *items))


def test_swaps_in_two_loops_or_under_a_header_without_an_action_are_refused():
    rec = _Recording()
    read = Recorder.READ_STREAM
    twoLoops = _loopBody(rec, Label("L1", ""), rec.read(0), rec.swap(read),
                         SCBranchSCC0(labelName="label_L1", comment=""),
                         Label("L2", ""), rec.read(1), rec.swap(read),
                         SCBranchSCC0(labelName="label_L2", comment=""))
    with pytest.raises(Recorder.GirFrameCheckError, match="swaps lie in 2 loops"):
        Finalize.nameActions(_writer(rec.records), twoLoops)
    rec = _Recording()
    emptyHeader = _loopBody(rec, Label("LoopBeginL", ""), SNop(0, ""), Label("Inner", ""),
                            rec.read(0), rec.swap(read),
                            SCBranchSCC0(labelName="label_LoopBeginL", comment=""))
    with pytest.raises(Recorder.GirFrameCheckError, match="header holds no action"):
        Finalize.nameActions(_writer(rec.records), emptyHeader)


def test_the_local_writes_of_one_fill_are_one_action():
    """A trip fills a buffer with as many stores as a wave's share takes. The write address's swap
    ends the fill, and so does a read of the buffer: the store past it belongs to the next fill."""
    rec = _Recording()
    write = Recorder.WRITE_STREAM
    stores = [rec.write(0), rec.write(0), rec.write(1), rec.write(1)]
    body = _module("body", _module("setupNewTile", rec.fill(0)),
                   _module("loopBody", stores[0], rec.read(1, ahead=1), stores[1], rec.swap(write),
                           *stores[2:]))
    Finalize.nameActions(_writer(rec.records), body)
    actions = [store.getGirActionData()["action_id"] for store in stores]
    assert actions[0] == actions[1] != actions[2] == actions[3]
    rec = _Recording(ring=1)
    first, second = rec.write(0), rec.write(0)
    body = _module("body", _module("setupNewTile", rec.fill(0)),
                   _module("loopBody", first, rec.read(0), second))
    Finalize.nameActions(_writer(rec.records, ring=1), body)
    assert first.getGirActionData()["action_id"] != second.getGirActionData()["action_id"]


def test_a_local_write_carries_the_token_of_the_buffer_its_address_points_at():
    def body(rec, token, ahead):
        return _module("body", _module("setupNewTile", rec.fill(0)),
                       _module("loopBody", rec.write(token, ahead=ahead), rec.read(0),
                               rec.swap(Recorder.WRITE_STREAM)))

    for token, ahead in ((0, 0), (1, 1)):
        rec = _Recording()
        Finalize.nameActions(_writer(rec.records), body(rec, token, ahead))
        rec = _Recording()
        with pytest.raises(Recorder.GirFrameCheckError, match="its write address buffer"):
            Finalize.nameActions(_writer(rec.records), body(rec, 1 - token, ahead))


def test_a_loop_that_reaches_its_buffers_by_offset_holds_the_generations_without_a_swap():
    """ExpandPointerSwap with local writes: neither copy of the loop swaps, only its exit does."""
    rec = _Recording()
    write, read = Recorder.WRITE_STREAM, Recorder.READ_STREAM
    body = _module("body",
                   _module("setupNewTile", rec.fill(0), rec.write(0), rec.swap(write)),
                   _module("loopBody", Label("LoopBeginL", ""), rec.read(0), rec.write(1),
                           rec.read(1, ahead=1), rec.write(0, ahead=1),
                           SCBranchSCC0(labelName="label_LoopBeginL", comment=""), rec.swap(read)),
                   _module("noLoadLoop", _module("noLoadLoopBody", rec.read(1))))
    frame = Finalize.nameActions(_writer(rec.records), body)
    [loop] = [block for block in frame.blocks if block.label == "label_LoopBeginL"]
    assert {incoming.dst for incoming in frame.contract.incomings} >= {loop.anchor}
    assert {("A", read), ("A", write)} <= {frame.streams[gen] for gen in frame.contract.generations}


def test_copies_of_a_loop_that_does_not_swap_pass_the_generations_through():
    """AdaptiveGemmNTAB runs one of several copies of the main loop. None moves a phase, so the first
    holds the generations and a transition into another needs no entry of its own."""
    rec = _Recording()
    read = Recorder.READ_STREAM

    def copy(name, *then):
        return (Label(name, ""), rec.read(0), rec.read(1, ahead=1),
                SCBranchSCC0(labelName="label_" + name, comment=""), *then)

    body = _module("body", _module("setupNewTile", rec.fill(0), rec.fill(0),
                                   SCBranchSCC1(labelName="label_L2", comment="")),
                   _module("loopBody", *copy("L1", SBranch(labelName="label_End", comment="")),
                           *copy("L2"), Label("End", "")),
                   _module("noLoadLoop", _module("noLoadLoopBody", rec.read(0), rec.swap(read))))
    frame = Finalize.nameActions(_writer(rec.records), body)
    anchors = {block.label: block.anchor for block in frame.blocks}
    into = {incoming.dst for incoming in frame.contract.incomings}
    assert anchors["label_L1"] in into and anchors["label_L2"] not in into


def _withStoreLoop(rec, *loopItems):
    return _module("body",
                   _module("setupNewTile", rec.fill(0)),
                   _module("loopBody", Label("LoopBeginL", ""), *loopItems,
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")),
                   _module("noLoadLoop",
                           _module("noLoadLoopBody", Label("CLS", ""), rec.epilogueRead(),
                                   SCBranchSCC1(labelName="label_CLS", comment=""))))


def test_a_loop_the_swaps_do_not_run_in_needs_no_generation():
    rec = _Recording()
    frame = Finalize.nameActions(_writer(rec.records), _withStoreLoop(
        rec, rec.read(0), rec.swap(Recorder.READ_STREAM)))
    assert frame.contract.cfgEdges == [(0, 1, False), (1, 1, True), (1, 3, False), (3, 3, True)]
    assert frame.contract.incomings == [(1, 0, 0, 0, True), (1, 0, 1, 0, True), (1, 1, 0, 1, True),
                                        (1, 1, 1, 0, True), (3, 1, 0, 1, True)]


def test_a_generation_its_accesses_do_not_tie_to_the_rotating_loop_is_refused():
    rec = _Recording()
    body = _withStoreLoop(rec, rec.read(0), rec.swap(Recorder.READ_STREAM),
                          rec.swap(Recorder.TENSOR_STREAM))
    with pytest.raises(Recorder.GirFrameCheckError, match="A.tensor lands in 2 loops"):
        Finalize.nameActions(_writer(rec.records), body)


def test_an_empty_block_control_reaches_gets_an_anchor_of_its_own():
    """The arm that skips the second fill holds nothing. StinkyTofu drops a block without an
    instruction, and the path through it with it, so the block gets an action that emits nothing."""
    from rocisa.instruction import GirActionKind, SSchedulingFence
    rec = _Recording()
    setup = _module("setupNewTile", rec.fill(0), SCBranchSCC1(labelName="label_Short", comment=""),
                    rec.fill(0), SBranch(labelName="label_Join", comment=""),
                    Label("Dead", ""), Label("Short", ""), Label("Join", ""), rec.read(0))
    body = _module("body", setup, _module("loopBody", Label("LoopBeginL", ""), rec.read(0)))
    writer = _writer(rec.records)
    writer.girActions = Recorder.ActionLog()
    writer.girActions.records = rec.records
    frame = Finalize.nameActions(writer, body)
    items = list(setup.items())
    fences = [index for index, item in enumerate(items) if isinstance(item, SSchedulingFence)]
    assert [items[index - 1].getLabelName() for index in fences] == ["label_Short"]
    data = items[fences[0]].getGirActionData()
    assert (data["kind"], data["accesses"]) == (GirActionKind.Anchor.value, [])
    entry, arm, short, join, loop = [block.anchor for block in frame.blocks if block.anchor is not None]
    assert short == data["anchor_action"]
    assert frame.contract.cfgEdges == sorted([
        (entry, arm, False), (entry, short, False), (arm, join, False), (short, join, False),
        (join, loop, False)])


def test_an_action_control_never_reaches_is_refused():
    rec = _Recording()
    body = _module("body",
                   _module("setupNewTile", rec.fill(0),
                           SBranch(labelName="label_LoopBeginL", comment=""), rec.read(0)),
                   _module("loopBody", Label("LoopBeginL", ""), rec.read(0),
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")))
    with pytest.raises(Recorder.GirFrameCheckError, match="never reaches"):
        Finalize.nameActions(_writer(rec.records), body)


def test_actions_are_numbered_in_program_order_and_anchored_at_their_block():
    load, first, second, copy = _load(), _read(), _read(), _read()
    for inst, provisional in ((load, 9), (first, 7), (second, 3), (copy, 7)):
        _stamp(inst, provisional)
    body = _module("body", _module("setupNewTile", load, first, second),
                   _module("loopBody", Label("LoopBeginL", ""), copy))
    records = {3: Recorder.ActionRecord(Recorder.ACCESS, "read", True),
               7: Recorder.ActionRecord(Recorder.ACCESS, "read", True),
               9: Recorder.ActionRecord(Recorder.ACCESS, "tensor", True)}
    frame = Finalize.nameActions(_writer(records), body)
    named = [(inst.getGirActionData()["action_id"], inst.getGirActionData()["anchor_action"])
             for inst in (first, second, copy)]
    assert named == [(1, 0), (2, 0), (3, 3)]
    assert [frame.actions[action][0] for action in (1, 3)] == [records[7], records[7]]
    assert [block.anchor for block in frame.blocks] == [0, 3]


def test_every_lds_instruction_of_the_region_carries_action_data_but_a_permute():
    rec = _Recording()
    permute = DSBPermuteB32(dst=vgpr(0), src0=vgpr(1), src1=vgpr(2), ds=DSModifiers(offset=0))
    covered = _loopBody(rec, Label("LoopBeginL", ""), rec.read(0), rec.swap(Recorder.READ_STREAM),
                        permute, SCBranchSCC0(labelName="label_LoopBeginL", comment=""))
    Finalize.nameActions(_writer(rec.records), covered)
    rec = _Recording()
    missed = _loopBody(rec, Label("LoopBeginL", ""), rec.read(0), _read(),
                       rec.swap(Recorder.READ_STREAM),
                       SCBranchSCC0(labelName="label_LoopBeginL", comment=""))
    with pytest.raises(Recorder.GirFrameCheckError, match="1 of the 3 LDS instructions"):
        Finalize.nameActions(_writer(rec.records), missed)


def test_only_a_marked_swap_moves_an_lds_address_the_frame_follows():
    def body(rec, before, after):
        return _module("body", _module("setupNewTile", rec.fill(0), *before),
                       _module("loopBody", Label("LoopBeginL", ""), rec.read(0), *after,
                               rec.swap(Recorder.READ_STREAM),
                               SCBranchSCC0(labelName="label_LoopBeginL", comment="")))

    def write():
        return VMovB32(dst=vgpr("LocalReadAddrA"), src=0)

    rec = _Recording()
    Finalize.nameActions(_writer(rec.records), body(rec, [write()], []))
    rec = _Recording()
    with pytest.raises(Recorder.GirFrameCheckError, match="1 instruction"):
        Finalize.nameActions(_writer(rec.records), body(rec, [], [write()]))


def _prefetchKernel(rec, refresh, *after):
    """A loop trip filling and reading A, then a next-tile fill in the no-load loop after the
    descriptor `refresh`, and `after` that."""
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    return _module("body", _module("setupNewTile", rec.fill(0), rec.swap(tensor)),
                   _module("loopBody", Label("LoopBeginL", ""), rec.read(0), rec.fill(1),
                           rec.swap(read), rec.swap(tensor),
                           SCBranchSCC0(labelName="label_LoopBeginL", comment="")),
                   _module("noLoadLoop", _module("noLoadLoopBody", *refresh, *after)))


def test_a_marked_rebuild_writes_a_followed_lds_address_and_moves_no_stream(monkeypatch):
    monkeypatch.setattr(Recorder, "tdmFusedGroups", lambda kernel: ())
    monkeypatch.setattr(Recorder, "tdmStashedMembers", lambda kernel: ())

    def named(refresh):
        rec = _Recording()
        fill = rec.fill(0)
        frame = Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, refresh(rec), fill))
        return frame, _named(fill)[2]

    plain, plainFill = named(lambda rec: [])
    rebuilt, rebuiltFill = named(lambda rec: [rec.rebuild(True)])
    assert rebuiltFill == plainFill
    assert (rebuilt.contract, rebuilt.streams, rebuilt.swaps) \
        == (plain.contract, plain.streams, plain.swaps)
    assert sorted(record.kind for record, _ in rebuilt.actions.values()).count(Recorder.REBUILD) == 1
    with pytest.raises(Recorder.GirFrameCheckError, match="1 instruction"):
        named(lambda rec: [_tdmAddressWrite()])


def test_no_access_of_a_stream_follows_its_reset():
    rec = _Recording()
    Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, [rec.fill(0), rec.rebuild(False)],
                                                               rec.read(1)))
    for refresh in (lambda rec: [rec.rebuild(False)],
                    lambda rec: [rec.rebuild(False), Label("NextTile", "")]):
        rec = _Recording()
        with pytest.raises(Recorder.GirFrameCheckError, match="put back at buffer 0"):
            Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, refresh(rec),
                                                                       rec.fill(0)))


def test_a_fill_carries_the_token_of_the_buffer_its_descriptor_points_at():
    """K6: the loop leaves the descriptor at buffer 0, and a swap in the no-load loop moves it on
    to buffer 1 before the fill there. A fill whose token stayed one swap behind is refused."""
    tensor = Recorder.TENSOR_STREAM
    for swaps, points in ((0, 0), (1, 1)):
        rec = _Recording()
        refresh = [rec.swap(tensor) for _ in range(swaps)]
        Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, refresh, rec.fill(points)))
        rec = _Recording()
        refresh = [rec.swap(tensor) for _ in range(swaps)]
        with pytest.raises(Recorder.GirFrameCheckError,
                           match="fills buffer %d of A, its descriptor buffer %d"
                                 % (1 - points, points)):
            Finalize.nameActions(_writer(rec.records),
                                 _prefetchKernel(rec, refresh, rec.fill(1 - points)))


def test_a_swap_marked_on_several_instructions_moves_a_fill_on_once():
    tensor = Recorder.TENSOR_STREAM
    rec = _Recording()
    Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, [rec.swap(tensor, 4)],
                                                               rec.fill(1)))
    rec = _Recording()
    with pytest.raises(Recorder.GirFrameCheckError,
                       match="fills buffer 0 of A, its descriptor buffer 1"):
        Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, [rec.swap(tensor, 4)],
                                                                   rec.fill(0)))


def test_a_fill_of_three_buffers_carries_the_token_of_the_one_its_descriptor_points_at():
    """The loop leaves the descriptor at buffer 2 of three."""
    tensor = Recorder.TENSOR_STREAM
    for swaps, points in ((0, 2), (1, 0), (2, 1)):
        for token in range(3):
            rec = _Recording()
            body = _prefetchKernel(rec, [rec.swap(tensor) for _ in range(swaps)], rec.fill(token))
            if token == points:
                Finalize.nameActions(_writer(rec.records, ring=3), body)
                continue
            with pytest.raises(Recorder.GirFrameCheckError,
                               match="fills buffer %d of A, its descriptor buffer %d"
                                     % (token, points)):
                Finalize.nameActions(_writer(rec.records, ring=3), body)


def test_a_read_carries_the_token_of_the_buffer_its_address_points_at():
    """K6 for reads: the loop leaves the read address at buffer 1 of two or three, and swaps in the
    no-load loop move it on before the read there. Any other token is refused."""
    read = Recorder.READ_STREAM
    for ring in (2, 3):
        for swaps in range(ring):
            for token in range(ring):
                rec = _Recording()
                body = _prefetchKernel(rec, [rec.swap(read) for _ in range(swaps)], rec.read(token))
                points = (1 + swaps) % ring
                if token == points:
                    Finalize.nameActions(_writer(rec.records, ring), body)
                    continue
                with pytest.raises(Recorder.GirFrameCheckError,
                                   match="reads buffer %d of A, its read address buffer %d"
                                         % (token, points)):
                    Finalize.nameActions(_writer(rec.records, ring), body)


def _twoSections(rec, second):
    """Two compute sections without a loop, as ReuseAcrossPersistent emits them: the first runs two
    k-tiles and may leave after the first, and the second sets its addresses again."""
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    leave = SCBranchSCC1(labelName="label_End", comment="")
    first = [rec.fill(0), rec.read(0), rec.swap(tensor), rec.swap(read), leave,
             rec.fill(1), rec.read(1), Label("End", "")]
    rec.section = 1
    return _module("body", _module("loopBody", *first, _tdmAddressWrite(), *second(rec)))


def _tileOfSecond(rec):
    return [rec.fill(0), rec.read(0), rec.swap(Recorder.TENSOR_STREAM), rec.fill(1)]


def test_swaps_outside_every_loop_leave_each_access_the_buffer_it_goes_to():
    """The second section starts at buffer 0 again, whichever way control left the first."""
    rec = _Recording()
    body = _twoSections(rec, _tileOfSecond)
    frame = Finalize.nameActions(_writer(rec.records), body)
    assert not frame.contract.generations
    assert frame.contract.cfgEdges
    accesses = [access for item, _ in Finalize.spanWithModules(body)
                if isinstance(item, Instruction) and item.getGirActionData()
                for access in item.getGirActionData()["accesses"]]
    assert [(access["gen"], access["absolute"]) for access in accesses] \
        == [(-1, 0), (-1, 0), (-1, 1), (-1, 1), (-1, 0), (-1, 0), (-1, 1)]


@pytest.mark.parametrize("second, message", [
    (lambda rec: [rec.fill(1)], "fills buffer 1 of A, its descriptor buffer 0"),
    (lambda rec: [rec.fill(0), rec.swap(Recorder.READ_STREAM), rec.read(0)],
     "reads buffer 0 of A, its read address buffer 1"),
    # An address written between two actions of one section moved behind the frame's back.
    (lambda rec: [rec.fill(0), _tdmAddressWrite(), rec.fill(0)], "without being marked as a swap"),
])
def test_an_access_outside_every_loop_with_another_buffer_s_token_is_refused(second, message):
    rec = _Recording()
    body = _twoSections(rec, second)
    with pytest.raises(Recorder.GirFrameCheckError, match=message):
        Finalize.nameActions(_writer(rec.records), body)


def test_an_access_two_paths_reach_with_different_buffers_is_refused():
    """The exit ahead of the swaps joins the code behind them, where one token cannot name both."""
    rec = _Recording()
    tensor = Recorder.TENSOR_STREAM
    body = _module("body", _module("loopBody", rec.fill(0),
                                   SCBranchSCC1(labelName="label_Join", comment=""),
                                   rec.swap(tensor), Label("Join", ""), rec.fill(1)))
    with pytest.raises(Recorder.GirFrameCheckError, match="descriptor buffer 0 on one path"):
        Finalize.nameActions(_writer(rec.records), body)


def test_two_sections_that_rotate_in_a_loop_are_refused():
    rec = _Recording()
    tensor = Recorder.TENSOR_STREAM
    loop = [rec.fill(0), Label("Loop", ""), rec.swap(tensor), rec.fill(1),
            SCBranchSCC1(labelName="label_Loop", comment="")]
    rec.section = 1
    body = _module("body", _module("loopBody", *loop, rec.fill(0)))
    with pytest.raises(Recorder.GirFrameCheckError, match="2 compute sections"):
        Finalize.nameActions(_writer(rec.records), body)


def test_a_read_ahead_of_its_address_carries_the_token_of_the_buffer_its_offset_reaches():
    """K6 for ExpandPointerSwap: the second copy of the loop reads the buffer after the one its
    address points at, by its own offset. The loop leaves the address at buffer 1."""
    for ahead, points in ((0, 1), (1, 0)):
        rec = _Recording()
        read = rec.read(points, ahead=ahead)
        Finalize.nameActions(_writer(rec.records), _prefetchKernel(rec, [], read))
        rec = _Recording()
        with pytest.raises(Recorder.GirFrameCheckError,
                           match="reads buffer %d of A, its read address buffer %d"
                                 % (1 - points, points)):
            Finalize.nameActions(_writer(rec.records),
                                 _prefetchKernel(rec, [], rec.read(1 - points, ahead=ahead)))


def _twoCopyLoop(rec, token, detour):
    """An ExpandPointerSwap loop: its second copy reads buffer 1 by offset, and it is left after
    either copy. The exit after the first swaps the read address, as `detour` when the tokens past
    the join do not follow it; the read there carries `token`."""
    tensor, read = Recorder.TENSOR_STREAM, Recorder.READ_STREAM
    return _module("body",
                   _module("setupNewTile", rec.fill(0), rec.swap(tensor)),
                   _module("loopBody", Label("LoopBeginL", ""), rec.read(0), rec.fill(1),
                           rec.swap(tensor),
                           SCBranchSCC1(labelName="label_Odd", comment=""),
                           rec.read(1, ahead=1), rec.fill(0), rec.swap(tensor),
                           SCBranchSCC0(labelName="label_LoopBeginL", comment=""),
                           SBranch(labelName="label_End", comment=""),
                           Label("Odd", ""), rec.swap(read, detour=detour), Label("End", "")),
                   _module("noLoadLoop", _module("noLoadLoopBody", rec.read(token))))


def test_the_reference_path_comes_down_the_exit_the_tokens_follow():
    """The odd exit is written last but swaps the read address without moving the tokens, so past
    the join they name the buffers as the even exit leaves them. StinkyTofu learns from the frame
    that the odd exit arrives one buffer on."""
    rec = _Recording()
    frame = Finalize.nameActions(_writer(rec.records), _twoCopyLoop(rec, 0, detour=True))
    (gen,) = [gen for gen, stream in frame.streams.items() if stream == ("A", Recorder.READ_STREAM)]
    (odd,) = [action for action, (record, _) in frame.actions.items() if record.detour]
    tail = max(edge.dst for edge in frame.contract.cfgEdges)
    assert {edge.src for edge in frame.contract.cfgEdges if edge.dst == tail} > {odd}
    # The other exit arrives in the frame of the block, so only the odd one needs an entry.
    assert [incoming for incoming in frame.contract.incomings
            if incoming.dst == tail and incoming.gen == gen] == [(tail, odd, gen, 1, True)]
    rec = _Recording()
    with pytest.raises(Recorder.GirFrameCheckError,
                       match="reads buffer 0 of A, its read address buffer 1"):
        Finalize.nameActions(_writer(rec.records), _twoCopyLoop(rec, 0, detour=False))


def _withLoopBarrier(barrier):
    """The frame of `_rotatingKernel` with `barrier` between the loop's read and its refill."""
    rec, body, insts = _rotatingKernel()
    loop = next(item for item in body.items() if item.name == "loopBody")
    items = loop.items()
    loop.setItems(items[:2] + [barrier] + items[2:])
    return Finalize.nameActions(_writer(rec.records), body), insts


def test_handing_the_region_over_to_gir_strips_its_tokens():
    rec, body, insts = _rotatingKernel()
    frame = Finalize.nameActions(_writer(rec.records), body)
    assert all(inst.getMemToken() is not None for inst in insts)
    span = [item for item, _ in Finalize.spanWithModules(body)]
    tokened = sum(isinstance(item, Instruction) and item.getMemToken() is not None for item in span)
    assert Finalize.handOver(frame) == tokened == len(insts)
    assert all(inst.getMemToken() is None for inst in insts)
    assert all(inst.getGirActionData() is not None for inst in insts)


def test_a_workgroup_barrier_left_between_gir_s_actions_refuses_the_hand_over():
    """GIR's fence placement would take it for a fence it did not place."""
    use_isa("gfx1250", 32)
    frame, _ = _withLoopBarrier(SBarrier(comment="planner barrier"))
    with pytest.raises(Recorder.GirFrameCheckError, match="1 workgroup barrier"):
        Finalize.handOver(frame)
    frame, insts = _withLoopBarrier(SBarrier(True, True, True, "cluster wait"))
    Finalize.handOver(frame)
    assert all(inst.getMemToken() is None for inst in insts)


def test_the_barrier_of_a_cluster_handshake_stays_where_gir_places_the_fences():
    """Every wave has to finish its reads before one of them signals the cluster."""
    use_isa("gfx1250", 32)
    drain = SBarrier(comment="handshake")
    handshake = _module("handshake", drain, SBarrier(True, False, True, "cluster signal"))
    alone = _module("other", SBarrier(comment="planner barrier"))
    handshakes = Finalize.clusterHandshakeBarriers(_module("body", alone, handshake))
    assert list(handshakes) == [id(drain)]
    frame, insts = _withLoopBarrier(drain)
    Finalize.handOver(frame, handshakes)
    assert all(inst.getMemToken() is None for inst in insts)


def _fencing(rec):
    """A writer that keeps its barriers, with an action log that can name more."""
    log = Recorder.ActionLog()
    log.records = rec.records
    writer = _writer(rec.records)
    writer.states.girFencing = True
    writer.girActions = log
    return writer


def _fence(rec, token, stream, slot=None):
    """A barrier naming buffer `token` that guards buffer `slot` of A's `stream`, "" for one that does
    not rotate."""
    action = rec._new(Recorder.ActionRecord(Recorder.FENCE, guards=(stream,), buffers=(token,)))
    access = {"is_write": False, "operand": A, "ring": rec.ring, "gen": -1, "gdelta": 0,
              "absolute": token if slot is None else slot, "cross_agent": True}
    return Recorder._attachTokens(SBarrier(comment="planner barrier"), [token],
                                  Recorder.Stamp(action, "Fence", (access,)))


def _loopBarriers(rec, body, *barriers):
    """`barriers` between the loop's read and its refill, after the read stream has swapped."""
    loop = next(item for item in body.items() if item.name == "loopBody")
    items = loop.items()
    loop.setItems(items[:3] + list(barriers) + items[3:])


def test_a_fence_names_what_it_guards_from_its_own_block():
    """The refill of buffer 0 needs a barrier: tensor phase 1 on entering the loop, so it is one
    on. A buffer that does not rotate keeps its slot, and a barrier that names no buffer guards none."""
    use_isa("gfx1250", 32)
    rec, body, _ = _rotatingKernel()
    refill, fixed = _fence(rec, 0, Recorder.TENSOR_STREAM), _fence(rec, 0, "")
    bare = SBarrier(comment="bare")
    _loopBarriers(rec, body, refill, fixed, bare)
    frame = Finalize.nameActions(_fencing(rec), body)
    tensorGen = 1
    assert [_named(inst)[1:] for inst in (refill, fixed, bare)] == [
        (3, [{"gen": tensorGen, "gdelta": 1, "absolute": -1}]),
        (3, [{"gen": -1, "gdelta": 0, "absolute": 0}]),
        (3, [])]
    phase = dict(((anchor, gen), phase) for anchor, gen, phase in frame.contract.texts)
    assert (phase[(3, tensorGen)] + 1) % 2 == 0
    assert "kind=fence" in LegacyDump.frontendDump(frame)
    assert 'guards' in LegacyDump.girText(frame)


def test_a_fence_is_in_no_compute_section():
    """The planner adds the fences once every section is written, so their records carry the number
    of the last one wherever they stand. One between a swap and a fill must not start the stream
    over."""
    use_isa("gfx1250", 32)
    rec = _Recording()
    fills = [rec.fill(0), rec.swap(Recorder.TENSOR_STREAM), rec.fill(1)]
    rec.section = 1
    fence = _fence(rec, 1, Recorder.TENSOR_STREAM)
    body = _module("body", _module("loopBody", fills[0], fills[1], fence, fills[2]))
    frame = Finalize.nameActions(_fencing(rec), body)
    assert not frame.contract.generations
    assert _named(fence)[2] == [{"gen": -1, "gdelta": 0, "absolute": 1}]


@pytest.mark.parametrize("barrier", [
    lambda rec: Recorder._stamp(SBarrier(comment=""), Recorder.Stamp(
        rec._new(Recorder.ActionRecord(Recorder.NOTE, buffers=(1,))), "Other")),
    lambda rec: _fence(rec, 1, Recorder.TENSOR_STREAM, slot=0),
], ids=["no guarded access", "another buffer"])
def test_a_barrier_buffer_no_guarded_access_explains_is_refused(barrier):
    use_isa("gfx1250", 32)
    rec, body, _ = _rotatingKernel()
    _loopBarriers(rec, body, barrier(rec))
    with pytest.raises(Recorder.GirFrameCheckError, match="no described access explains"):
        Finalize.nameActions(_fencing(rec), body)


def test_a_fence_outside_the_analysed_span_loses_its_data_and_keeps_its_token():
    use_isa("gfx1250", 32)
    rec, body, _ = _rotatingKernel()
    tail = _fence(rec, 1, Recorder.READ_STREAM)
    body.add(_module("tailLoop", tail))
    Finalize.nameActions(_fencing(rec), body)
    assert tail.getGirActionData() is None and list(tail.getMemToken().tokens) == [1]


def _noted(rec, inst, *buffers):
    action = rec._new(Recorder.ActionRecord(Recorder.NOTE, buffers=buffers))
    return Recorder._stamp(inst, Recorder.Stamp(action, "Other"))


def test_a_note_ends_with_the_contract_and_excuses_no_access_of_the_span():
    """It serves the barrier planner alone: outside the span nothing is left of it, and in the
    span an access that has only a note is one the contract misses."""
    use_isa("gfx1250", 32)
    rec, body, _ = _rotatingKernel()
    tail = [_noted(rec, _read(), 0), _noted(rec, SBarrier(comment=""), 0)]
    body.add(_module("tailLoop", *tail))
    Finalize.nameActions(_fencing(rec), body)
    assert [inst.getGirActionData() for inst in tail] == [None, None]
    rec, body, _ = _rotatingKernel()
    _loopBarriers(rec, body, _noted(rec, _read(), 0))
    with pytest.raises(Recorder.GirFrameCheckError, match="carry no GIR action data"):
        Finalize.nameActions(_fencing(rec), body)


def test_an_action_outside_the_analysed_span_is_refused():
    stray = _stamp(_read(), 0)
    body = _module("body", _module("setupNewTile", _load()), _module("loopBody", _read()),
                   _module("epilogue", stray))
    with pytest.raises(Recorder.GirFrameCheckError, match="outside the region"):
        Finalize.nameActions(_writer({0: Recorder.ActionRecord(Recorder.ACCESS)}), body)


class _Contract:
    """The calls `install_contract` makes on a GirFrameContract."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda **fields: self.calls.append((name, fields))


def test_a_recorded_frame_hands_stinkytofu_one_contract_of_its_records(monkeypatch):
    monkeypatch.setattr(rocisa, "GirFrameContract", _Contract)
    contracts = []
    install_contract(types.SimpleNamespace(setGirFrameContract=contracts.append), FrameContract(
        generations={1: Generation(1, 2, 1), 0: Generation(0, 2)},
        incomings=[Incoming(3, 1, 0, 1, True)],
        cfgEdges=[CfgEdge(1, 3, False), CfgEdge(3, 3, True)], texts=[Text(3, 1, 1)]))
    [contract] = contracts
    assert contract.calls == [
        ("addGeneration", {"id": 0, "ring": 2, "entry": 0}),
        ("addGeneration", {"id": 1, "ring": 2, "entry": 1}),
        ("addIncoming", {"dst": 3, "src": 1, "gen": 0, "value": 1, "relative": True}),
        ("addEdge", {"src": 1, "dst": 3, "back": False}),
        ("addEdge", {"src": 3, "dst": 3, "back": True}),
        ("addText", {"anchor": 3, "gen": 1, "phase": 1})]


def _waveTest():
    return SBitcmp1B32(src0=sgpr("WaveIdx"), src1=0, comment="wave parity")


def test_the_contract_names_the_labels_only_some_waves_branch_to():
    """The wave index can be tested ahead of the span. A trip-count branch is taken by all waves."""
    blocks = [SCBranchSCC1(labelName="label_Odd", comment=""), _read(), Label("Odd", ""),
              SCmpEQU32(src0=sgpr("LoopCounterK"), src1=0, comment=""),
              SCBranchSCC1(labelName="label_Done", comment=""), _read(), Label("Done", ""), _read()]
    body = _module("body", _waveTest(), *blocks)
    assert Finalize.divergentLabels(body, Finalize.splitBlocks(blocks)) == ["label_Odd"]


def test_a_kernel_whose_loop_holds_no_generation_names_those_labels_too():
    """As with ReuseAcrossPersistent, whose swaps lie between the copies of the compute section."""
    rec = _Recording()
    body = _module("body",
                   _module("setupNewTile", rec.fill(0), _waveTest(),
                           SCBranchSCC1(labelName="label_Odd", comment=""), rec.read(0),
                           Label("Odd", ""), rec.read(0), rec.swap(Recorder.READ_STREAM),
                           rec.swap(Recorder.TENSOR_STREAM)),
                   _module("loopBody", SNop(0, "")))
    writer = _writer(rec.records)
    frame = Finalize.nameActions(writer, body)
    assert frame.swaps and not frame.contract.generations
    assert frame.contract.divergentLabels == ["label_Odd"]


def test_only_some_waves_may_not_branch_past_the_region():
    rec = _Recording()
    span = [_waveTest(), SCBranchSCC1(labelName="label_Far", comment=""), rec.epilogueRead()]
    blocks = Finalize.splitBlocks(span)
    body = _module("body", *span, Label("Far", ""))
    assert Finalize.divergentLabels(body, blocks) == []
    blocks[-1].actions.append((0, 0))
    with pytest.raises(Recorder.GirFrameCheckError, match="only some waves branch to label_Far"):
        Finalize.divergentLabels(body, blocks)
