# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The one writer of LDS memory tokens: its tables, its cursors, its entry points and the storage
check."""

import copy
import types

import pytest
from rocisa.code import Module, TextBlock
from rocisa.container import DSModifiers, MemTokenData, sgpr, vgpr
from rocisa.instruction import DSBPermuteB32, DSLoadB64, DSStoreB32, SAddU32, SBarrier, SMovB32, SNop

from tensilelite.Components.GirFrame import Mode as GirFrameMode
from tensilelite.Components.GirFrame import Recorder
from toolchain_test_helpers import use_isa

pytestmark = pytest.mark.unit


def kernel(**overrides):
    base = {"1LDSBuffer": 0, "TDMPlusLdsBuf": 0, "TDMSplitA": 0, "TDMSplitB": 0}
    base.update(overrides)
    return base


def installed(numLDSBlk=2, **overrides):
    k = kernel(**overrides)
    states = types.SimpleNamespace(kernel=k, numLDSBlk=numLDSBlk,
                                   ldsTokens=Recorder.LdsTokenState(),
                                   unrollLoopCopies=1, kernelName="k")
    Recorder.LdsStorageMap.install(states, k)
    # The tokens are what most tests here look at, and nothing reads those of this bare kernel.
    states.girTagging = True
    return states


@pytest.fixture
def dcp(monkeypatch):
    """The DCP token gate: A double-buffered, B single-buffered, so the buffer tokens collapse."""
    monkeypatch.setattr(Recorder, "decoupledSingleBuffered", lambda k: True)
    monkeypatch.setattr(Recorder, "decoupledThickGateRelaxation",
                        lambda k: types.SimpleNamespace(mechanism=Recorder.DCP_THICK_GATE_TOKENS))
    monkeypatch.setattr(Recorder, "decouplePGRBlocks", lambda k: (None, 2, 1))


def tables(states):
    t = states.ldsTokens
    return (t.buffer0, t.buffer1, t.split, t.epilogue)


@pytest.mark.parametrize("overrides, numLDSBlk, expected", [
    ({}, 2, (0, 1, [[0, 2], [1, 6]], 0)),
    ({"_SeparateEpilogueLds": True}, 2, (0, 1, [[0, 2], [1, 6]], 7)),
    ({"1LDSBuffer": 1}, 2, (0, 0, [[1, 2], [1, 2]], 0)),
    ({"1LDSBuffer": 1, "_SeparateEpilogueLds": True}, 2, (0, 0, [[1, 2], [1, 2]], 5)),
    ({"TDMPlusLdsBuf": 1}, 3, (0, 1, [[0, 8], [1, 9], [2, 10]], 0)),
    ({"TDMPlusLdsBuf": 1, "_SeparateEpilogueLds": True}, 3, (0, 1, [[0, 8], [1, 9], [2, 10]], 11)),
])
def test_the_tables_name_each_storage_as_before(overrides, numLDSBlk, expected):
    states = installed(numLDSBlk, **overrides)
    t = states.ldsTokens
    assert tables(states) == expected
    assert t.bufferMeta == 4 and not t.dcpTokenGate
    assert (t.readIdx, t.tensorIdx, t.writeIdx, t.directToLdsIdx, t.lockReadSwap) == (0, 0, 0, 0, False)


def test_the_dcp_gate_collapses_the_buffers_and_keeps_one_cursor_pair_per_side(dcp):
    states = installed(_SeparateEpilogueLds=True)
    t = states.ldsTokens
    assert tables(states) == (0, 0, [[1, 2], [1, 2]], 5)
    assert t.dcpTokenGate and t.dcp == {"A": [0, 1], "B": [2, 2]}
    assert t.sideIdx == {"read": {"A": 0, "B": 2}, "tensor": {"A": 0, "B": 2}}


@pytest.mark.parametrize("overrides, numLDSBlk, expected", [
    ({}, 1, [0, 1, 2, 4, 6]),
    ({}, 2, [0, 1, 2, 4, 6]),
    ({}, 4, [0, 1, 2, 3, 4, 6]),
    ({"_SeparateEpilogueLds": True}, 2, [0, 1, 2, 4, 6, 7]),
    ({"1LDSBuffer": 1}, 1, [0, 1, 2, 4]),
    ({"TDMPlusLdsBuf": 1, "_SeparateEpilogueLds": True}, 3, [0, 1, 2, 4, 8, 9, 10, 11]),
])
def test_the_token_set_covers_every_storage(overrides, numLDSBlk, expected):
    states = installed(numLDSBlk, **overrides)
    t = states.ldsTokens
    tokens = Recorder.LdsStorageMap(states).allTokens()
    assert sorted(tokens) == expected
    assert {t.buffer0, t.buffer1, t.bufferMeta, t.epilogue} <= tokens


def test_the_token_set_covers_both_sides_of_the_dcp_gate(dcp):
    assert sorted(Recorder.LdsStorageMap(installed()).allTokens()) == [0, 1, 2, 4]


def test_two_buffers_toggle_and_three_rotate():
    two = Recorder.LdsCursor(installed())
    assert [two.next(0), two.next(1)] == [1, 0]
    three = Recorder.LdsCursor(installed(3, TDMPlusLdsBuf=1))
    assert [three.next(0), three.next(1), three.next(2)] == [1, 2, 0]


def test_a_read_or_tensor_swap_moves_the_side_cursors_and_a_write_swap_does_not(dcp):
    states = installed()
    t = states.ldsTokens
    cursor = Recorder.LdsCursor(states)
    cursor.swapTensor()
    assert (t.tensorIdx, t.sideIdx["tensor"]) == (0, {"A": 1, "B": 2})
    cursor.swapRead()
    assert t.sideIdx["read"] == {"A": 1, "B": 2}
    cursor.swapWrite()
    cursor.swapDirectToLds()
    assert (t.writeIdx, t.directToLdsIdx) == (0, 0)
    assert (t.sideIdx["tensor"]["A"], t.sideIdx["read"]["A"]) == (1, 1)


def test_a_locked_read_cursor_stays_on_its_buffer():
    states = installed()
    cursor = Recorder.LdsCursor(states)
    cursor.swapRead()
    cursor.lockRead()
    cursor.swapRead()
    assert states.ldsTokens.readIdx == 1


def test_the_tail_loop_starts_every_cursor_at_buffer_zero(dcp):
    states = installed()
    t = states.ldsTokens
    cursor = Recorder.LdsCursor(states)
    for swap in (cursor.swapRead, cursor.swapTensor, cursor.swapWrite, cursor.swapDirectToLds):
        swap()
    cursor.lockRead()
    cursor.resetForTailLoop()
    assert (t.readIdx, t.tensorIdx, t.writeIdx, t.directToLdsIdx) == (0, 0, 0, 0)
    assert t.sideIdx == {"read": {"A": 0, "B": 2}, "tensor": {"A": 0, "B": 2}}
    assert t.lockReadSwap
    assert cursor.tailBarrierTokens() == [0, 1, 2]


def test_the_back_edge_advances_three_buffers_by_the_loop_copies():
    states = installed(3, TDMPlusLdsBuf=1)
    cursor = Recorder.LdsCursor(states)
    assert cursor.backEdgeMap() == {0: 1, 8: 9, 1: 2, 9: 10, 2: 0, 10: 8}
    states.unrollLoopCopies = 2
    assert cursor.backEdgeMap()[0] == 2
    assert Recorder.LdsCursor(installed()).backEdgeMap() == {}


def _ds_read():
    return DSLoadB64(dst=vgpr(0, 2), src=vgpr(2), ds=DSModifiers(offset=0), comment="")


def test_entry_points_tag_the_lds_instructions_and_barriers_they_are_given():
    states = installed()
    recorder = Recorder.GirFrameRecorder(states)
    module = Module("epilogue")
    store = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    module.add(store)
    module.add(SNop(0, ""))
    assert recorder.ldsAccess(module, Recorder.EPILOGUE_LDS, Recorder.WRITE, [0]) is module
    assert list(store.getMemToken().tokens) == [0]
    barrier = SBarrier(comment="")
    recorder.barrier(barrier, [0, 1])
    assert list(barrier.getMemToken().tokens) == [0, 1]
    comp = types.SimpleNamespace(mem_token=None)
    assert recorder.tdmIssue(comp, Recorder.operand("A"), [0]) == [0]
    assert recorder.tdmIssue(comp, Recorder.operand("A"), [0], girTokens=(5,)) == [5]


def test_an_access_that_holds_no_lds_instruction_is_refused():
    """A module without one would leave the access untagged, and another instruction would take a
    token that is not its own."""
    recorder = Recorder.GirFrameRecorder(installed())
    noAccess = Module("no access")
    noAccess.add(SNop(0, ""))
    nop = SNop(0, "")
    for item in (Module("empty"), noAccess, nop):
        with pytest.raises(Recorder.GirFrameCheckError, match="no LDS instruction"):
            recorder.ldsAccess(item, Recorder.EPILOGUE_LDS, Recorder.WRITE)
    assert nop.getMemToken() is None


def test_the_tdm_components_tag_what_they_issue():
    """tdmIssue and tdmStore bind the tokens to the TDM component, which tags each instruction it
    issues; a staged-tile transfer issued before tdmStore is refused."""
    import tensilelite.Component  # noqa: F401  the package imports the TDM components this way
    from tensilelite.Components.TensorDataMover import TensorDataMoverLoad, TensorDataMoverStore
    recorder = Recorder.GirFrameRecorder(installed())
    load = TensorDataMoverLoad()
    for girTokens, expected in ((None, [0]), ((5,), [5])):
        recorder.tdmIssue(load, Recorder.operand("A"), [0], girTokens=girTokens)
        (inst,) = load.issueLoad("tdmAGroup0", "tdmAGroup1", None, None).flatitems()
        assert list(inst.getMemToken().tokens) == expected
    store = recorder.tdmStore(TensorDataMoverStore())
    issued = store.issueStore("g0", "g1").flatitems() + store.issueLoad("g0", "g1").flatitems()
    assert [(type(inst).__name__, list(inst.getMemToken().tokens)) for inst in issued] \
        == [("TensorStoreFromLds", [0]), ("TensorLoadToLds", [0])]
    with pytest.raises(AssertionError, match="tdmStore"):
        TensorDataMoverStore().issueStore("g0", "g1")


def test_a_tdm_load_is_named_once_per_issue():
    """A load issued after the cursor moved must not carry the tokens of the load before it."""
    import tensilelite.Component  # noqa: F401  the package imports the TDM components this way
    from tensilelite.Components.TensorDataMover import TensorDataMoverLoad
    states = installed()
    recorder = Recorder.GirFrameRecorder(states)
    load = TensorDataMoverLoad()

    def issue():
        (inst,) = load.issueLoad("tdmAGroup0", "tdmAGroup1", None, None).flatitems()
        return list(inst.getMemToken().tokens)

    recorder.tdmIssue(load, Recorder.operand("A"), [0])
    assert issue() == [0]
    assert load.mem_token == [0]
    recorder.cursor.swapTensor()
    with pytest.raises(AssertionError, match="tdmIssue"):
        issue()
    recorder.tdmIssue(load, Recorder.operand("A"), [1])
    assert issue() == [1]


def test_a_storage_whose_cursors_leave_no_choice_takes_its_one_token():
    states = installed(_SeparateEpilogueLds=True)
    recorder = Recorder.GirFrameRecorder(states)
    Recorder.LdsCursor(states).swapWrite()
    assert recorder.storages.only(Recorder.LOCAL_WRITES, Recorder.WRITE) == [1]
    assert [recorder.storages.only(storage, Recorder.READ)
            for storage in (Recorder.EPILOGUE_LDS, Recorder.MAILBOX_LDS, Recorder.STAGED_TILE_LDS,
                            Recorder.STORE_REMAP_LDS)] == [[7], [0], [0], [0]]
    store = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    recorder.ldsAccess(store, Recorder.operand("A"), Recorder.WRITE)
    assert list(store.getMemToken().tokens) == [1]
    barrier = SBarrier(comment="")
    recorder.barrier(barrier, storage=Recorder.EPILOGUE_LDS)
    assert list(barrier.getMemToken().tokens) == [7]
    assert recorder.tdmStore(types.SimpleNamespace(mem_token=None)).mem_token == [0]


def test_a_barrier_guards_the_buffers_of_the_accesses_that_need_it():
    """It takes the operand and the stream of each access that carries one of its tokens, once per
    buffer, but only where the writer's barriers are described."""
    use_isa("gfx1250", 32)
    states, recorder = recorded()
    reads = [recorder.ldsAccess(_ds_read(), Recorder.operand(tc), Recorder.READ, [0])
             for tc in ("A", "B", "A")]
    guards = [(read, 0) for read in reads]
    plain = recorder.barrier(SBarrier(comment=""), [0], guards=guards)
    assert plain.getGirActionData() is None

    states.girFencing = True
    recorder.endRegion()  # the planner runs once the whole kernel is written
    fence = recorder.barrier(SBarrier(comment=""), [0], guards=guards)
    data = fence.getGirActionData()
    record = recorder.actions.records[data["action_id"]]
    assert record == Recorder.ActionRecord(Recorder.FENCE,
                                           guards=(Recorder.READ_STREAM, Recorder.READ_STREAM),
                                           buffers=(0,))
    assert [(a["operand"], a["absolute"]) for a in data["accesses"]] == [(0, 0), (1, 0)]
    assert list(fence.getMemToken().tokens) == [0]

    unexplained = recorder.barrier(SBarrier(comment=""), [1], guards=[(_ds_read(), 1)])
    assert unexplained.getGirActionData() is None


@pytest.mark.parametrize("storage, stream, isWrite", [
    (Recorder.LOCAL_WRITES, Recorder.TENSOR_STREAM, True),
    (Recorder.EPILOGUE_LDS, "", False),
])
def test_a_barrier_of_a_storage_guards_that_buffer_of_every_operand(storage, stream, isWrite):
    """One ahead of the next local writes guards the buffer the next tensor loads fill."""
    use_isa("gfx1250", 32)
    states, recorder = recorded()
    states.girFencing = True
    fence = recorder.barrier(SBarrier(comment=""), storage=storage)
    data = fence.getGirActionData()
    assert recorder.actions.records[data["action_id"]].guards == (stream, stream)
    assert [(a["operand"], a["absolute"], a["is_write"]) for a in data["accesses"]] \
        == [(0, 0, isWrite), (1, 0, isWrite)]


def test_a_barrier_of_a_token_that_names_no_main_loop_buffer_guards_none():
    use_isa("gfx1250", 32)
    states, recorder = recorded(_SeparateEpilogueLds=True)
    states.girFencing = True
    fence = recorder.barrier(SBarrier(comment=""), storage=Recorder.EPILOGUE_LDS)
    assert states.ldsTokens.epilogue >= states.numLDSBlk
    assert fence.getGirActionData() is None


def test_a_read_of_an_operand_or_a_barrier_of_no_storage_names_its_tokens():
    recorder = Recorder.GirFrameRecorder(installed())
    with pytest.raises(Recorder.GirFrameCheckError, match="names its tokens"):
        recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ)
    with pytest.raises(Recorder.GirFrameCheckError, match="must name its tokens"):
        recorder.barrier(SBarrier(comment=""))


def test_the_storage_check_refuses_a_token_its_storage_cannot_carry():
    states = installed(_SeparateEpilogueLds=True)
    recorder = Recorder.GirFrameRecorder(states)
    recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [7])
    with pytest.raises(Recorder.GirFrameCheckError, match="epilogue"):
        recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [0])
    Recorder.LdsCursor(states).swapRead()
    with pytest.raises(Recorder.GirFrameCheckError, match="read"):
        recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    with pytest.raises(Recorder.GirFrameCheckError, match="name no LDS storage"):
        recorder.barrier(SBarrier(comment=""), [12])


def test_the_check_accepts_a_fill_of_the_collapsed_buffer_under_the_dcp_gate(dcp):
    states = installed()
    recorder = Recorder.GirFrameRecorder(states)
    comp = types.SimpleNamespace(mem_token=None)
    for tc in ("A", "MXSA", "B"):
        recorder.tdmIssue(comp, Recorder.operand(tc), [0])
    recorder.tdmIssue(comp, Recorder.operand("A"), [0, 2])
    recorder.ldsAccess(_ds_read(), Recorder.operand("B"), Recorder.READ, [2])
    for tokens in ([3], [0]):
        with pytest.raises(Recorder.GirFrameCheckError):
            recorder.ldsAccess(_ds_read(), Recorder.operand("B"), Recorder.READ, tokens)


@pytest.mark.parametrize("split, tc, accepted", [
    (0, "A", False),
    (1, "A", True),
    (1, "B", False),
])
def test_only_a_split_operand_carries_the_tokens_of_its_halves(split, tc, accepted):
    recorder = Recorder.GirFrameRecorder(installed(TDMSplitA=split))
    recorder.ldsAccess(_ds_read(), Recorder.operand(tc), Recorder.READ, [0])
    for tokens in ([2], [0, 2]):
        if accepted:
            recorder.ldsAccess(_ds_read(), Recorder.operand(tc), Recorder.READ, tokens)
            recorder.tdmIssue(types.SimpleNamespace(), Recorder.operand(tc), tokens)
        else:
            with pytest.raises(Recorder.GirFrameCheckError):
                recorder.ldsAccess(_ds_read(), Recorder.operand(tc), Recorder.READ, tokens)


def recorded(**overrides):
    """A recorder whose kernel is described to StinkyTofu, inside the analysed region."""
    states = installed(**overrides)
    states.kernel.update(NumThreads=256, WavefrontSize=32, ProblemType={})
    states.girRecording = True
    recorder = Recorder.GirFrameRecorder(states)
    recorder.beginRegion()
    return states, recorder


def test_an_access_that_names_no_storage_is_refused_inside_the_region():
    """The LDS no-op atomics ahead of tensor loads name no storage. Each is emitted before the
    persistent loop or in the tile handoff, outside the region StinkyTofu analyses; one inside it
    could not be described. The one behind the work-item mailbox lies in the region, and names the
    mailbox."""
    _, recorder = recorded()
    store = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    with pytest.raises(Recorder.GirFrameCheckError, match="names no storage"):
        recorder.ldsAccess(store, None, Recorder.WRITE, [0])
    recorder.endRegion()
    assert recorder.ldsAccess(store, None, Recorder.WRITE, [0]).getGirActionData() is None


def test_a_kernel_in_mode_off_gets_no_action_data():
    states = installed()
    assert not states.girRecording
    recorder = Recorder.GirFrameRecorder(states)
    recorder.beginRegion()
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    assert read.getGirActionData() is None and recorder.actions.records == {}


def test_a_lowered_or_owned_kernel_is_recorded_and_a_lowered_one_with_its_barriers(monkeypatch):
    mode = {}
    monkeypatch.setattr(GirFrameMode, "girFrameMode", lambda kernel: mode["is"])
    for mode["is"], recording, fencing in ((GirFrameMode.OFF, False, False),
                                           (GirFrameMode.LOWER, True, True),
                                           (GirFrameMode.OWN, True, False)):
        states = installed()
        assert (states.girRecording, states.girFencing) == (recording, fencing)
        # The loop model states its own contract.
        assert not Recorder.recordsKernel({"UseLoopModel": True})


def test_a_local_write_built_earlier_takes_the_token_of_the_write_cursor():
    """The no-load loop refreshes the writes built for the main loop; the operand each fills and
    how far ahead it reaches stay."""
    states, recorder = recorded()
    write = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    recorder.ldsAccess(write, Recorder.operand("B"), Recorder.WRITE, ahead=1)
    recorder.cursor.swapWrite()
    assert recorder.retagWrite(write) is write
    data = write.getGirActionData()
    assert list(write.getMemToken().tokens) == [1]
    assert [(a["operand"], a["absolute"]) for a in data["accesses"]] == [(1, 1)]
    assert recorder.actions.records[data["action_id"]].ahead == 1
    recorder.endRegion()
    write = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    recorder.ldsAccess(write, Recorder.operand("A"), Recorder.WRITE)
    recorder.cursor.swapWrite()
    assert list(recorder.retagWrite(write).getMemToken().tokens) == [0]
    assert write.getGirActionData() is None


def test_an_access_names_its_slot_and_a_storage_over_buffer_zero_names_every_operand():
    states, recorder = recorded()
    Recorder.LdsCursor(states).swapRead()
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("B"), Recorder.READ, [1])
    data = read.getGirActionData()
    assert (data["action_id"], data["anchor_action"], data["kind"]) == (0, 0, 1)
    assert [(a["operand"], a["absolute"], a["is_write"], a["ring"], a["cross_agent"])
            for a in data["accesses"]] == [(1, 1, False, 2, True)]
    store = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    recorder.ldsAccess(store, Recorder.EPILOGUE_LDS, Recorder.WRITE)
    assert [(a["operand"], a["absolute"], a["is_write"]) for a in store.getGirActionData()["accesses"]] \
        == [(0, 0, True), (1, 0, True)]
    assert recorder.actions.records == {
        0: Recorder.ActionRecord(Recorder.ACCESS, "read", True, storage=Recorder.OPERAND,
                                 buffers=(1,)),
        1: Recorder.ActionRecord(Recorder.ACCESS, "write", False, storage=Recorder.EPILOGUE,
                                 buffers=(0,))}


def test_a_read_notes_how_far_ahead_it_reaches_and_a_detour_marks_the_swaps_of_its_arm():
    states, recorder = recorded()
    recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0], ahead=1)
    kept, arm = Module("kept"), Module("arm")
    for module in (kept, arm):
        module.add(SMovB32(dst=sgpr(0), src=0, comment=""))
        recorder.swap(module, "A", Recorder.READ_STREAM)
    arm.add(recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0]))
    assert recorder.detour(arm) is arm
    assert [(record.kind, record.ahead, record.detour)
            for record in recorder.actions.records.values()] == [
        (Recorder.ACCESS, 1, False), (Recorder.SWAP, 0, False), (Recorder.SWAP, 0, True),
        (Recorder.ACCESS, 0, False)]
    states.girRecording = False
    assert recorder.detour(arm) is arm


def test_an_address_written_with_the_value_it_holds_moves_no_stream():
    _, recorder = recorded()
    fanOut = Module("fan-out")
    assert recorder.rewrite(fanOut, "A", Recorder.READ_STREAM) is fanOut
    assert recorder.actions.records == {}
    fanOut.add(SMovB32(dst=sgpr(0), src=0, comment=""))
    recorder.rewrite(fanOut, "A", Recorder.READ_STREAM)
    assert recorder.actions.records == {
        0: Recorder.ActionRecord(Recorder.REBUILD, "read", members=("A",))}


def test_only_the_reads_of_a_storage_that_does_not_rotate_reach_across_waves():
    """Each wave writes its own part of the epilogue scratch, so two writes never conflict across
    waves; a read may take another wave's part. An operand's buffers rotate whole."""
    _, recorder = recorded()
    cross = {}
    for role, inst in ((Recorder.WRITE, DSStoreB32(dstAddr=vgpr(4), src=vgpr(5),
                                                    ds=DSModifiers(offset=0), comment="")),
                       (Recorder.READ, _ds_read())):
        recorder.ldsAccess(inst, Recorder.EPILOGUE_LDS, role)
        cross[role] = {a["cross_agent"] for a in inst.getGirActionData()["accesses"]}
    write = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    recorder.ldsAccess(write, Recorder.operand("A"), Recorder.WRITE)
    assert cross == {Recorder.WRITE: {False}, Recorder.READ: {True}}
    assert {a["cross_agent"] for a in write.getGirActionData()["accesses"]} == {True}


def test_an_access_naming_no_tokens_keeps_none_and_a_permute_describes_no_access():
    states, recorder = recorded()
    read, permute = _ds_read(), DSBPermuteB32(dst=vgpr(0), src0=vgpr(1), src1=vgpr(2))
    unnamed = Module("unnamed")
    unnamed.add(read)
    unnamed.add(permute)
    recorder.ldsAccess(unnamed, Recorder.EPILOGUE_LDS, Recorder.READ, ())
    assert read.getMemToken() is None and read.getGirActionData()["accesses"] == []
    assert permute.getMemToken() is None and permute.getGirActionData() is None
    permute = DSBPermuteB32(dst=vgpr(0), src0=vgpr(1), src1=vgpr(2))
    recorder.ldsAccess(permute, Recorder.EPILOGUE_LDS, Recorder.READ)
    assert list(permute.getMemToken().tokens) == [0] and permute.getGirActionData() is None


def _noting(recording=True, **overrides):
    """A recorder whose kernel the barrier planner runs on, described to StinkyTofu or not."""
    states, recorder = recorded(**overrides)
    states.girNoting = True
    states.girRecording = states.girFencing = states.girRegionOpen = recording
    return states, recorder


def _write():
    return DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")


@pytest.mark.parametrize("recording", [True, False], ids=["recorded", "off"])
def test_the_recorder_says_which_buffers_each_instruction_names(recording, monkeypatch):
    """What the barrier planner asks for, inside and outside the region StinkyTofu analyses and in
    a kernel that stays Off. It names what no access of the contract does: the lanes of a
    ds_bpermute and the epilogue's own buffer. An access that names none is not seen."""
    monkeypatch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
    use_isa("gfx1250", 32)
    states, recorder = _noting(recording, _SeparateEpilogueLds=True)
    recorder.cursor.swapRead()
    epilogue = states.ldsTokens.epilogue
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [1])
    permute = recorder.ldsAccess(DSBPermuteB32(dst=vgpr(0), src0=vgpr(1), src1=vgpr(2)),
                                 Recorder.MAILBOX_LDS, Recorder.READ)
    unnamed = recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, ())
    guard = recorder.barrier(SBarrier(comment=""), storage=Recorder.EPILOGUE_LDS)
    local = recorder.barrier(SBarrier(comment=""), storage=Recorder.LOCAL_WRITES)
    states.girRegionOpen = False
    store = recorder.ldsAccess(_write(), Recorder.EPILOGUE_LDS, Recorder.WRITE)
    noop = recorder.ldsAccess(_write(), None, Recorder.WRITE, [0, 1])
    assert epilogue >= states.numLDSBlk
    assert [recorder.buffersOf(inst) for inst in
            (read, permute, unnamed, guard, local, store, noop, SNop(0, ""))] \
        == [(1,), (0,), None, (epilogue,), (0,), (epilogue,), (0, 1), None]
    kinds = [None if inst.getGirActionData() is None
             else recorder.actions.records[inst.getGirActionData()["action_id"]].kind
             for inst in (read, permute, unnamed, guard, local, store, noop)]
    note = Recorder.NOTE
    assert kinds == ([Recorder.ACCESS, note, Recorder.ACCESS, note, Recorder.FENCE, note, note]
                     if recording else [note, note, None, note, note, note, note])

    body = Module("body")
    for inst in (read, permute, unnamed, guard, local, store, noop):
        body.add(inst)
    body.add(TextBlock("// comment\n"))
    Recorder.dropNotes(body, recorder.actions.records)
    assert [inst.getGirActionData() is not None for inst in (read, permute, unnamed, guard, local,
                                                             store, noop)] \
        == [kind not in (None, note) for kind in kinds]


@pytest.mark.parametrize("recording", [True, False], ids=["recorded", "off"])
def test_a_kernel_written_without_tokens_still_names_its_buffers(recording, monkeypatch):
    """Every entry point leaves its instructions without one: an access, a permute, a TDM load, a
    staged-tile transfer, a barrier and a write retagged for the no-load loop."""
    import tensilelite.Component  # noqa: F401  the package imports the TDM components this way
    from tensilelite.Components.TensorDataMover import TensorDataMoverLoad, TensorDataMoverStore
    monkeypatch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
    use_isa("gfx1250", 32)
    states, recorder = _noting(recording)
    states.girTagging = False
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    permute = recorder.ldsAccess(DSBPermuteB32(dst=vgpr(0), src0=vgpr(1), src1=vgpr(2)),
                                 Recorder.MAILBOX_LDS, Recorder.READ)
    load = TensorDataMoverLoad()
    recorder.tdmIssue(load, Recorder.operand("A"), [0])
    (fill,) = load.issueLoad("tdmAGroup0", "tdmAGroup1", None, None).flatitems()
    assert "sync LDS0" in str(fill)
    (drain,) = recorder.tdmStore(TensorDataMoverStore()).issueStore("g0", "g1").flatitems()
    write = recorder.ldsAccess(_write(), Recorder.operand("A"), Recorder.WRITE)
    recorder.cursor.swapWrite()
    recorder.retagWrite(write)
    barrier = recorder.barrier(SBarrier(comment=""), [0], guards=[(read, 0)])
    insts = [read, permute, fill, drain, write, barrier]
    assert [inst.getMemToken() for inst in insts] == [None] * 6
    assert [recorder.buffersOf(inst) for inst in insts] == [(0,)] * 4 + [(1,), (0,)]


def test_a_token_left_in_a_kernel_written_without_is_refused(monkeypatch):
    monkeypatch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
    states, recorder = _noting()
    states.girTagging = False
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    body, inner = Module("body"), Module("loop")
    inner.add(read)
    inner.add(TextBlock("// comment\n"))
    body.add(inner)
    Recorder.checkNoTokens(body, "k")
    read.setMemToken(MemTokenData([0]))
    with pytest.raises(Recorder.GirFrameCheckError, match="1 instruction.*DSLoadB64"):
        Recorder.checkNoTokens(body, "k")
    with pytest.raises(Recorder.GirFrameCheckError, match="is recorded with buffers"):
        recorder.buffersOf(read)


def test_a_write_retagged_outside_the_region_notes_its_new_buffer():
    states, recorder = _noting(recording=False)
    write = recorder.ldsAccess(_write(), Recorder.operand("A"), Recorder.WRITE)
    recorder.cursor.swapWrite()
    recorder.retagWrite(write)
    assert recorder.buffersOf(write) == (1,)


@pytest.mark.parametrize("fault", ["wrong", "missing"])
def test_buffers_that_differ_from_the_token_are_refused(fault, monkeypatch):
    monkeypatch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
    _, recorder = _noting()
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    assert recorder.buffersOf(read) == (0,)
    if fault == "wrong":
        recorder.actions.records[0] = recorder.actions.records[0]._replace(buffers=(1,))
    else:
        read.clearGirActionData()
    with pytest.raises(Recorder.GirFrameCheckError, match="is recorded with buffers"):
        recorder.buffersOf(read)


def test_the_tdm_components_put_the_action_data_on_what_they_issue():
    import tensilelite.Component  # noqa: F401  the package imports the TDM components this way
    from rocisa.instruction import GirActionKind
    from tensilelite.Components.TensorDataMover import TensorDataMoverLoad, TensorDataMoverStore
    _, recorder = recorded()
    load = TensorDataMoverLoad()
    recorder.tdmIssue(load, Recorder.operand("A"), [0])
    (fill,) = load.issueLoad("tdmAGroup0", "tdmAGroup1", None, None).flatitems()
    data = fill.getGirActionData()
    assert data["kind"] == GirActionKind.Tensor.value
    assert [(a["operand"], a["absolute"], a["is_write"]) for a in data["accesses"]] == [(0, 0, True)]
    recorder.tdmIssue(load, Recorder.operand("A"), [0], girTokens=(3,))
    (unnamed,) = load.issueLoad("tdmAGroup0", "tdmAGroup1", None, None).flatitems()
    assert unnamed.getGirActionData() is None
    store = recorder.tdmStore(TensorDataMoverStore())
    (drain,) = store.issueStore("g0", "g1").flatitems()
    (cLoad,) = store.issueLoad("g0", "g1").flatitems()
    assert cLoad.getGirActionData()["kind"] == GirActionKind.Tensor.value
    # The tile can be larger than one buffer, but its token names the first alone.
    data = drain.getGirActionData()
    assert data["kind"] == GirActionKind.Tensor.value
    assert {(a["operand"], a["absolute"], a["is_write"]) for a in data["accesses"]} \
        == {(0, 0, False), (1, 0, False)}


def test_a_swap_marks_its_instructions_and_names_the_operands_it_moves(monkeypatch):
    states, recorder = recorded()
    module = Module("swap")
    module.add(SNop(0, ""))
    module.add(SNop(0, ""))
    recorder.swap(module, "B", Recorder.READ_STREAM)
    assert {inst.getGirActionData()["action_id"] for inst in module.flatitems()} == {0}
    assert recorder.actions.records[0] == Recorder.ActionRecord(Recorder.SWAP, "read", True, ("B",))
    monkeypatch.setattr(Recorder, "tdmFusedGroups", lambda k: (("A", "MXSA"),))
    monkeypatch.setattr(Recorder, "tdmStashedMembers", lambda k: ("MXSB",))
    assert Recorder.setMembers(states.kernel, "A") == ("A", "MXSA")
    assert Recorder.setMembers(states.kernel, "MXSB") == ("MXSB",)
    recorder.swap(Module("internal swap"), "A", Recorder.TENSOR_STREAM)
    assert list(recorder.actions.records) == [0]


def _tdmKernel(numWaves=4, fuse=0, mxA=32, mxB=32, **extra):
    k = {"enableTDMA": True, "enableTDMB": True, "TDMInst": 3, "NumWaves": numWaves,
         "TDMFuse": fuse, "ProblemType": {"MXBlockA": mxA, "MXBlockB": mxB}}
    k.update(extra)
    return k


@pytest.mark.parametrize("k, expected", [
    # TDMFuse=0: {A,B} and {MXSA,MXSB}, each set split by wave parity.
    (_tdmKernel(), {"A": ("A", "B"), "B": ("A", "B"), "MXSA": ("MXSA", "MXSB")}),
    # TDMFuse=1: each scale rides its data tensor's set.
    (_tdmKernel(fuse=1), {"A": ("A", "MXSA"), "B": ("MXSB", "B")}),
    # TDMFuse=2 on 4 waves: A, MXSA and MXSB share one set; B has its own.
    (_tdmKernel(fuse=2), {"A": ("A", "MXSA", "MXSB"), "B": ("B",)}),
    # TDMFuse=2 on 2 waves: MXSB shares MXSA's wave and issues after the set's load.
    (_tdmKernel(numWaves=2, fuse=2), {"A": ("A", "MXSA"), "MXSB": ("MXSB",)}),
    # Only MXSA present: the scale set carries it alone.
    (_tdmKernel(mxB=0), {"A": ("A", "B"), "MXSA": ("MXSA",)}),
    (_tdmKernel(mxA=0, mxB=0), {"A": ("A", "B")}),
    # One wave or the subtile path: a load per tensor.
    (_tdmKernel(numWaves=1), {"A": ("A",), "MXSA": ("MXSA",), "MXSB": ("MXSB",)}),
    (_tdmKernel(UseSubtileImpl=True), {"A": ("A",), "MXSA": ("MXSA",)}),
    # A tensor no descriptor set carries keeps a load of its own.
    (_tdmKernel(), {"Metadata": ("Metadata",)}),
])
def test_a_tdm_load_moves_every_member_its_descriptor_set_moves(k, expected):
    assert {tc: Recorder.setMembers(k, tc) for tc in expected} == expected


@pytest.fixture
def dcpText(monkeypatch):
    """Decoupled PGR with one descriptor set for A and B: A has two buffers, B one, and each token
    is 0."""
    monkeypatch.setattr(Recorder, "decoupledSingleBuffered", lambda k: True)
    monkeypatch.setattr(Recorder, "decoupledThickGateRelaxation",
                        lambda k: types.SimpleNamespace(mechanism="text"))
    monkeypatch.setattr(Recorder, "decouplePGRBlocks", lambda k: (None, 2, 1))
    states, recorder = recorded()
    states.kernel.update(_tdmKernel())
    return states, recorder


def _fill(recorder, tc):
    import tensilelite.Component  # noqa: F401  the package imports the TDM components this way
    from tensilelite.Components.TensorDataMover import TensorDataMoverLoad
    load = TensorDataMoverLoad()
    recorder.tdmIssue(load, Recorder.operand(tc), [0])
    (fill,) = load.issueLoad("tdmAGroup0", "tdmAGroup1", None, None).flatitems()
    return fill


def _slots(inst):
    return [(Recorder.OPERANDS[a["operand"]], a["ring"], a["absolute"])
            for a in inst.getGirActionData()["accesses"]]


def test_each_side_of_decoupled_pgr_rotates_through_its_own_buffers(dcpText):
    states, recorder = dcpText
    cursor = Recorder.LdsCursor(states)
    assert not states.ldsTokens.dcpTokenGate
    assert [recorder.storages.ringOf(tc) for tc in ("A", "MXSA", "B", "MXSB")] == [2, 2, 1, 1]
    seen = []
    for _ in range(3):
        fill = _fill(recorder, "A")
        reads = [recorder.ldsAccess(_ds_read(), Recorder.operand(tc), Recorder.READ, [0])
                 for tc in ("MXSA", "B")]
        seen.append((_slots(fill), [_slots(read)[0] for read in reads]))
        cursor.swapTensor()
    # The fills move on with the tensor cursor and the reads stay.
    assert [fill for fill, _ in seen] == [[("A", 2, slot), ("B", 1, 0)] for slot in (0, 1, 0)]
    assert all(reads == [("MXSA", 2, 0), ("B", 1, 0)] for _, reads in seen)
    cursor.swapRead()
    read = recorder.ldsAccess(_ds_read(), Recorder.operand("MXSA"), Recorder.READ, [0])
    assert _slots(read) == [("MXSA", 2, 1)]
    cursor.resetForTailLoop()
    assert states.ldsTokens.slotIdx == {"read": {"A": 0, "B": 0}, "tensor": {"A": 0, "B": 0}}


def test_a_storage_that_does_not_rotate_lies_over_every_buffer_of_decoupled_pgr(dcpText):
    """One buffer of B lies over both of A, so a part of the LDS that starts at zero can reach any."""
    _, recorder = dcpText
    store = DSStoreB32(dstAddr=vgpr(4), src=vgpr(5), ds=DSModifiers(offset=0), comment="")
    recorder.ldsAccess(store, Recorder.EPILOGUE_LDS, Recorder.WRITE)
    assert {("A", 2, 0), ("A", 2, 1), ("B", 1, 0)} <= set(_slots(store))


def test_a_swap_behind_a_wave_parity_test_counts_once_for_every_wave(dcpText):
    """Even waves swap A's descriptor and odd waves skip the swap: the test, which each wave runs,
    is the swap, and the address write on the arm moves nothing."""
    states, recorder = dcpText
    test = SNop(0, "parity")
    write = SMovB32(dst=sgpr("tdmAGroup0+1"), src=0, comment="")
    assert Recorder.addressStreams(write, states.kernel)
    swap = Module("swap")
    for inst in (test, SNop(0, "branch"), write):
        swap.add(inst)
    assert recorder.paritySwap(swap, test, "A") is swap
    records = recorder.actions.records
    assert [records[inst.getGirActionData()["action_id"]] for inst in (test, write)] == [
        Recorder.ActionRecord(Recorder.SWAP, "tensor", True, ("A", "B")),
        Recorder.ActionRecord(Recorder.REBUILD, "tensor", members=("A", "B"))]
    assert len(records) == 2 and swap.items()[1].getGirActionData() is None
    recorder.endRegion()
    assert recorder.paritySwap(swap, test, "A") is swap and len(records) == 2


def test_a_fill_on_the_arm_of_one_side_is_narrowed_to_it_and_a_swap_there_is_refused(dcpText):
    _, recorder = dcpText
    fill = _fill(recorder, "A")
    late = _fill(recorder, "A")
    assert [operand for operand, _, _ in _slots(fill)] == ["A", "B"]
    arm = Module("arm")
    arm.add(SNop(0, ""))
    arm.add(fill)
    assert recorder.oneSide(arm, "A") is arm
    recorder.oneSide(late, "B")
    assert [_slots(fill), _slots(late)] == [[("A", 2, 0)], [("B", 1, 0)]]
    with pytest.raises(Recorder.GirFrameCheckError, match="fills nothing of LDS side B"):
        recorder.oneSide(arm, "B")
    arm.add(recorder.swap(SNop(0, ""), "A", Recorder.TENSOR_STREAM))
    with pytest.raises(Recorder.GirFrameCheckError, match="on some waves alone"):
        recorder.oneSide(arm, "A")


def test_a_parity_test_gives_its_block_an_action_that_touches_nothing():
    _, recorder = recorded()
    test = Module("test")
    test.add(SNop(0, ""))
    assert recorder.parityTest(test) is test
    data = test.items()[0].getGirActionData()
    assert (data["action_id"], list(data["accesses"])) == (0, [])
    assert recorder.actions.records == {0: Recorder.ActionRecord(Recorder.PARITY)}
    recorder.endRegion()
    recorder.parityTest(test)
    assert len(recorder.actions.records) == 1


def test_a_rebuild_marks_its_tdm_address_writes_and_keeps_a_buffer_of_two_only(monkeypatch):
    """A PAP descriptor refresh writes the base address of each set and adds the buffer it was in
    back; the reset that follows the prefetch writes the base alone."""
    states, recorder = recorded()
    monkeypatch.setattr(Recorder, "tdmFusedGroups", lambda k: (("A", "B"),))
    monkeypatch.setattr(Recorder, "tdmStashedMembers", lambda k: ())
    base = SMovB32(dst=sgpr("tdmAGroup0+1"), src=0, comment="")
    pitch = SMovB32(dst=sgpr("tdmAGroup1+2"), src=0, comment="")
    bank = SAddU32(dst=sgpr("tdmAGroup0+1"), src0=sgpr("tdmAGroup0+1"), src1=sgpr(9), comment="")
    refresh = Module("refresh")
    for inst in (base, pitch, bank):
        refresh.add(inst)
    recorder.rebuild(refresh, keeps=True)
    assert [None if inst.getGirActionData() is None else inst.getGirActionData()["action_id"]
            for inst in (base, pitch, bank)] == [0, None, 0]
    assert recorder.actions.records[0] \
        == Recorder.ActionRecord(Recorder.REBUILD, "tensor", members=("A", "B"))
    recorder.rebuild(SMovB32(dst=sgpr("tdmAGroup0+1"), src=0, comment=""), keeps=False)
    assert recorder.actions.records[1].kind == Recorder.RESET
    states.numLDSBlk = 3
    with pytest.raises(Recorder.GirFrameCheckError, match="one of two LDS buffers"):
        recorder.rebuild(SMovB32(dst=sgpr("tdmAGroup0+1"), src=0, comment=""), keeps=True)


def test_nothing_is_described_outside_the_region_and_a_snapshot_leaves_the_ids_running():
    """AdaptiveGemmNTAB and RAP restore a snapshot of `states` before they emit code again and keep
    both copies, so the second copy's actions take new ids from the writer's action log."""
    states, _ = recorded()
    writer = types.SimpleNamespace(states=states, girActions=Recorder.ActionLog())

    def read():
        return Recorder.recorderOf(writer).ldsAccess(_ds_read(), Recorder.operand("A"),
                                                     Recorder.READ, [0])

    read()
    snapshot = copy.deepcopy(states.__dict__)
    first = read()
    states.__dict__.clear()
    states.__dict__.update(copy.deepcopy(snapshot))
    again = read()
    assert (first.getGirActionData()["action_id"], again.getGirActionData()["action_id"]) == (1, 2)
    assert list(writer.girActions.records) == [0, 1, 2]
    Recorder.recorderOf(writer).endRegion()
    assert read().getGirActionData() is None


def test_the_check_is_off_unless_asked_for(monkeypatch):
    monkeypatch.delenv("TENSILELITE_GIR_FRAME_CHECK", raising=False)
    recorder = Recorder.GirFrameRecorder(installed())
    recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [3])
    monkeypatch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
    with pytest.raises(Recorder.GirFrameCheckError):
        recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [3])


def test_the_token_strip_clears_every_instruction_of_nested_modules():
    inner = Module("inner")
    insts = [SNop(0, ""), SNop(1, ""), SNop(2, ""), SNop(3, "")]
    for inst in insts[:3]:
        inst.setMemToken(MemTokenData([1]))
    inner.add(insts[1])
    inner.add(TextBlock("// comment\n"))
    inner.add(insts[3])
    outer = Module("outer")
    outer.add(insts[0])
    outer.add(inner)
    outer.add(insts[2])
    assert Recorder.dropTokens(outer) == 3
    assert [inst.getMemToken() for inst in insts] == [None] * 4


def test_a_token_the_strip_cannot_clear_is_refused():
    holder = types.SimpleNamespace(getMemToken=lambda: MemTokenData([0]))
    with pytest.raises(Recorder.GirFrameCheckError, match="cannot clear"):
        Recorder.dropTokens(types.SimpleNamespace(flatitems=lambda: [holder]))


def test_rap_snapshot_restores_lds_token_state():
    from tensilelite.Components.PersistentLoop import PersistentKernelState

    class _StubPool:
        def size(self):
            return 0

        def appendPool(self, n):
            pass

    class _Writer(PersistentKernelState):
        def __init__(self):
            self.states = installed()
            self.vgprPool = _StubPool()
            self.sgprPool = _StubPool()
            self.sgprs = {}

    w = _Writer()
    k = {"ProblemType": {"MXBlockA": False, "MXBlockB": False}}
    snap = w.rapSnapshotEmitterState(k, {}, {})
    Recorder.LdsCursor(w.states).swapRead()
    Recorder.LdsCursor(w.states).swapTensor()
    assert (w.states.ldsTokens.readIdx, w.states.ldsTokens.tensorIdx) == (1, 1)
    w.rapRestoreEmitterState(k, {}, {}, snap)
    assert (w.states.ldsTokens.readIdx, w.states.ldsTokens.tensorIdx) == (0, 0)
