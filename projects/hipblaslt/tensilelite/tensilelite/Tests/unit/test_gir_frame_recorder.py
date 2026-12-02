# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The one writer of LDS memory tokens: its tables, its cursors, its entry points and the storage
check."""

import types

import pytest
from rocisa.code import Module
from rocisa.container import DSModifiers, vgpr
from rocisa.instruction import DSLoadB64, DSStoreB32, SBarrier, SNop

from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Components.GirFrame import Recorder

pytestmark = pytest.mark.unit


def kernel(**overrides):
    base = {"1LDSBuffer": 0, "TDMPlusLdsBuf": 0, "TDMSplitA": 0, "TDMSplitB": 0}
    base.update(overrides)
    return base


def installed(numLDSBlk=2, **overrides):
    k = kernel(**overrides)
    states = types.SimpleNamespace(kernel=k, numLDSBlk=numLDSBlk, memTokenLdsSplitBase=8,
                                   dcpTokenGate=False, unrollLoopCopies=1, kernelName="k")
    Recorder.LdsStorageMap.install(states, k)
    return states


@pytest.fixture
def dcp(monkeypatch):
    """The DCP token gate: A double-buffered, B single-buffered, so the buffer tokens collapse."""
    monkeypatch.setattr(Recorder, "decoupledSingleBuffered", lambda k: True)
    monkeypatch.setattr(Recorder, "decoupledThickGateRelaxation",
                        lambda k: types.SimpleNamespace(mechanism=Recorder.DCP_THICK_GATE_TOKENS))
    monkeypatch.setattr(Recorder, "decouplePGRBlocks", lambda k: (None, 2, 1))


@pytest.fixture
def check(monkeypatch):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameCheck", True)


def tables(states):
    return (states.memTokenLdsBuffer0, states.memTokenLdsBuffer1, states.memTokenLdsSplit,
            states.memTokenEpilogue)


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
    assert tables(states) == expected
    assert states.memTokenLdsBufferMeta == 4 and not states.dcpTokenGate
    assert (states.ldsReadTokenIdx, states.ldsTensorTokenIdx, states.ldsWriteTokenIdx,
            states.ldsDirectToLDSTokenIdx, states.lockLdsReadTokenSwap) == (0, 0, 0, 0, False)


def test_the_dcp_gate_collapses_the_buffers_and_keeps_one_cursor_pair_per_side(dcp):
    states = installed(_SeparateEpilogueLds=True)
    assert tables(states) == (0, 0, [[1, 2], [1, 2]], 5)
    assert states.dcpTokenGate and states.memTokenLdsDcp == {"A": [0, 1], "B": [2, 2]}
    assert (states.ldsReadTokenIdxA, states.ldsReadTokenIdxB,
            states.ldsTensorTokenIdxA, states.ldsTensorTokenIdxB) == (0, 2, 0, 2)


def test_two_buffers_toggle_and_three_rotate():
    two = Recorder.LdsCursor(installed())
    assert [two.next(0), two.next(1)] == [1, 0]
    three = Recorder.LdsCursor(installed(3, TDMPlusLdsBuf=1))
    assert [three.next(0), three.next(1), three.next(2)] == [1, 2, 0]


def test_a_read_or_tensor_swap_moves_the_side_cursors_and_a_write_swap_does_not(dcp):
    states = installed()
    cursor = Recorder.LdsCursor(states)
    cursor.swap("tensor")
    assert (states.ldsTensorTokenIdx, states.ldsTensorTokenIdxA, states.ldsTensorTokenIdxB) \
        == (0, 1, 2)
    cursor.swap("read")
    assert (states.ldsReadTokenIdxA, states.ldsReadTokenIdxB) == (1, 2)
    cursor.swap("write")
    cursor.swap("dtl")
    assert (states.ldsWriteTokenIdx, states.ldsDirectToLDSTokenIdx) == (0, 0)
    assert (states.ldsTensorTokenIdxA, states.ldsReadTokenIdxA) == (1, 1)


def test_the_even_exit_toggles_two_buffers_even_when_three_rotate():
    states = installed(3, TDMPlusLdsBuf=1)
    cursor = Recorder.LdsCursor(states)
    cursor.swap("write")
    cursor.swap("write")
    assert states.ldsWriteTokenIdx == 2
    cursor.toggleWrite()
    assert states.ldsWriteTokenIdx == 0


def test_the_tail_loop_starts_every_cursor_at_buffer_zero(dcp):
    states = installed()
    cursor = Recorder.LdsCursor(states)
    for role in ("read", "tensor", "write", "dtl"):
        cursor.swap(role)
    cursor.lockRead()
    cursor.resetForTailLoop()
    assert (states.ldsReadTokenIdx, states.ldsTensorTokenIdx, states.ldsWriteTokenIdx,
            states.ldsDirectToLDSTokenIdx) == (0, 0, 0, 0)
    assert (states.ldsReadTokenIdxA, states.ldsTensorTokenIdxA) == (0, 0)
    assert states.lockLdsReadTokenSwap
    assert cursor.tailBarrierTokens(kernel()) == [0, 1, 2]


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


def test_a_storage_whose_cursors_leave_no_choice_takes_its_one_token():
    states = installed(_SeparateEpilogueLds=True)
    recorder = Recorder.GirFrameRecorder(states)
    Recorder.LdsCursor(states).swap("write")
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


def test_a_read_of_an_operand_or_a_barrier_of_no_storage_names_its_tokens():
    recorder = Recorder.GirFrameRecorder(installed())
    with pytest.raises(Recorder.GirFrameCheckError, match="names its tokens"):
        recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ)
    with pytest.raises(Recorder.GirFrameCheckError, match="must name its tokens"):
        recorder.barrier(SBarrier(comment=""))


def test_the_storage_check_refuses_a_token_its_storage_cannot_carry(check):
    states = installed(_SeparateEpilogueLds=True)
    recorder = Recorder.GirFrameRecorder(states)
    recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [7])
    with pytest.raises(Recorder.GirFrameCheckError, match="epilogue"):
        recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [0])
    Recorder.LdsCursor(states).swap("read")
    with pytest.raises(Recorder.GirFrameCheckError, match="read"):
        recorder.ldsAccess(_ds_read(), Recorder.operand("A"), Recorder.READ, [0])
    with pytest.raises(Recorder.GirFrameCheckError, match="name no LDS storage"):
        recorder.barrier(SBarrier(comment=""), [12])


def test_the_check_accepts_a_fill_of_the_collapsed_buffer_under_the_dcp_gate(check, dcp):
    states = installed()
    recorder = Recorder.GirFrameRecorder(states)
    comp = types.SimpleNamespace(mem_token=None)
    for tc in ("A", "MXSA", "B"):
        recorder.tdmIssue(comp, Recorder.operand(tc), [0])
    recorder.tdmIssue(comp, Recorder.operand("A"), [0, 2])
    recorder.ldsAccess(_ds_read(), Recorder.operand("B"), Recorder.READ, [2])
    with pytest.raises(Recorder.GirFrameCheckError):
        recorder.ldsAccess(_ds_read(), Recorder.operand("B"), Recorder.READ, [3])


def test_the_check_is_off_unless_asked_for(monkeypatch):
    monkeypatch.setitem(globalParameters, "StinkyTofuGirFrameCheck", False)
    monkeypatch.delenv("TENSILELITE_GIR_FRAME_CHECK", raising=False)
    recorder = Recorder.GirFrameRecorder(installed())
    recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [3])
    monkeypatch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
    with pytest.raises(Recorder.GirFrameCheckError):
        recorder.ldsAccess(_ds_read(), Recorder.EPILOGUE_LDS, Recorder.READ, [3])
