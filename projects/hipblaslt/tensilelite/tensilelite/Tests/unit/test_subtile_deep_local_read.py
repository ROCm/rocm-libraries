# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Subtile scheduler reading local data two and three K steps ahead (PrefetchLocalRead 2 and 3).

At a lookahead d the read of chunk c+d goes in slot c, a tensor keeps d+1 operand
register sets, and every wait on local reads is an lgkmcnt counted against the
reads it has to see retired instead of a full drain.  These tests pin:
  * the placement, the operand sets and the loop copies they imply, the reads of
    the preloop, and that a lookahead of 0 and 1 places what it always did;
  * the scale read events a fix-up serves;
  * the counts assigned by SubtileLgkmWait on hand-built bodies (producer found
    in the body or in the one before it, clamp at 14, no producer, a global
    read's wait and the cases it must leave as a full drain);
  * the scope: what the scheduler asserts and what Solution validation rejects.
"""

import copy
import re
import types

import pytest
import rocisa
from rocisa.container import sgpr, vgpr
from rocisa.instruction import SLoadB32, SWaitCnt

from subtile_mxfp8_odd_test_helpers import emit, solve as _solve
from tensilelite.Components.Subtile import SubtileLgkmWait as SLW
from tensilelite.Components.Subtile.InstructionPredicates import _MAX_LGKM_WAIT, vgprIndicesOrNone
from tensilelite.Components.Subtile.LogicalScheduler import (
    EmittedModule,
    LRPlacement,
    LogicalScheduler,
    MFMATileRange,
    ReadGranularity,
    SchedulerConfig,
    WaitLROp,
)
from tensilelite.SolutionStructs.Solution import subtileDeepPlrRefusal

pytestmark = pytest.mark.unit

_TENSORS = ('A', 'B', 'SA', 'SB')


def _config(plr, pgr=2, numSubIterK=8, **over):
    """Two MFMA tiles per side with the MXFP8 read granularities: A and B one K step, the scales two."""
    kwargs = dict(
        numMFMATilesM=2, numMFMATilesN=2, numSubIterK=numSubIterK,
        lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
        lrSA=ReadGranularity(mn=2, k=2), lrSB=ReadGranularity(mn=2, k=2),
        grA=ReadGranularity(mn=1, k=2), grB=ReadGranularity(mn=1, k=2),
        grSA=ReadGranularity(mn=2, k=2), grSB=ReadGranularity(mn=2, k=2),
        pgr=pgr, plr=plr)
    kwargs.update(over)
    return SchedulerConfig(**kwargs)


def _built(plr, pgr=2, numSubIterK=8):
    scheduler = LogicalScheduler(_config(plr, pgr, numSubIterK))
    scheduler.build()
    return scheduler


def _reads(scheduler, tensor):
    """(slot, first K step, mtIteration) of every local read of a tensor in the main loop, in slot order."""
    return [(slot.subIterK, lr.tiles.subIterK_start, lr.mtIteration)
            for slot in scheduler._partitions[0] for lr in slot.lrs if lr.tensor == tensor]


# ---------------------------------------------------------------------------
# Placement, operand sets, loop copies
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("plr,lookahead", [(1, 1), (2, 2), (3, 3)])
def test_a_read_goes_lookahead_chunks_ahead_and_wraps_to_the_next_iteration(plr, lookahead):
    reads = _reads(_built(plr), 'A')
    assert len(reads) == 8
    for slot, chunk, mt in reads:
        target = slot + lookahead
        assert (chunk, mt) == (target % 8, int(target >= 8))


def test_lookahead_zero_reads_a_chunk_in_its_own_slot():
    assert _reads(_built(0), 'A') == [(k, k, 0) for k in range(8)]


def test_lookahead_is_clamped_to_the_k_steps_of_a_tensor():
    config = _config(3, numSubIterK=2)
    assert [config.lrLookaheadFor(t) for t in _TENSORS] == [2, 2, 1, 1]
    assert [config._num_operand_sets(t) for t in _TENSORS] == [3, 3, 2, 2]


@pytest.mark.parametrize("plr,sets", [(0, 1), (1, 2), (2, 3), (3, 4)])
def test_a_tensor_keeps_lookahead_plus_one_operand_sets(plr, sets):
    config = _config(plr)
    assert [config._num_operand_sets(t) for t in _TENSORS] == [sets] * 4


@pytest.mark.parametrize("plr,copies", [(0, 1), (1, 1), (2, 3), (3, 1)])
def test_loop_copies_follow_the_operand_sets(plr, copies):
    """Copies = lcm over the tensors of sets / gcd(K groups, sets): 3 sets over 8 chunks need 3 copies, 4 sets over 8 chunks one."""
    assert _built(plr).unroll_factor == copies


# The preloop issues the reads the loop's first iteration consumes without having read them, in the
# loop's own issue order (slot by slot, A B SA SB within a slot): (tensor, first K step).
_PRELOOP_ORDER = {
    2: [('A', 0), ('B', 0), ('SA', 2), ('A', 1), ('B', 1), ('SA', 0), ('SB', 0), ('SB', 2)],
    3: [('A', 0), ('B', 0), ('SB', 2), ('A', 1), ('B', 1), ('SA', 4), ('A', 2), ('B', 2),
        ('SA', 0), ('SA', 2), ('SB', 0), ('SB', 4)],
}


@pytest.mark.parametrize("plr", [2, 3])
def test_the_preloop_reads_the_first_lookahead_chunks_in_the_order_the_loop_issues_them(plr):
    scheduler = _built(plr)
    lrs = [em.source for partition in scheduler.build_preloop() for slot in partition for em in slot if em.opType == 'lr']
    assert [(lr.tensor, lr.tiles.subIterK_start) for lr in lrs] == _PRELOOP_ORDER[plr]
    assert all(lr.mtIteration == 0 for lr in lrs)


def test_the_preloop_of_lookahead_one_is_the_first_chunk_only():
    scheduler = _built(1)
    lrs = [em.source for partition in scheduler.build_preloop() for slot in partition for em in slot if em.opType == 'lr']
    assert [(lr.tensor, lr.tiles.subIterK_start) for lr in lrs] == [('A', 0), ('B', 0), ('SA', 0), ('SB', 0)]


# ---------------------------------------------------------------------------
# Scale read events: where a fix-up looks for its consumers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("plr", [1, 2, 3])
def test_scale_event_consumers_follow_the_read_in_the_same_body_or_precede_it_in_the_next(plr):
    scheduler = _built(plr)
    for event in scheduler._scale_read_events():
        _, partition, slot, mt, k0, k1 = event
        consumers = scheduler._scale_event_consumers(event)
        assert [pos[1] for pos in consumers] == list(range(k0, k1))
        if mt == 0:
            assert all(pos[1] > slot for pos in consumers), (event, consumers)
        else:
            assert all(pos[1] <= slot for pos in consumers), (event, consumers)


# ---------------------------------------------------------------------------
# Global-read waits carry the reads they collide with
# ---------------------------------------------------------------------------
def _gr_waits(scheduler):
    return [op for slot in scheduler._partitions[0] for gr in slot.grs for op in gr.preOps if isinstance(op, WaitLROp)]


@pytest.mark.parametrize("plr", [2, 3])
def test_a_global_read_wait_is_counted_and_names_its_collision_reads(plr):
    waits = _gr_waits(_built(plr))
    assert waits
    assert all(op.has_sync and op.counted and op.collisions for op in waits)
    assert all(isinstance(lr, LRPlacement) for op in waits for lr in op.collisions)


@pytest.mark.parametrize("plr", [0, 1])
def test_a_global_read_wait_stays_a_full_drain_below_lookahead_two(plr):
    waits = _gr_waits(_built(plr))
    assert all(not op.counted and not op.collisions for op in waits)


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------
def test_plr_above_three_is_an_error():
    with pytest.raises(AssertionError, match="plr must be"):
        _config(4)


@pytest.mark.parametrize("pgr,plr", [(0, 0), (1, 1), (2, 1)])
def test_an_unset_plr_resolves_to_zero_without_prefetch_global_read_and_to_one_with(pgr, plr):
    assert _config(-1, pgr=pgr).plr == plr


@pytest.mark.parametrize("over", [
    {"pgr": 0},
    {"numMFMATilesM": 4, "partitionSizeM": 2},
    {"prefetchNextPartition": True, "doubleBufferTensors": ('A', 'B')},
    {"doubleBufferTensors": ('A',)},
    {"scaleReuse": 2},
])
def test_deep_lookahead_outside_its_scope_is_an_error(over):
    with pytest.raises(AssertionError):
        _config(2, **over)


# ---------------------------------------------------------------------------
# SubtileLgkmWait on hand-built bodies
# ---------------------------------------------------------------------------
_ids = iter(range(1, 10 ** 6))


def _vreg(first, num=4):
    return types.SimpleNamespace(regType='v', regName=None, regIdx=first, regNum=num)


def _namedVreg():
    return types.SimpleNamespace(regType='v', regName='x', regIdx=-1, regNum=4)


def _lrModule(tensor, first, slot, *, before=None, regs=4, chunk=None, mt=0):
    placement = LRPlacement(tensor=tensor, mtIteration=mt,
                            tiles=MFMATileRange(chunk if chunk is not None else slot, (chunk if chunk is not None else slot) + 1, 0, 1),
                            subIterK_slot=slot)
    inst = types.SimpleNamespace(dst=_vreg(first, regs))
    return EmittedModule(moduleId=next(_ids), instructions=[inst], before=before, source=placement)


def _mfmaModule(*operands):
    a, b = (_vreg(op) if isinstance(op, int) else op for op in operands[:2])
    inst = types.SimpleNamespace(a=a, b=b, mxsa=None, mxsb=None)
    return EmittedModule(moduleId=next(_ids), instructions=[inst], source=_MfmaSource())


class _MfmaSource:
    kind = 'mfma'


class _SmemSource:
    kind = 'smem'


_FULL_DRAIN = ["full drain"]


def _waitModule(*, collisions=(), before=None):
    """A counted wait whose instructions start as a marker, so a wait left alone can be told from one dropped."""
    return EmittedModule(moduleId=next(_ids), before=before, instructions=list(_FULL_DRAIN),
                         source=WaitLROp(has_sync=bool(collisions), counted=True, collisions=list(collisions)))


def _count(module):
    assert len(module.instructions) == 1
    inst = module.instructions[0]
    assert isinstance(inst, SWaitCnt)
    return inst.dscnt


def _body(*slots):
    return [list(slots)]


def _smemModule():
    inst = SLoadB32(dst=sgpr(78), base=sgpr("KernArgAddress", 2), soffset=0x78, comment="kernarg")
    return EmittedModule(moduleId=next(_ids), instructions=[inst], source=_SmemSource())


def test_an_smem_instruction_in_the_body_or_a_predecessor_is_refused():
    message = "an smem instruction in a body with counted lgkm waits retires out of order"
    with pytest.raises(AssertionError, match=message):
        SLW.assignCountedLgkmWaits(_body([_waitModule(), _smemModule()]), [])
    with pytest.raises(AssertionError, match=message):
        SLW.assignCountedLgkmWaits(_body([_waitModule()]), [_body([_smemModule()])])


def test_an_mfma_wait_counts_the_reads_issued_after_its_producer():
    producer = _lrModule('A', 10, slot=0)
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), producer],
                 [_lrModule('B', 20, slot=1), _lrModule('SA', 30, slot=1, regs=1)],
                 [wait, _mfmaModule(10, 20)])
    SLW.assignCountedLgkmWaits(body, [])
    # the latest producer is the B read of slot 1, which the scale read of that slot follows; the reads of slot 2 sit behind the wait
    assert _count(wait) == 1


def test_the_count_of_a_producer_in_the_body_before_includes_the_reads_of_this_one():
    previous = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0), _lrModule('B', 20, slot=0)])
    wait = _waitModule()
    body = _body([_lrModule('A', 40, slot=0)], [wait, _mfmaModule(20, 20)])
    SLW.assignCountedLgkmWaits(body, [previous])
    # B (v20) is followed by the read of slot 0 of this body
    assert _count(wait) == 1


def test_a_body_with_several_predecessors_takes_the_smallest_count():
    near = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0)])
    far = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0), _lrModule('B', 50, slot=0), _lrModule('B', 54, slot=0)])
    wait = _waitModule()
    body = _body([wait, _mfmaModule(10, 10)])
    SLW.assignCountedLgkmWaits(body, [near, far])
    assert _count(wait) == 0


def test_the_count_is_clamped_to_the_largest_lgkmcnt_that_waits():
    reads = [_lrModule('B', 100 + 4 * i, slot=0) for i in range(20)]
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), _lrModule('B', 10, slot=0)] + reads, [wait, _mfmaModule(10, 10)])
    SLW.assignCountedLgkmWaits(body, [])
    assert _count(wait) == _MAX_LGKM_WAIT == 14


def test_an_mfma_wait_without_a_producer_in_range_drains_fully():
    wait = _waitModule()
    body = _body([wait, _mfmaModule(10, 20)])
    SLW.assignCountedLgkmWaits(body, [])
    assert _count(wait) == 0


def test_an_mfma_wait_whose_producer_is_in_no_predecessor_history_drains_fully():
    """The producer is two bodies back: the near predecessor only holds other reads."""
    near = _body([_mfmaModule(0, 0), _lrModule('B', 50, slot=0), _lrModule('B', 54, slot=0)])
    wait = _waitModule()
    body = _body([_lrModule('A', 40, slot=0)], [wait, _mfmaModule(10, 10)])
    SLW.assignCountedLgkmWaits(body, [near])
    assert _count(wait) == 0


def test_an_mfma_wait_drains_fully_when_one_predecessor_has_no_producer():
    found = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0), _lrModule('B', 50, slot=0), _lrModule('B', 54, slot=0)])
    missing = _body([_mfmaModule(0, 0), _lrModule('A', 70, slot=0)])
    wait = _waitModule()
    body = _body([wait, _mfmaModule(10, 10)])
    SLW.assignCountedLgkmWaits(body, [found, missing])
    # with the producer in `found` alone the count would be 2.
    assert _count(wait) == 0


def test_an_mfma_wait_with_a_named_operand_drains_fully():
    producer = _lrModule('A', 10, slot=0)
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), producer], [_lrModule('B', 20, slot=1)], [wait, _mfmaModule(10, _namedVreg())])
    SLW.assignCountedLgkmWaits(body, [])
    # the index of the named operand is unknown, so the count of 1 for v10 alone is not enough.
    assert _count(wait) == 0


def test_a_read_with_a_named_destination_may_fill_any_operand():
    named = _lrModule('B', 20, slot=1)
    named.instructions[0].dst = _namedVreg()
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0)], [named], [_lrModule('B', 50, slot=2)],
                 [wait, _mfmaModule(10, 10)])
    SLW.assignCountedLgkmWaits(body, [])
    # the named read may fill v10 and one read follows it; counting the A read of slot 0 would give 2.
    assert _count(wait) == 1


def test_an_mfma_wait_whose_slot_consumes_no_vgpr_is_dropped():
    scalar = types.SimpleNamespace(regType='s', regName=None, regIdx=4, regNum=2)
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0)], [wait, _mfmaModule(None, scalar)])
    SLW.assignCountedLgkmWaits(body, [])
    assert wait.instructions == []


def test_an_operand_no_read_writes_is_ignored_while_another_has_a_producer():
    """The scale permute selector is loop invariant and written by no local read."""
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), _lrModule('A', 10, slot=0)], [_lrModule('B', 20, slot=1)],
                 [wait, _mfmaModule(10, 99)])
    SLW.assignCountedLgkmWaits(body, [])
    assert _count(wait) == 1


def test_ds_reads_stay_in_emitted_order_on_gfx950():
    """The counts assume the emitted order of the reads is their schedule order.

    Nothing reorders them on gfx950: ScheduleIterAlg 4 (StinkyTofu) has no backend for it.
    """
    assert not rocisa.isSupportedByStinkyTofu((9, 5, 0))


def test_the_reads_of_a_slot_chain_in_tensor_order_when_it_has_an_mfma():
    """A, B, SA, SB: the scale read listed first in the slot is issued after the B read."""
    scale = _lrModule('SA', 60, slot=0, regs=1)
    b = _lrModule('B', 10, slot=0)
    wait = _waitModule()
    body = _body([_mfmaModule(0, 0), scale, b], [wait, _mfmaModule(10, 10)])
    SLW.assignCountedLgkmWaits(body, [])
    assert _count(wait) == 1


def test_a_global_read_wait_counts_behind_its_collision_read_and_names_its_registers():
    collided = _lrModule('A', 10, slot=0)
    wait = _waitModule(collisions=[collided.source])
    body = _body([collided, _lrModule('B', 20, slot=0)], [_mfmaModule(0, 0), _lrModule('B', 30, slot=1)], [wait])
    SLW.assignCountedLgkmWaits(body, [[]])
    # the B reads of slots 0 and 1 follow the collision read
    assert _count(wait) == 2
    assert "collides with: v10-13" in wait.instructions[0].comment


def test_a_global_read_wait_is_clamped_to_the_largest_lgkmcnt_that_waits():
    collided = _lrModule('A', 10, slot=0)
    reads = [_lrModule('B', 100 + 4 * i, slot=0) for i in range(20)]
    wait = _waitModule(collisions=[collided.source])
    body = _body([collided] + reads, [_mfmaModule(0, 0)], [wait])
    SLW.assignCountedLgkmWaits(body, [[]])
    assert _count(wait) == _MAX_LGKM_WAIT == 14


def test_a_global_read_wait_finds_its_collision_read_in_the_previous_body_whatever_registers_that_copy_fills():
    """The copies of an unrolled loop fill different registers for the same read; the read is matched by name."""
    pred_read = _lrModule('A', 40, slot=2)          # the copy that ran before fills v40
    pred = _body([], [], [pred_read, _lrModule('B', 50, slot=2)])
    this_read = _lrModule('A', 10, slot=2)          # this copy fills v10
    wait = _waitModule(collisions=[this_read.source])
    body = _body([wait], [_lrModule('B', 60, slot=1)], [this_read])
    SLW.assignCountedLgkmWaits(body, [pred])
    # behind the collision read of the previous body: its B read, and nothing of this body before the wait
    assert _count(wait) == 1


def test_a_global_read_wait_counts_the_reads_it_is_ordered_behind():
    collided = _lrModule('A', 10, slot=0)
    chain = _lrModule('B', 20, slot=1)
    mfma = _mfmaModule(0, 0)
    wait = _waitModule(collisions=[collided.source])
    # the wait follows the chain of slot 1 through its before link
    wait.before = chain.moduleId
    body = _body([collided], [mfma, chain, wait])
    SLW.assignCountedLgkmWaits(body, [[]])
    assert _count(wait) == 1


def test_a_global_read_wait_keeps_the_full_drain_when_its_collision_read_may_not_be_issued_yet():
    collided = _lrModule('A', 10, slot=0)
    wait = _waitModule(collisions=[collided.source])
    # the wait is not ordered behind the read of its own slot
    body = _body([_mfmaModule(0, 0), collided, wait])
    SLW.assignCountedLgkmWaits(body, [[]])
    assert wait.instructions == _FULL_DRAIN


def test_a_global_read_wait_keeps_the_full_drain_when_the_collision_read_is_not_in_the_body():
    other = _lrModule('A', 10, slot=0)
    wait = _waitModule(collisions=[_lrModule('B', 30, slot=3).source])
    body = _body([_mfmaModule(0, 0), other], [wait])
    SLW.assignCountedLgkmWaits(body, [[]])
    assert wait.instructions == _FULL_DRAIN


def test_a_global_read_wait_keeps_the_full_drain_when_the_collision_read_is_not_in_the_predecessor_history():
    collided = _lrModule('A', 10, slot=1)
    wait = _waitModule(collisions=[collided.source])
    # the read is in the body, but after the wait, and no predecessor issued it.
    body = _body([wait], [_mfmaModule(0, 0), collided])
    SLW.assignCountedLgkmWaits(body, [[]])
    assert wait.instructions == _FULL_DRAIN


def test_a_global_read_wait_follows_before_links_inside_its_own_slot_only():
    """Module ids are only unique within a slot: an id of the wait's chain may name a module of a later slot."""
    collided = _lrModule('A', 10, slot=0)
    unrelated = _lrModule('B', 20, slot=1)
    anchor = _mfmaModule(0, 0)
    anchor.moduleId, unrelated.moduleId = 2, 9
    wait = _waitModule(collisions=[collided.source], before=anchor.moduleId)
    # A module of the next slot that reuses the id 2 of the wait's chain and sits behind the read of this slot.
    reused = _mfmaModule(0, 0)
    reused.moduleId, reused.before = 2, unrelated.moduleId
    body = _body([collided], [anchor, unrelated, wait], [reused])
    SLW.assignCountedLgkmWaits(body, [[]])
    # the read of slot 1 is not ordered behind the wait, so only the collision read itself precedes it
    assert _count(wait) == 0


def test_registers_are_written_as_runs():
    assert SLW._formatRegisters({44, 45, 46, 47, 76, 87}) == "v44-47 v76 v87"


# ---------------------------------------------------------------------------
# Solution validation
# ---------------------------------------------------------------------------
_MT16X16 = [16, 16, 128, 1, 1, 1, 1, 1, 1]
_MT48X128 = [16, 16, 128, 1, 1, 3, 4, 1, 2]
_MT160X128 = [16, 16, 128, 1, 1, 5, 4, 2, 2]


def _deep(gfx950_iim, assembler, mi=_MT16X16, depth_u=1024, **over):
    over.setdefault("PrefetchLocalRead", 3)
    over.setdefault("PrefetchGlobalRead", 2)
    over.setdefault("WorkGroup", [16, 4, 1])
    # The tuned kernels read 16 bytes at a time; a wider read is held to the classic LoopIters >= PLR rule.
    over.setdefault("LocalReadVectorWidth", 16)
    return _solve(gfx950_iim, assembler, mi, depth_u, **over)


@pytest.mark.parametrize("plr", [2, 3])
@pytest.mark.parametrize("pgr", [1, 2])
def test_a_tuned_skinny_solution_keeps_its_prefetch_local_read(gp_gfx950, gfx950_iim, assembler, plr, pgr):
    sol = _deep(gfx950_iim, assembler, PrefetchLocalRead=plr, PrefetchGlobalRead=pgr)
    assert sol["Valid"]
    assert sol["PrefetchLocalRead"] == plr


def test_a_lookahead_no_smaller_than_the_loop_iterations_is_kept(gp_gfx950, gfx950_iim, assembler):
    """The classic path turns a PLR of at least LoopIters into 0; the scheduler clamps it per tensor instead."""
    sol = _deep(gfx950_iim, assembler, mi=_MT48X128, depth_u=256, PrefetchLocalRead=3, PrefetchGlobalRead=1)
    assert sol["Valid"]
    assert sol["PrefetchLocalRead"] == 3


@pytest.mark.parametrize("lsu", [2, 4])
def test_local_split_u_runs_with_a_deep_lookahead(gp_gfx950, gfx950_iim, assembler, lsu):
    assert _deep(gfx950_iim, assembler, WorkGroup=[16, 4, lsu])["Valid"]


def _assert_rejected(sol, capsys, reason):
    assert not sol["Valid"]
    assert reason in capsys.readouterr().out


def test_a_deep_lookahead_with_a_multi_du_split_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    """DepthU 256 with a macro tile past the 128-K data unroll splits each K iteration in two."""
    _assert_rejected(_deep(gfx950_iim, assembler, mi=_MT160X128, depth_u=256, PrefetchGlobalRead=1, WorkGroup=[16, 16, 1]), capsys,
                     "requires a single DepthU per K iteration")


def test_a_deep_lookahead_with_the_dual_period_schedule_is_rejected(gp_gfx950, gfx950_iim, assembler, capsys):
    sol = _deep(gfx950_iim, assembler, mi=_MT48X128, depth_u=128, WorkGroup=[16, 16, 1])
    _assert_rejected(sol, capsys, "dual-period")


@pytest.mark.parametrize("plr", [0, 1])
def test_a_lookahead_below_two_validates_as_before(gp_gfx950, gfx950_iim, assembler, plr):
    sol = _deep(gfx950_iim, assembler, PrefetchLocalRead=plr)
    assert sol["Valid"]
    assert sol["PrefetchLocalRead"] == plr


# ---------------------------------------------------------------------------
# Counted global-read waits across the copies of an unrolled loop
# ---------------------------------------------------------------------------


def _sections(asm):
    """Text of each named section ('PRELOOP', 'MAINLOOP_C0', ...) of an emitted kernel."""
    parts = re.split(r"^/\* (\w+) (start|end) \*/$", asm, flags=re.M)
    return {parts[i]: parts[i + 2] for i in range(1, len(parts) - 2, 3) if parts[i + 1] == "start"}


def _ds_read_dst_regs(line):
    m = re.match(r"ds_read\w+ v(?:(\d+)|\[(\d+):(\d+)\])", line)
    if not m:
        return set()
    lo, hi = (int(m.group(1)),) * 2 if m.group(1) else (int(m.group(2)), int(m.group(3)))
    return set(range(lo, hi + 1))


def _wait_registers(line):
    regs = set()
    for lo, hi in re.findall(r"v(\d+)(?:-(\d+))?", line.split("collides with:")[1]):
        regs |= set(range(int(lo), int(hi or lo) + 1))
    return regs


def test_a_counted_global_read_wait_covers_the_collision_read_of_the_previous_unroll_copy(gp_gfx950, gfx950_iim, assembler):
    """Unroll copies fill different registers for the same read; the count must still reach the read the wait names."""
    sections = _sections(emit(gfx950_iim, assembler, _MT16X16, depth_u=512, PrefetchLocalRead=3,
                              PrefetchGlobalRead=2, WorkGroup=[16, 4, 1], LocalReadVectorWidth=16))
    copies = sorted(name for name in sections if name.startswith("MAINLOOP_C"))
    assert len(copies) > 1
    checked = 0
    for n, name in enumerate(copies):
        lines = [ln.strip() for ln in sections[name].split("\n") if ln.strip()]
        own_reads = [ln for ln in lines if ln.startswith("ds_read")]
        previous = [ln.strip() for ln in sections[copies[n - 1]].split("\n") if ln.strip().startswith("ds_read")]
        issued = 0
        for ln in lines:
            if ln.startswith("ds_read"):
                issued += 1
            m = re.match(r"s_waitcnt lgkmcnt\((\d+)\)\s+// Wait for the LR this GR collides with", ln)
            if not m:
                continue
            regs = _wait_registers(ln)
            named = [r for r in own_reads if _ds_read_dst_regs(r) & regs]
            assert named, "the wait names no read of its own copy"
            behind = []
            for read in named:
                key = read.split("//")[1].strip()
                earlier = [j for j, r in enumerate(previous) if r.split("//")[1].strip() == key]
                assert earlier
                behind.append(len(previous) - 1 - earlier[-1] + issued)
            assert int(m.group(1)) <= min(min(behind), _MAX_LGKM_WAIT), (name, ln)
            checked += 1
    assert checked


# ---------------------------------------------------------------------------
# vgprIndicesOrNone
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("register,expected", [
    (vgpr(10, 4), list(range(10, 14))),
    (vgpr("Name", 2), None),
    (types.SimpleNamespace(regType='v', regName=None, holderName='h', regIdx=-1, regNum=4), None),
    (types.SimpleNamespace(regType='v', regName='x', regIdx=7, regNum=4), None),
    (sgpr(4, 2), []),
    (None, []),
], ids=["vgpr", "named-vgpr", "holder-without-index", "allocated-named-vgpr", "sgpr", "none"])
def test_vgpr_indices_are_known_only_for_a_concrete_vgpr(register, expected):
    indices = vgprIndicesOrNone(register)
    assert indices is None if expected is None else list(indices) == expected


# ---------------------------------------------------------------------------
# Passes of the scheduler at a deep lookahead
# ---------------------------------------------------------------------------
def _sync_wait_collisions(slot):
    return [op.collisions for gr in slot.grs for op in gr.preOps if isinstance(op, WaitLROp) and op.has_sync]


@pytest.mark.parametrize("plr", [2, 3])
def test_the_surviving_global_read_wait_of_a_slot_covers_the_collisions_of_every_global_read(plr, monkeypatch):
    """group_lr_gr keeps one sync wait per slot; it must name the collision reads of the waits it drops."""
    expected = {}
    group = LogicalScheduler.group_lr_gr

    def record(self):
        for slots in self._partitions:
            for slot in slots:
                expected[id(slot)] = [id(lr) for collisions in _sync_wait_collisions(slot) for lr in collisions]
        group(self)

    monkeypatch.setattr(LogicalScheduler, "group_lr_gr", record)
    scheduler = LogicalScheduler(_config(plr))
    scheduler.build()
    merged = 0
    for slots in scheduler._partitions:
        for slot in slots:
            (kept,) = _sync_wait_collisions(slot) or [[]]
            assert sorted({id(lr) for lr in kept}) == sorted(set(expected[id(slot)]))
            merged += len(expected[id(slot)]) > 1
    assert merged


def _preops(scheduler):
    return [[(type(op).__name__, getattr(op, "has_sync", None)) for placement in slot.grs + slot.lrs + [slot.mfma]
             for op in placement.preOps] for slot in scheduler._partitions[0]]


@pytest.mark.parametrize("plr", [2, 3])
def test_the_barrier_downgrades_leave_a_counted_schedule_alone(plr):
    """They rely on the MFMA wait draining lgkm, which a counted wait does not: they only run below lookahead two."""
    scheduler = LogicalScheduler(_config(plr))
    scheduler.build()
    before = _preops(scheduler)
    deep = copy.deepcopy(scheduler)
    deep.remove_unnecessary_wait_lr_sync()
    assert _preops(deep) == before
    # The same schedule read at a lookahead of one is changed by the pass, so the equality above is not vacuous.
    shallow = copy.deepcopy(scheduler)
    shallow.config.plr = 1
    shallow.remove_unnecessary_wait_lr_sync()
    assert _preops(shallow) != before


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("plr", [2, 3])
def test_counted_waits_are_assigned_against_the_bodies_that_can_run_before(plr, pgr, monkeypatch):
    scheduler = _built(plr, pgr)
    uf = scheduler.unroll_factor
    calls = []
    monkeypatch.setattr("tensilelite.Components.Subtile.LogicalScheduler.assignCountedLgkmWaits",
                        lambda body, predecessors: calls.append((body, predecessors)))
    scheduler._preloop_emitted = "preloop"
    scheduler._emitted_per_unroll = [f"main{i}" for i in range(uf)]
    scheduler._ngll_per_unroll = [f"ngll{i}" for i in range(uf)]
    scheduler._nll_per_unroll = [f"nll{i}" for i in range(uf)]
    scheduler._assign_counted_lgkm_waits()
    expected = []
    for ui in range(uf):
        entry = ["preloop"] if ui == 0 else []
        expected.append((f"main{ui}", [f"main{(ui - 1) % uf}"] + entry))
        if pgr == 2:
            expected.append((f"ngll{ui}", [f"main{(ui - 1) % uf}"] + entry))
        before = "ngll" if pgr == 2 else "main"
        expected.append((f"nll{ui}", [f"{before}{(ui - 1) % uf}"] + entry))
    assert calls == expected
    assert (plr == 2) == (uf > 1)


# ---------------------------------------------------------------------------
# Solution refusals
# ---------------------------------------------------------------------------
def _refusalState(isa=(9, 5, 0), plr=2, pgr=2, **problemType):
    dtype = types.SimpleNamespace(is8bitFloat=lambda: True)
    pt = {"MXBlockA": 32, "MXBlockB": 32, "DataTypeA": dtype, "DataTypeB": dtype, "TransposeA": True,
          "TransposeB": False}
    pt.update(problemType)
    return {"ProblemType": pt, "ISA": isa, "PrefetchLocalRead": plr, "PrefetchGlobalRead": pgr}


@pytest.mark.parametrize("state,kwargs,message", [
    (_refusalState(isa=(12, 5, 0)), {}, "implemented for gfx950 only"),
    (_refusalState(MXBlockA=0), {}, "requires MXFP8"),
    (_refusalState(DataTypeB=types.SimpleNamespace(is8bitFloat=lambda: False)), {}, "requires MXFP8"),
    (_refusalState(TransposeA=False), {}, "requires a TN layout"),
    (_refusalState(TransposeB=True), {}, "requires a TN layout"),
    (_refusalState(), {"dualPeriodMXFP8": True}, "dual-period"),
    (_refusalState(), {"multiDU": True}, "requires a single DepthU per K iteration"),
    (_refusalState(pgr=0), {}, "requires PrefetchGlobalRead 1, 2 or 3"),
    (_refusalState(plr=4), {}, "supports PrefetchLocalRead 0 to 3, got 4"),
], ids=["not-gfx950", "not-mx", "not-fp8", "not-tn-a", "not-tn-b", "dual-period", "multi-du", "pgr0", "plr4"])
def test_a_solution_outside_the_deep_lookahead_scope_is_refused_with_its_reason(state, kwargs, message):
    refusal = subtileDeepPlrRefusal(state, kwargs.get("dualPeriodMXFP8", False), kwargs.get("multiDU", False))
    assert message in refusal


def test_a_solution_inside_the_deep_lookahead_scope_is_not_refused():
    assert subtileDeepPlrRefusal(_refusalState(), False, False) is None
