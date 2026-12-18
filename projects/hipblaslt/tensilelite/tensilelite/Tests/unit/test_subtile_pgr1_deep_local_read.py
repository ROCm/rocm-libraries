# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Structural invariants of the subtile logical schedule at PrefetchGlobalRead 1 with a deep local read.

test_subtile_deep_local_read.py pins the placement, operand sets, copies, preloop and the counted
global-read waits of PrefetchLocalRead 2 and 3 at PrefetchGlobalRead 2 only; the PGR 1 kernels are covered
there by Solution validity alone.  With PGR 1 a global read of tile i+1 goes into the LDS buffer the local
reads of tile i-1 left, and it carries no local-read wait of its own (PGR 2 does), so that hazard rests on
the barriers the schedule puts after the last read of that buffer.  The schedule is checked as built,
over the unrolled loop copies and the wrap into the next iteration:
  * an A or B read runs exactly PrefetchLocalRead chunks ahead of its consumer;
  * a read fills the register tile its consumer reads, and a wait on local reads sits between them;
  * a read never overwrites a register tile before the last consumer of the previous read of it;
  * a local read of LDS data follows the barriered wait on the global read that wrote it;
  * a global read follows a barrier that comes after the last local read of the buffer it overwrites.
"""

import copy
import functools

import pytest

from test_subtile_deep_local_read import _config
from tensilelite.Components.Subtile.LogicalScheduler import LogicalScheduler, SyncOp, WaitGROp, WaitLROp

pytestmark = pytest.mark.unit

_TENSORS = ("A", "B", "SA", "SB")
_LAPS = 3

# (numMFMATilesM, numMFMATilesN, numSubIterK): the 2x2 wave tile of the neighbouring tests, wider and
# taller ones, and a loop of four K steps, where the scales' lookahead is clamped below the PLR.
_SHAPES = [(2, 2, 8), (4, 2, 8), (2, 4, 8), (2, 2, 4)]


@functools.lru_cache(maxsize=None)
def _built(plr, numMFMATilesM, numMFMATilesN, numSubIterK):
    scheduler = LogicalScheduler(_config(plr, pgr=1, numMFMATilesM=numMFMATilesM,
                                         numMFMATilesN=numMFMATilesN, numSubIterK=numSubIterK))
    scheduler.build()
    return scheduler


def _schedules():
    for plr in (2, 3):
        for shape in _SHAPES:
            yield pytest.param(plr, *shape, id=f"plr{plr}-{shape[0]}x{shape[1]}-k{shape[2]}")


def _slots(scheduler):
    return scheduler._partitions[0]


def _placements(slot):
    return [slot.mfma] + slot.lrs + slot.grs


def _chunks(lr):
    return list(lr.tiles.subIterK_list)


def _readers(scheduler):
    """(absolute iteration, local read) of the unrolled loop copies, repeated for several laps."""
    unroll = scheduler.unroll_factor
    for iteration in range(_LAPS * unroll):
        for slot in _slots(scheduler):
            for lr in slot.lrs:
                yield iteration, slot.subIterK, lr


def _consumers(scheduler, iteration, lr):
    """(MFMA position, tile id, register tile) of every use of what a local read loads."""
    steps, unroll = len(_slots(scheduler)), scheduler.unroll_factor
    tileMap = lr.vgpr_tile_map[iteration % unroll]
    for chunk in _chunks(lr):
        position = iteration * steps + lr.mtIteration * steps + chunk
        consumerIteration = position // steps
        mfmaMaps = _slots(scheduler)[chunk].mfma.vgpr_tile_maps[lr.tensor]
        yield position, chunk, tileMap, mfmaMaps[consumerIteration % unroll]


# ---------------------------------------------------------------------------
# Read-ahead depth
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("plr,tilesM,tilesN,steps", _schedules())
def test_an_a_or_b_read_runs_plr_chunks_ahead_of_its_consumer(plr, tilesM, tilesN, steps):
    scheduler = _built(plr, tilesM, tilesN, steps)
    assert scheduler.config.lrLookahead == plr
    checked = 0
    for slot in _slots(scheduler):
        for lr in slot.lrs:
            if lr.tensor not in ("A", "B"):
                continue
            (chunk,) = _chunks(lr)
            assert slot.subIterK + plr == chunk + steps * lr.mtIteration, str(lr)
            checked += 1
    assert checked == 2 * steps


@pytest.mark.parametrize("plr,tilesM,tilesN,steps", _schedules())
def test_a_scale_read_precedes_its_first_consumer(plr, tilesM, tilesN, steps):
    scheduler = _built(plr, tilesM, tilesN, steps)
    reads = 0
    for iteration, slotIndex, lr in _readers(scheduler):
        if lr.tensor not in ("SA", "SB"):
            continue
        position = iteration * steps + slotIndex
        assert min(pos for pos, *_ in _consumers(scheduler, iteration, lr)) > position, str(lr)
        reads += 1
    assert reads


# ---------------------------------------------------------------------------
# Local read -> consumer
# ---------------------------------------------------------------------------
def _waitsOnLocalReads(scheduler):
    """Positions of the MFMAs that wait for local reads, over the laps and the one after them."""
    steps, unroll = len(_slots(scheduler)), scheduler.unroll_factor
    return sorted(iteration * steps + slot.subIterK
                  for iteration in range((_LAPS + 1) * unroll) for slot in _slots(scheduler)
                  if any(isinstance(op, WaitLROp) for op in slot.mfma.preOps))


def _assertEveryReadIsWaited(scheduler):
    steps = len(_slots(scheduler))
    waits = _waitsOnLocalReads(scheduler)
    for iteration, slotIndex, lr in _readers(scheduler):
        written = iteration * steps + slotIndex
        for position, chunk, tileMap, mfmaMap in _consumers(scheduler, iteration, lr):
            for tileId, register in tileMap.items():
                assert mfmaMap[tileId] == register, f"{lr}: the MFMA of chunk {chunk} reads another register"
            # A wait issued with the MFMA of slot q runs before the reads of slot q, so it covers a read
            # of an earlier slot only.
            assert any(written < q <= position for q in waits), f"{lr}: no wait before its consumer"


@pytest.mark.parametrize("plr,tilesM,tilesN,steps", _schedules())
def test_every_read_fills_the_register_its_mfma_reads_and_is_waited_before_it(plr, tilesM, tilesN, steps):
    _assertEveryReadIsWaited(_built(plr, tilesM, tilesN, steps))


def _assertNoRegisterClobbered(scheduler):
    steps = len(_slots(scheduler))
    uses = {}
    for iteration, slotIndex, lr in _readers(scheduler):
        written = iteration * steps + slotIndex
        last = {}
        for position, _, tileMap, _ in _consumers(scheduler, iteration, lr):
            for register in tileMap.values():
                last[register] = max(last.get(register, written), position)
        for register, lastUse in last.items():
            uses.setdefault((lr.tensor, register), []).append((written, lastUse, str(lr)))
    for (tensor, register), spans in uses.items():
        spans.sort()
        for (written, lastUse, name), (nextWritten, _, nextName) in zip(spans, spans[1:]):
            assert lastUse < nextWritten, (
                f"{nextName} refills {tensor} register tile {register} at {nextWritten} "
                f"before the last use at {lastUse} of {name}")


@pytest.mark.parametrize("plr,tilesM,tilesN,steps", _schedules())
def test_a_read_never_refills_a_register_tile_before_the_last_use_of_the_previous_data(plr, tilesM, tilesN, steps):
    _assertNoRegisterClobbered(_built(plr, tilesM, tilesN, steps))


# ---------------------------------------------------------------------------
# Global read <-> local read through the LDS buffers
# ---------------------------------------------------------------------------
def _ancestors(placement):
    """The placement and every same-slot placement it must follow."""
    found, pending = [], [placement]
    while pending:
        current = pending.pop()
        if any(current is seen for seen in found):
            continue
        found.append(current)
        pending.extend(dep.ref for dep in current.deps if dep.mt_offset == 0)
    return found


def _hasBarrieredGlobalWait(placement):
    return any(isinstance(op, WaitGROp) and op.has_sync for op in placement.preOps)


def _barrierSlots(scheduler):
    """Slots that hold a wait on global reads with a barrier."""
    return {slot.subIterK for slot in _slots(scheduler) if any(map(_hasBarrieredGlobalWait, _placements(slot)))}


def _followsBarrier(scheduler, placement, slotIndex, afterSlot, wraps):
    """True if a barriered global wait is ordered before `placement` of slot `slotIndex`.

    The wait has to come after slot `afterSlot`: of the same iteration, or of the previous one if `wraps`.
    A wait of the placement's own slot counts only if the placement or one it follows carries it.
    """
    if any(map(_hasBarrieredGlobalWait, _ancestors(placement))):
        return True
    slots = _barrierSlots(scheduler)
    return any(afterSlot < q < slotIndex for q in slots) or (wraps and any(q > afterSlot for q in slots))


def _writers(scheduler, lr, chunk):
    """The global reads, one slot each, that write the LDS data of one chunk of a local read."""
    tiles = set(lr.tiles.tileId_list)
    return [(slot.subIterK, gr) for slot in _slots(scheduler) for gr in slot.grs
            if gr.tensor == lr.tensor and gr.mtIteration == 1
            and chunk in gr.tiles.subIterK_list and tiles & set(gr.tiles.tileId_list)]


def _assertLocalReadsFollowTheirGlobalRead(scheduler):
    for slot in _slots(scheduler):
        for lr in slot.lrs:
            for chunk in _chunks(lr):
                writers = _writers(scheduler, lr, chunk)
                assert writers, f"{lr}: no global read writes its data"
                for writeSlot, gr in writers:
                    # A read of the next tile (mt 1) follows a write of this iteration, a read of this tile
                    # (mt 0) one of the previous iteration.
                    wraps = lr.mtIteration == 0
                    assert wraps or slot.subIterK > writeSlot, f"{lr} is placed before {gr}"
                    assert _followsBarrier(scheduler, lr, slot.subIterK, writeSlot, wraps), \
                        f"{lr}: {gr} is not waited with a barrier"


@pytest.mark.parametrize("plr,tilesM,tilesN,steps", _schedules())
def test_a_local_read_follows_the_barriered_wait_on_the_global_read_that_wrote_its_data(plr, tilesM, tilesN, steps):
    _assertLocalReadsFollowTheirGlobalRead(_built(plr, tilesM, tilesN, steps))


def _isBarrier(op):
    return isinstance(op, SyncOp) or (isinstance(op, (WaitGROp, WaitLROp)) and op.has_sync)


def _assertGlobalReadsFollowTheLastReadOfTheirBuffer(scheduler):
    """A global read of tile i+1 overwrites the buffer the mt 0 reads of tile i-1 used."""
    slots = _slots(scheduler)
    for tensor in _TENSORS:
        # A tensor read ahead entirely (every read mt 1) has no read of the buffer in the previous iteration.
        lastRead = max((slot.subIterK for slot in slots for lr in slot.lrs
                        if lr.tensor == tensor and lr.mtIteration == 0), default=-1)
        barriers = {slot.subIterK for slot in slots
                    if any(_isBarrier(op) for member in _placements(slot) for op in member.preOps)}
        for slot in slots:
            for gr in slot.grs:
                if gr.tensor != tensor:
                    continue
                own = any(_isBarrier(op) for member in _ancestors(gr) for op in member.preOps)
                # The barrier is after the last read in the previous iteration or before the write in this one.
                assert own or any(q > lastRead or q < slot.subIterK for q in barriers), \
                    f"{gr} may overwrite data a wave is still reading"


@pytest.mark.parametrize("plr,tilesM,tilesN,steps", _schedules())
def test_a_global_read_follows_a_barrier_after_the_last_local_read_of_the_buffer_it_overwrites(
        plr, tilesM, tilesN, steps):
    _assertGlobalReadsFollowTheLastReadOfTheirBuffer(_built(plr, tilesM, tilesN, steps))


# ---------------------------------------------------------------------------
# The checks fail on a schedule that breaks what they pin.
# ---------------------------------------------------------------------------
def _mutated(plr, mutate):
    scheduler = copy.deepcopy(_built(plr, 2, 2, 8))
    for slot in _slots(scheduler):
        mutate(slot)
    return scheduler


def _dropMfmaWaits(slot):
    slot.mfma.preOps = [op for op in slot.mfma.preOps if not isinstance(op, WaitLROp)]


def _dropBarriers(slot):
    for member in _placements(slot):
        member.preOps = [op for op in member.preOps if not _isBarrier(op)]


def _shareARegisters(slot):
    for lr in slot.lrs:
        if lr.tensor == "A":
            lr.vgpr_tile_map = [{0: 0, 1: 1} for _ in lr.vgpr_tile_map]


@pytest.mark.parametrize("plr", [2, 3])
@pytest.mark.parametrize("mutate,check", [
    (_dropMfmaWaits, _assertEveryReadIsWaited),
    (_dropBarriers, _assertLocalReadsFollowTheirGlobalRead),
    (_dropBarriers, _assertGlobalReadsFollowTheLastReadOfTheirBuffer),
    (_shareARegisters, _assertNoRegisterClobbered),
    (_shareARegisters, _assertEveryReadIsWaited),
], ids=["no_wait_lr", "no_barrier_lr", "no_barrier_gr", "shared_register_clobber", "shared_register_mismatch"])
def test_the_checks_catch_a_broken_schedule(plr, mutate, check):
    check(_built(plr, 2, 2, 8))
    with pytest.raises(AssertionError):
        check(_mutated(plr, mutate))
