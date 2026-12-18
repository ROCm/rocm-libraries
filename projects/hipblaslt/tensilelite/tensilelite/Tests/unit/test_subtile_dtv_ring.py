# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToVgprA late A ring tests.

The ring keeps a few A operand sets, one per window in flight, instead of one set per prefetched window.  The
schedule shape (slot placement, addressing, preloop and NLL contents) and the ring checks are tested on the logical
scheduler; the fallback order is tested on buildWithRingOnOverflow.  None of it needs a GPU.
"""

from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile import LogicalScheduler as scheduler_module
from tensilelite.Components.Subtile.LogicalScheduler import (
    DtvReuseGapError, LogicalScheduler, ReadGranularity, SchedulerConfig, _dtv_ring_slot_plan,
)
from tensilelite.Components.Subtile.Kernel import buildWithRingOnOverflow
from tensilelite.Components.Subtile.SubtileDTVEmit import dtvLoadOffsets, shiftDtvRingSrdLimit

pytestmark = pytest.mark.unit

MMA_TILE_BYTES = 16 * 128
WAVEFRONT = 64


def _grans(mn, k):
    return ReadGranularity(mn=mn, k=k)


def _config(**overrides):
    params = dict(
        numMFMATilesM=7, numMFMATilesN=1, numSubIterK=2,
        lrA=_grans(1, 1), lrB=_grans(1, 1), grA=_grans(1, 1), grB=_grans(1, 2),
        lrSA=_grans(1, 1), lrSB=_grans(1, 1), grSA=_grans(1, 2), grSB=_grans(1, 2),
        pgr=1, dtvTensors=("A",), dtvRing=3)
    params.update(overrides)
    return SchedulerConfig(**params)


def _scheduler(pgr=1, **overrides):
    scheduler = LogicalScheduler(_config(pgr=pgr, **overrides))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    return scheduler


def _aGrs(scheduler):
    return [gr for slot in scheduler._partitions[0] for gr in slot.grs if gr.tensor == "A"]


def _ops(emitted):
    return [em for region in emitted for slot in region for em in slot]


def _cells(grs):
    return [(tile, window) for gr in grs
            for tile in range(gr.tiles.tileId_start, gr.tiles.tileId_end)
            for window in range(gr.tiles.subIterK_start, gr.tiles.subIterK_end)]


# ---- configuration ----

def test_config_rejects_a_bad_ring():
    with pytest.raises(AssertionError):
        _config(dtvTensors=())
    with pytest.raises(AssertionError):
        _config(dtvRing=1)
    with pytest.raises(AssertionError):
        _config(dtvRing=4)
    with pytest.raises(AssertionError):
        _config(dtvSpareSet=True)


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_ring_peak_is_ring_sets_of_the_tiles_of_a_window(pgr):
    scheduler = _scheduler(pgr)
    assert scheduler.config._num_operand_sets("A") == 3
    assert scheduler.tile_peaks["A"] == 3 * 7


# ---- slot plan ----

def test_slot_plan_picks_the_smallest_lead_per_tile_and_splits_the_tiles_by_it():
    plan = _dtv_ring_slot_plan(3, 2, 7, 1)
    assert plan
    assert all(load.mt in (0, 1) for load in plan)
    covered = sorted((tile, load.window) for load in plan for tile in range(load.tile_start, load.tile_end))
    assert covered == [(tile, window) for tile in range(7) for window in range(2)]


def test_slot_plan_without_enough_gap_is_a_reuse_gap_error():
    with pytest.raises(DtvReuseGapError):
        _dtv_ring_slot_plan(2, 2, 7, 1)


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_every_window_tile_cell_is_loaded_once_per_body(pgr):
    scheduler = _scheduler(pgr)
    assert sorted(_cells(_aGrs(scheduler))) == [(tile, window) for tile in range(7) for window in range(2)]


def test_ring_load_slots_are_sorted_by_the_load_order_key():
    scheduler = _scheduler()
    for slot in scheduler._partitions[0]:
        keys = [scheduler._gr_sort_key(gr) for gr in slot.grs if gr.tensor == "A"]
        assert keys == sorted(keys)


# ---- the ring checks ----

def test_ring_checks_accept_the_schedule():
    scheduler = _scheduler()
    scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_a_load_too_close_to_the_last_read(monkeypatch):
    scheduler = _scheduler()
    monkeypatch.setattr(scheduler_module, "DTV_MIN_MFMA_GAP", 10 ** 6)
    with pytest.raises(DtvReuseGapError):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_a_load_outside_the_lead_range():
    scheduler = _scheduler()
    _aGrs(scheduler)[0].subIterK_slot = 1000
    with pytest.raises(AssertionError, match="windows ahead"):
        scheduler._check_dtv_loads_avoid_live_operands()


# ---- addressing ----

def test_one_global_read_increment_per_body_after_the_last_a_load():
    scheduler = _scheduler()
    incs = [em for em in _ops(scheduler._emitted) if em.opType == "gr_inc" and em.source.tensor == "A"]
    assert len(incs) == 1


def test_the_nll_keeps_the_increment_and_the_current_depthu_loads_only():
    scheduler = _scheduler()
    nll = [em.source for em in _ops(scheduler._nll_emitted) if em.opType == "gr" and em.source.tensor == "A"]
    assert nll
    assert all(gr.mtIteration == 0 for gr in nll)
    body = [gr for gr in _aGrs(scheduler)]
    assert {gr.mtIteration for gr in body} == {0, 1}
    assert len(nll) < len(body)
    assert [em for em in _ops(scheduler._nll_emitted) if em.opType == "gr_inc" and em.source.tensor == "A"]


@pytest.mark.parametrize("window", range(2))
@pytest.mark.parametrize("half", range(2))
def test_next_depthu_offset_is_the_depthu_bytes_on_top_of_the_window_offset(window, half):
    depthUBytes = 2 * MMA_TILE_BYTES
    base = dtvLoadOffsets(window, MMA_TILE_BYTES, WAVEFRONT)[half]
    shifted = dtvLoadOffsets(window, MMA_TILE_BYTES, WAVEFRONT, extraBytes=depthUBytes)[half]
    assert shifted[0] % 4096 == 0 and 0 <= shifted[1] <= 4095
    assert sum(shifted) == sum(base) + depthUBytes


@pytest.mark.parametrize("extend, opcode", [(True, "s_add_u32"), (False, "s_sub_u32")])
def test_the_buffer_limit_moves_by_one_depthu_so_the_next_depthu_loads_stay_inside(extend, opcode):
    # The limit ends at the last tile row's current DepthU: loads one DepthU further are out of bounds and read 0.
    kernel = {"DepthU": 512, "MatrixInstK": 128}
    tileInfo = SimpleNamespace(mmaTileShape=[16, 128], bpe=1)
    text = str(shiftDtvRingSrdLimit(kernel, tileInfo, extend))
    assert opcode in text
    assert "SrdA+2" in text and str(4 * MMA_TILE_BYTES) in text


# ---- preloop ----

def test_preloop_loads_only_the_next_depthu_placements_and_pgr1_has_no_duplicates():
    scheduler = _scheduler(pgr=1)
    pre = [em.source for em in _ops(scheduler._preloop_emitted) if em.opType == "gr" and em.source.tensor == "A"]
    expected = [gr for gr in _aGrs(scheduler) if gr.mtIteration == 1]
    assert sorted(_cells(pre)) == sorted(_cells(expected))
    assert not [em for em in _ops(scheduler._preloop_emitted) if em.opType == "gr_inc" and em.source.tensor == "A"]


def _preloopOps(scheduler):
    return _ops(scheduler._preloop_emitted)


@pytest.mark.parametrize("pgr", [2, 3])
def test_deeper_prefetch_reissues_the_preloop_loads_after_the_last_other_load(pgr):
    scheduler = _scheduler(pgr=pgr)
    ops = _preloopOps(scheduler)
    isA = [em.opType == "gr" and em.source.tensor == "A" for em in ops]
    lastOther = max(i for i, em in enumerate(ops) if em.opType == "gr" and em.source.tensor != "A")
    firstSkipAfter = next(i for i, em in enumerate(ops) if i > lastOther and em.opType == "skip")
    reissued = [i for i in range(lastOther + 1, firstSkipAfter) if isA[i]]
    expected = [gr for gr in _aGrs(scheduler) if gr.mtIteration == 1]
    assert len(reissued) == len(expected)
    # Nothing but the loads sits between the last B or scale load and the skip that ends the batch.
    assert all(isA[i] for i in range(lastOther + 1, firstSkipAfter))
    assert sum(isA) == 2 * len(expected)
    assert sorted(_cells([ops[i].source for i in reissued])) == sorted(_cells(expected))


def test_pgr1_preloop_does_not_reissue_the_loads():
    scheduler = _scheduler(pgr=1)
    ops = _preloopOps(scheduler)
    expected = [gr for gr in _aGrs(scheduler) if gr.mtIteration == 1]
    assert sum(em.opType == "gr" and em.source.tensor == "A" for em in ops) == len(expected)


def _aOps(emitted, opType):
    return [em for em in _ops(emitted) if em.opType == opType and em.source.tensor == "A"]


@pytest.mark.parametrize("pgr, first", [(2, False), (3, False), (3, True)])
def test_the_ngll_keeps_the_ring_loads_of_both_depthus_and_the_increment(pgr, first):
    scheduler = LogicalScheduler(_config(pgr=pgr))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    ngll = scheduler.build_ngll(first=first)
    loads = [em.source for em in _aOps(ngll, "gr")]
    body = _aGrs(scheduler)
    assert sorted(_cells(loads)) == sorted(_cells(body))
    assert {gr.mtIteration for gr in loads} == {0, 1}
    assert len(_aOps(ngll, "gr_inc")) == 1


# ---- tail ----

def _flatMap(scheduler):
    return {group: None for group in scheduler._partitions[0][0].mfma.tileA.tileId_list}


def test_the_ring_tail_loads_the_late_tiles_of_the_first_window_into_tiles_of_its_own():
    scheduler = LogicalScheduler(_config(pgr=1))
    scheduler.build()
    # Window 0 of the tail follows the last main-loop read of its set too closely for the last four tiles.
    own = scheduler._tail_own_tile_ids()
    assert own == {(0, 3): 21, (0, 4): 22, (0, 5): 23, (0, 6): 24}
    assert scheduler._tailOwnTileCount() == 4
    assert scheduler._tail_window_tile_map("A", _flatMap(scheduler), 0) == {
        0: 0, 1: 1, 2: 2, 3: 21, 4: 22, 5: 23, 6: 24}


def test_the_tail_without_a_ring_takes_no_tiles_of_its_own_here():
    scheduler = LogicalScheduler(_config(pgr=1, dtvRing=0))
    scheduler.build()
    assert scheduler._tailOwnTileCount() == 0
    assert scheduler._tail_window_tile_map("A", _flatMap(scheduler), 0) == {tile: tile for tile in range(7)}


# ---- the ring checks reject a corrupted schedule ----

def _aGrLists(scheduler):
    return [grs for slot in scheduler._partitions[0] for grs in slot.grs_by_unroll.values()]


def test_ring_check_rejects_tiles_that_are_not_periodic_with_the_unroll_factor():
    scheduler = _scheduler()
    uf = scheduler.unroll_factor
    scheduler._dtv_operand_tiles[("A", uf, 0)] = dict(scheduler._dtv_operand_tiles[("A", 1, 0)])
    with pytest.raises(AssertionError, match="not periodic with the unroll factor"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_windows_in_the_ring_that_share_tiles():
    scheduler = _scheduler()
    uf = scheduler.unroll_factor
    # Windows 0 and 1 are in flight together; make them one set, keeping the assignment periodic.
    for depthU in (0, uf):
        scheduler._dtv_operand_tiles[("A", depthU, 1)] = dict(scheduler._dtv_operand_tiles[("A", depthU, 0)])
    with pytest.raises(AssertionError, match="share operand tiles"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_a_cell_that_is_not_loaded():
    scheduler = _scheduler()
    for grs in _aGrLists(scheduler):
        for gr in list(grs):
            if gr.tensor == "A":
                grs.remove(gr)
                break
        else:
            continue
        break
    with pytest.raises(AssertionError, match="does not load every tile of every window once"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_a_cell_that_is_loaded_twice():
    scheduler = _scheduler()
    for grs in _aGrLists(scheduler):
        loads = [gr for gr in grs if gr.tensor == "A"]
        if loads:
            grs.append(loads[0])
            break
    with pytest.raises(AssertionError, match="does not load every tile of every window once"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_mfmas_that_read_outside_their_windows_set():
    scheduler = _scheduler()
    slots = scheduler._partitions[0]
    slots[0].mfma.vgpr_tile_maps["A"][0] = dict(slots[1].mfma.vgpr_tile_maps["A"][0])
    with pytest.raises(AssertionError, match="outside its window's set"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_ring_check_rejects_a_load_that_overwrites_tiles_a_window_still_reads():
    scheduler = _scheduler()
    slots = scheduler._partitions[0]
    # A load of a later window, issued in slot 0, writing the tiles the MFMAs of window 0 read.
    later = next(gr for gr in slots[0].grs if gr.tensor == "A" and gr.mtIteration * len(slots) + gr.tiles.subIterK_start > 0)
    later.vgpr_tile_map[0] = dict(slots[0].mfma.vgpr_tile_maps["A"][0])
    with pytest.raises(AssertionError, match="overwrites tiles the MFMAs of window 0"):
        scheduler._check_dtv_loads_avoid_live_operands()


# ---- fallback order ----

class _Sched:
    def __init__(self, name):
        self.name = name


def _recorder(failing=()):
    calls = []

    def build(spare, ring):
        calls.append((spare, ring))
        if ring in failing:
            raise DtvReuseGapError("gap")
        return _Sched((spare, ring))
    return build, calls


def test_a_schedule_that_fits_is_returned_without_a_ring():
    build, calls = _recorder()
    assert buildWithRingOnOverflow(build, lambda s: True, range(2, 4)).name == (False, 0)
    assert calls == [(False, 0)]


def test_without_ring_sizes_the_plain_schedule_is_returned():
    build, calls = _recorder()
    assert buildWithRingOnOverflow(build, lambda s: False, ()).name == (False, 0)
    assert calls == [(False, 0)]


def test_an_overflow_tries_the_ring_sizes_from_the_smallest():
    build, calls = _recorder()
    assert buildWithRingOnOverflow(build, lambda s: False, range(2, 5)).name == (False, 2)
    assert calls == [(False, 0), (False, 2)]


def test_a_ring_reuse_gap_moves_to_the_next_size():
    build, calls = _recorder(failing=(2,))
    assert buildWithRingOnOverflow(build, lambda s: False, range(2, 5)).name == (False, 3)
    assert calls[-2:] == [(False, 2), (False, 3)]


def test_without_a_ring_that_builds_the_plain_schedule_is_returned():
    build, calls = _recorder(failing=(2, 3))
    assert buildWithRingOnOverflow(build, lambda s: False, range(2, 4)).name == (False, 0)


def test_a_second_reuse_gap_without_a_ring_propagates():
    def build(spare, ring):
        raise DtvReuseGapError("gap")
    with pytest.raises(DtvReuseGapError):
        buildWithRingOnOverflow(build, lambda s: False, range(2, 4))


def test_other_ring_failures_propagate():
    def build(spare, ring):
        if ring:
            raise ValueError("boom")
        return _Sched("plain")
    with pytest.raises(ValueError):
        buildWithRingOnOverflow(build, lambda s: False, range(2, 4))


# ---- configs without a ring ----

def _plainScheduler(pgr):
    scheduler = LogicalScheduler(_config(pgr=pgr, dtvRing=0, numMFMATilesM=2, numMFMATilesN=2, grB=_grans(2, 2)))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    return scheduler


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_a_plain_rotation_is_what_it_was_before_the_ring(pgr):
    scheduler = _plainScheduler(pgr)
    assert scheduler.unroll_factor == pgr + 1
    assert scheduler.config._num_operand_sets("A") == 2 * (pgr + 1)
    assert scheduler.tile_peaks["A"] == 4 * (pgr + 1)
    # Each window is loaded in its own slot, pgr DepthUs ahead.
    assert sorted((gr.mtIteration, gr.subIterK_slot, gr.tiles.subIterK_start) for gr in _aGrs(scheduler)) \
        == [(pgr, 0, 0), (pgr, 1, 1)]
    incs = [(k, em.source.tensor) for k, slot in enumerate(scheduler._emitted[0]) for em in slot
            if em.opType == "gr_inc"]
    assert sorted(tensor for _, tensor in incs).count("A") == 1
    assert dict((tensor, k) for k, tensor in incs)["A"] == 0
    # The preloop loads DepthUs 0 to pgr - 1 of both windows, once each.
    pre = [em.source for em in _ops(scheduler._preloop_emitted) if em.opType == "gr" and em.source.tensor == "A"]
    assert sorted(gr.mtIteration for gr in pre) == [mt for mt in range(pgr) for _ in range(2)]


def test_a_plain_tail_loads_into_the_tiles_of_the_main_loop():
    scheduler = _plainScheduler(1)
    assert scheduler._tailOwnTileCount() == 0
    assert scheduler._tail_window_tile_map("A", {group: None for group in range(2)}, 0) == {0: 0, 1: 1}
