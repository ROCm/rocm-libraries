# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectToVgprA global-read emit and schedule tests.

The offset arithmetic is checked on the pure helpers and on the buffer_loads
emitDtvLoads builds; the scheduler tests check the shape of the M1 schedule
(no A local reads, A loads one DepthU ahead into four rotating operand sets,
one tagged A wait per slot) without a GPU.
"""

import re
from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile import LogicalScheduler as scheduler_module
from tensilelite.Components.Subtile.LogicalScheduler import (
    LogicalScheduler, ReadGranularity, SchedulerConfig, UnschedulableKernelError, WaitGRCounts,
)
from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
from tensilelite.Components.Subtile.SubtileDTVEmit import (
    DtvAOffsets, dtvLoadImmediates, dtvLoadsPerDepthU, dtvLoadsPerTile, emitDtvLoads, initDtvOffsets,
)

pytestmark = pytest.mark.unit

MMA_TILE_BYTES = 16 * 128
WAVEFRONT = 64


def test_fp8_tile_is_two_wave_loads():
    assert dtvLoadsPerTile(MMA_TILE_BYTES, WAVEFRONT) == 2


def test_load_immediates_step_by_half_tile_then_k_window():
    assert dtvLoadImmediates(0, MMA_TILE_BYTES, WAVEFRONT) == [0, 1024]
    assert dtvLoadImmediates(1, MMA_TILE_BYTES, WAVEFRONT) == [2048, 3072]


def test_load_immediate_beyond_the_encoding_is_refused():
    with pytest.raises(AssertionError, match="immediate"):
        dtvLoadImmediates(2, MMA_TILE_BYTES, WAVEFRONT)


class _Pool:
    def __init__(self, first):
        self.next = first

    def checkOut(self, size=1, **kwargs):
        reg = self.next
        self.next += size
        return reg

    def checkIn(self, reg):
        pass


def _init(numWavesM=2, numTiles=2):
    writer = SimpleNamespace(vgprPool=_Pool(40), sgprPool=_Pool(60))
    tileInfo = SimpleNamespace(mmaTileShape=[16, 128], localMMATileGrid=[numTiles, 2])
    regs = DtvAOffsets(voffsets=[10 + t for t in range(numTiles)])
    kernel = {"WavefrontSize": WAVEFRONT, "MIWaveGroup": [numWavesM, 1]}
    module = initDtvOffsets(writer, kernel, tileInfo, regs)
    return [str(inst) for inst in module.flatitems()]


def test_init_gives_every_tile_its_own_vgpr_offset():
    lines = _init()
    # Wave w owns row blocks [w * 2, w * 2 + 2): scale the wave position by the tile count.
    assert any("v_mul_lo_u32" in line and ", 2, " in line for line in lines)
    # One row step in an SGPR (16 rows of StrideA0I), then add tile, multiply, add lane.
    assert sum("s_mul_i32" in line and "StrideA0I" in line for line in lines) == 1
    for voffset in (10, 11):
        assert any(line.startswith("v_mul_lo_u32 v%u, s" % voffset) for line in lines)
        assert any(line.startswith("v_add_u32 v%u, vcc_lo, v%u" % (voffset, voffset))
                   for line in lines)


def test_init_masks_the_wave_id_so_the_wave_count_must_be_a_power_of_two():
    assert any("v_and_b32" in line and ", 0x1, " in line for line in _init(numWavesM=2))
    with pytest.raises(AssertionError, match="power-of-two"):
        _init(numWavesM=3)


def _tileInfo():
    return SimpleNamespace(mmaTileShape=[16, 128], bpe=1)


def _loads(tileId, subIterK):
    regs = DtvAOffsets(voffsets=[5, 6])
    dstTile = SimpleNamespace(regList=SimpleNamespace(indices=list(range(20, 28))))
    kernel = {"WavefrontSize": WAVEFRONT, "NonTemporalA": 0}
    module = emitDtvLoads(kernel, _tileInfo(), regs, tileId, subIterK, dstTile)
    return [str(inst) for inst in module.flatitems()]


_LOAD_RE = re.compile(
    r'buffer_load_dwordx4 v\[(\d+):(\d+)\], v(\d+), s\[sgprSrdA:sgprSrdA\+3\], (\S+) offen offset:(\d+)')


def test_first_tile_loads_fill_the_operand_registers(gfx950_rocisa):
    got = [_LOAD_RE.match(line).groups() for line in _loads(0, 0)]
    assert got == [("20", "23", "5", "0", "0"), ("24", "27", "5", "0", "1024")]


def test_later_tile_uses_its_own_voffset_and_the_k_window_immediate(gfx950_rocisa):
    # No soffset: the range check must see the tile step.
    got = [_LOAD_RE.match(line).groups() for line in _loads(1, 1)]
    assert got == [("20", "23", "6", "0", "2048"), ("24", "27", "6", "0", "3072")]


def test_operand_tile_must_match_the_load_count():
    regs = DtvAOffsets(voffsets=[5])
    smallTile = SimpleNamespace(regList=SimpleNamespace(indices=[20, 21, 22, 23]))
    with pytest.raises(AssertionError, match="load count"):
        emitDtvLoads({"WavefrontSize": WAVEFRONT}, _tileInfo(), regs, 0, 0, smallTile)


def _grans(mn, k):
    return ReadGranularity(mn=mn, k=k)


def _config(**overrides):
    params = dict(
        numMFMATilesM=2, numMFMATilesN=2, numSubIterK=2,
        lrA=_grans(1, 1), lrB=_grans(1, 1), grA=_grans(1, 1), grB=_grans(2, 2),
        lrSA=_grans(1, 1), lrSB=_grans(1, 1), grSA=_grans(1, 2), grSB=_grans(1, 2),
        pgr=1, dtvTensors=("A",))
    params.update(overrides)
    return SchedulerConfig(**params)


def _scheduler(pgr=1):
    scheduler = LogicalScheduler(_config(pgr=pgr))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    return scheduler


def _slots(scheduler):
    return scheduler._partitions[0]


def _ops(emitted):
    return [em for region in emitted for slot in region for em in slot]


def test_config_rejects_unsupported_shapes():
    with pytest.raises(AssertionError, match="pgr=1, 2 or 3 and plr=1"):
        _config(pgr=0)
    with pytest.raises(AssertionError, match="one MFMA tile and one K window"):
        _config(grA=_grans(2, 1))
    with pytest.raises(AssertionError, match="only supports A"):
        _config(dtvTensors=("B",))


def test_a_has_no_local_reads_anywhere():
    scheduler = _scheduler()
    assert "A" not in {lr.tensor for slot in _slots(scheduler) for lr in slot.lrs}
    regions = [_ops(scheduler._emitted), _ops(scheduler._nll_emitted),
               list(scheduler._preloop_emitted[0][0])]
    for ops in regions:
        assert not [em for em in ops if em.opType == "lr" and em.source.tensor == "A"]


def test_unroll_factor_and_operand_tile_peak():
    scheduler = _scheduler()
    # An A load is pgr DepthUs ahead and keeps pgr + 1 sets apart.
    assert scheduler.unroll_factor == 2
    maxGroups = 2
    numSets = 4
    assert scheduler.tile_peaks["A"] == numSets * maxGroups


def _tile_set(tileMaps):
    return {tid for tileMap in tileMaps for tid in tileMap.values()}


def test_loads_fill_the_set_the_next_depthu_reads():
    scheduler = _scheduler()
    slots = _slots(scheduler)
    for unrollIter in range(scheduler.unroll_factor):
        read = _tile_set(slot.mfma.vgpr_tile_maps["A"][unrollIter] for slot in slots)
        written = _tile_set(gr.vgpr_tile_map[unrollIter]
                            for slot in slots for gr in slot.grs if gr.tensor == "A")
        nextRead = _tile_set(slot.mfma.vgpr_tile_maps["A"][(unrollIter + 1) % 2] for slot in slots)
        assert not read & written
        assert written == nextRead


def test_a_loads_are_one_depthu_ahead_and_unaliased_with_the_current_set():
    scheduler = _scheduler()
    grs = [gr for slot in _slots(scheduler) for gr in slot.grs if gr.tensor == "A"]
    assert grs
    assert all(gr.mtIteration == 1 for gr in grs)


def test_pgr2_has_three_sets_and_three_loop_copies():
    scheduler = _scheduler(pgr=2)
    assert scheduler.unroll_factor == 3
    # Three sets of two K windows are live: the one being read and the two ahead.
    assert scheduler.tile_peaks["A"] == 3 * 2 * 2


def test_pgr2_loads_are_two_depthus_ahead_of_the_set_being_read():
    scheduler = _scheduler(pgr=2)
    slots = _slots(scheduler)
    grs = [gr for slot in slots for gr in slot.grs if gr.tensor == "A"]
    assert grs and all(gr.mtIteration == 2 for gr in grs)
    for unrollIter in range(scheduler.unroll_factor):
        read = _tile_set(slot.mfma.vgpr_tile_maps["A"][unrollIter] for slot in slots)
        written = _tile_set(gr.vgpr_tile_map[unrollIter] for slot in slots for gr in slot.grs if gr.tensor == "A")
        ahead = _tile_set(slot.mfma.vgpr_tile_maps["A"][(unrollIter + 2) % 3] for slot in slots)
        assert not read & written
        assert written == ahead


def test_pgr2_every_a_mfma_slot_has_one_tagged_wait():
    scheduler = _scheduler(pgr=2)
    for emitted in (scheduler._emitted, scheduler._nll_emitted):
        assert emitted[0]
        for slot in emitted[0]:
            waits = [em.source for em in slot if em.opType == "wait_gr" and em.source.dtvA]
            assert len(waits) == 1


def test_pgr2_live_operand_check_accepts_the_schedule():
    _scheduler(pgr=2)._check_dtv_loads_avoid_live_operands()


def test_pgr2_live_operand_check_rejects_a_set_shared_within_the_prefetch_distance():
    scheduler = _scheduler(pgr=2)
    scheduler._dtv_operand_tiles[("A", 2, 0)] = scheduler._dtv_operand_tiles[("A", 0, 0)]
    with pytest.raises(AssertionError, match="share operand tiles"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_pgr2_mfma_gap_check_rejects_a_load_too_close_to_the_last_read(monkeypatch):
    scheduler = _scheduler(pgr=2)
    scheduler._check_dtv_mfma_gap("A", _slots(scheduler))
    monkeypatch.setattr(scheduler_module, "DTV_MIN_MFMA_GAP", 1000)
    with pytest.raises(UnschedulableKernelError, match="MFMAs after its last read"):
        scheduler._check_dtv_mfma_gap("A", _slots(scheduler))


def _du_tiles(scheduler, mt):
    """The A operand tiles of DepthU mt, over its K windows."""
    return {tid for (tensor, depthU, _k), tiles in scheduler._dtv_operand_tiles.items()
            if tensor == "A" and depthU == mt for tid in tiles.values()}


def test_pgr3_has_four_loop_copies_and_eight_register_sets():
    scheduler = _scheduler(pgr=3)
    # The loads of DepthU i + 3 land while i is read, so four DepthUs of two K windows are live: an unroll
    # factor of four closes the period, and no more than the eight-copy limit is needed.
    assert scheduler.unroll_factor == 4
    assert scheduler.tile_peaks["A"] == 4 * 2 * 2
    assert scheduler.config._num_operand_sets("A") == 8


def test_pgr3_any_four_consecutive_depthus_use_disjoint_tiles():
    scheduler = _scheduler(pgr=3)
    uf = scheduler.unroll_factor
    for first in range(uf):
        tiles = [_du_tiles(scheduler, mt) for mt in range(first, first + 4)]
        assert all(tiles)
        assert len(set().union(*tiles)) == sum(len(t) for t in tiles)
    # The assignment repeats with the unroll factor, so the copies close into a loop.
    for mt in range(3):
        assert _du_tiles(scheduler, mt) == _du_tiles(scheduler, mt + uf)


def test_pgr3_loads_are_three_depthus_ahead_of_the_set_being_read():
    scheduler = _scheduler(pgr=3)
    slots = _slots(scheduler)
    uf = scheduler.unroll_factor
    grs = [gr for slot in slots for gr in slot.grs if gr.tensor == "A"]
    assert grs and all(gr.mtIteration == 3 for gr in grs)
    for unrollIter in range(uf):
        read = _tile_set(slot.mfma.vgpr_tile_maps["A"][unrollIter] for slot in slots)
        written = _tile_set(gr.vgpr_tile_map[unrollIter] for slot in slots for gr in slot.grs if gr.tensor == "A")
        ahead = _tile_set(slot.mfma.vgpr_tile_maps["A"][(unrollIter + 3) % uf] for slot in slots)
        assert not read & written
        assert written == ahead


def test_pgr3_preloop_loads_the_first_three_depthus_into_their_own_sets():
    scheduler = _scheduler(pgr=3)
    loads = [em for em in scheduler_preloop_of(scheduler) if em.opType == "gr" and em.source.tensor == "A"]
    # Two K windows of each of DepthUs 0, 1 and 2, in order; the loop's first copy loads DepthU 3.
    assert [em.source.mtIteration for em in loads] == [0, 0, 1, 1, 2, 2]
    preloopTiles = [_tile_set([em.source.vgpr_tile_map[0]]) for em in loads]
    assert [tiles <= _du_tiles(scheduler, mt) for tiles, mt in zip(preloopTiles, [0, 0, 1, 1, 2, 2])] == [True] * 6
    assert len(set().union(*preloopTiles)) == sum(len(t) for t in preloopTiles)
    first = _tile_set(gr.vgpr_tile_map[0] for slot in _slots(scheduler) for gr in slot.grs if gr.tensor == "A")
    assert first == _du_tiles(scheduler, 3)
    assert not first & set().union(*preloopTiles)


def test_pgr3_preloop_skips_enter_the_nll_the_ngll_and_the_first_ngll():
    skips = [em.source.target for em in scheduler_preloop_of(_scheduler(pgr=3)) if em.opType == "skip"]
    assert skips == ["NLL", "NGLL", "NGLLFirst"]


def test_pgr3_every_a_mfma_slot_has_one_tagged_wait():
    scheduler = _scheduler(pgr=3)
    for emitted in (scheduler._emitted, scheduler._nll_emitted):
        for slot in emitted[0]:
            assert len([em for em in slot if em.opType == "wait_gr" and em.source.dtvA]) == 1


def test_pgr3_live_operand_checks_accept_the_schedule():
    scheduler = _scheduler(pgr=3)
    scheduler._check_dtv_loads_avoid_live_operands()
    scheduler._check_dtv_mfma_gap("A", _slots(scheduler))


def test_pgr3_live_operand_check_rejects_a_set_shared_within_the_prefetch_distance():
    scheduler = _scheduler(pgr=3)
    scheduler._dtv_operand_tiles[("A", 3, 0)] = scheduler._dtv_operand_tiles[("A", 0, 0)]
    with pytest.raises(AssertionError, match="share operand tiles"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_pgr3_mfma_gap_check_rejects_a_load_too_close_to_the_last_read(monkeypatch):
    scheduler = _scheduler(pgr=3)
    monkeypatch.setattr(scheduler_module, "DTV_MIN_MFMA_GAP", 1000)
    with pytest.raises(UnschedulableKernelError, match="MFMAs after its last read"):
        scheduler._check_dtv_mfma_gap("A", _slots(scheduler))


def test_live_operand_check_accepts_the_schedule():
    _scheduler()._check_dtv_loads_avoid_live_operands()


def test_live_operand_check_rejects_a_set_shared_within_the_prefetch_distance():
    scheduler = _scheduler()
    scheduler._dtv_operand_tiles[("A", 1, 0)] = scheduler._dtv_operand_tiles[("A", 0, 0)]
    with pytest.raises(AssertionError, match="share operand tiles"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_live_operand_check_rejects_an_assignment_that_is_not_periodic():
    scheduler = _scheduler()
    scheduler._dtv_operand_tiles[("A", 2, 0)] = scheduler._dtv_operand_tiles[("A", 1, 0)]
    with pytest.raises(AssertionError, match="not periodic"):
        scheduler._check_dtv_loads_avoid_live_operands()


def test_mfma_gap_check_rejects_a_load_too_close_to_the_last_read(monkeypatch):
    scheduler = _scheduler()
    monkeypatch.setattr(scheduler_module, "DTV_MIN_MFMA_GAP", 1000)
    with pytest.raises(UnschedulableKernelError, match="MFMAs after its last read"):
        scheduler._check_dtv_mfma_gap("A", _slots(scheduler))


def test_one_tagged_a_wait_per_slot_and_it_starts_as_a_drain():
    scheduler = _scheduler()
    for emitted in (scheduler._emitted, scheduler._nll_emitted):
        for slot in emitted[0]:
            waits = [em.source for em in slot if em.opType == "wait_gr" and em.source.dtvA]
            assert len(waits) == 1
            # The count is set on the final stream, so until then it is a full drain no pass may adjust.
            assert waits[0].wait_gr_counts == WaitGRCounts()
            assert not waits[0].adjustVmcnt
            assert not waits[0].has_sync
    # Nothing but the tagged waits is a non-adjusting wait, and the tag survives the NLL copy.
    untagged = [em.source for em in _ops(scheduler._emitted)
                if em.opType == "wait_gr" and not em.source.adjustVmcnt and not em.source.dtvA]
    assert not untagged


def test_tagged_wait_emits_a_tagged_drain_and_survives_a_copy():
    import copy
    scheduler = _scheduler()
    source = next(em.source for em in _ops(scheduler._emitted)
                  if em.opType == "wait_gr" and em.source.dtvA)
    emitter = SimpleNamespace(config=SimpleNamespace(dtvTensors=("A",)),
                              kernel={"enableTDMA": False, "enableTDMB": False})
    (wait,) = InstructionEmitter.emit_wait_gr(emitter, source)
    assert wait.isDtvA and wait.vlcnt == 0 and not wait.adjustVmcnt
    copied = copy.deepcopy(wait)
    assert copied.isDtvA and copied.vlcnt == 0


def test_other_waits_still_count_b_and_scales():
    scheduler = _scheduler()
    counted = [em.source for em in _ops(scheduler._emitted)
               if em.opType == "wait_gr" and em.source.adjustVmcnt]
    assert counted


def test_preloop_loads_a_without_reading_it_back():
    kinds = [(em.opType, getattr(em.source, "tensor", None))
             for em in scheduler_preloop()]
    assert kinds.count(("gr", "A")) == 2
    assert ("lr", "A") not in kinds


def scheduler_preloop():
    return scheduler_preloop_of(_scheduler())


def scheduler_preloop_of(scheduler):
    return scheduler._preloop_emitted[0][0]


# ---- the tail loop ----

_NUM_K = 2
_A_GROUPS = 2


def _tailScheduler(pgr=1):
    scheduler = _scheduler(pgr)
    scheduler._kernel = {"MatrixInstK": 128, "enableTDMA": False, "enableTDMB": False,
                         "ProblemType": {"DataTypeA": SimpleNamespace(isBFloat16=lambda: False)}}
    scheduler.build_tailloop_pgr0()
    return scheduler


def _tailOps(scheduler):
    return [em for group in scheduler._tailloop_emitted[0] for em in group]


def _tailGrs(scheduler, tensor):
    return [em.source for em in _tailOps(scheduler) if em.opType == "gr" and em.source.tensor == tensor]


# The last window never holds valid K (a tail is whole 128-K windows below DepthU), so it is not loaded or run.
_TAIL_WINDOWS = _NUM_K - 1


def test_tail_reuses_the_main_a_tiles_instead_of_taking_its_own():
    scheduler = _tailScheduler()
    assert scheduler._flat_tail_peaks["A"] == 0
    # The other operands are read one window at a time and keep one set.
    assert scheduler._flat_tail_peaks["B"] == 2


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_tail_a_loads_cover_only_the_windows_that_can_hold_valid_k_in_main_tiles(pgr):
    scheduler = _tailScheduler(pgr)
    grs = _tailGrs(scheduler, "A")
    assert [gr.tiles.subIterK_start for gr in grs] == list(range(_TAIL_WINDOWS))
    for window, gr in enumerate(grs):
        (tileMap,) = gr.vgpr_tile_map
        assert tileMap == scheduler._dtv_operand_tiles[("A", 0, window)]
        assert set(tileMap.values()) < set(range(scheduler.tile_peaks["A"]))


def test_tail_a_loads_follow_the_other_loads_and_precede_the_drain():
    ops = _tailOps(_tailScheduler())
    kinds = [(em.opType, getattr(em.source, "tensor", None)) for em in ops]
    firstA = kinds.index(("gr", "A"))
    drain = kinds.index(("wait_gr", None))
    other = [i for i, kind in enumerate(kinds) if kind[0] == "gr" and kind[1] != "A"]
    assert other and max(other) < firstA
    assert [i for i, kind in enumerate(kinds) if kind == ("gr", "A")] == list(range(firstA, firstA + _TAIL_WINDOWS))
    assert firstA + _TAIL_WINDOWS <= drain
    # The drain is the plain vmcnt(0) the checks understand, not a tagged one.
    assert not ops[drain].source.dtvA


def test_tail_a_mfmas_read_the_loaded_windows_and_the_dead_last_window_is_not_run():
    scheduler = _tailScheduler()
    mfmas = [em.source for em in _tailOps(scheduler) if em.opType == "mfma"]
    assert [m.subIterK for m in mfmas] == list(range(_TAIL_WINDOWS))
    loaded = [gr.vgpr_tile_map[0] for gr in _tailGrs(scheduler, "A")]
    for mfma in mfmas:
        assert mfma.vgpr_tile_maps["A"] == [loaded[mfma.subIterK]]
    # With one window left to run, nothing is skipped after it: the early exit would always be taken.
    assert not [em for em in _tailOps(scheduler) if em.opType == "skip"]
    assert len([em for em in _tailOps(scheduler) if em.opType == "mask_k"]) == _TAIL_WINDOWS


def test_tail_has_no_a_local_read_and_no_a_k_mask():
    ops = _tailOps(_tailScheduler())
    assert not [em for em in ops if em.opType == "lr" and em.source.tensor == "A"]
    masks = [em.source for em in ops if em.opType == "mask_k"]
    assert masks
    assert all("A" not in mask.vgpr_tile_map for mask in masks)
    assert all("B" in mask.vgpr_tile_map for mask in masks)


def _tileInfos():
    info = SimpleNamespace(mmaTileRegCount=8)
    return info, info, info, info


def _registers(peaks):
    return sum(peaks[tensor] * 8 for tensor in ("A", "B", "SA", "SB"))


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_a_tail_capable_kernel_needs_the_registers_of_one_without(pgr):
    scheduler = _tailScheduler(pgr)
    main = _registers(scheduler.tile_peaks)
    tail = _registers(scheduler._flat_tail_peaks)
    mainA = scheduler.tile_peaks["A"] * 8
    # Eight registers per tile: the tail needs its B and scale tiles (2 + 2 + 2) * 8 = 48 beside the main A tiles.
    assert (main, mainA, tail) == ({1: 160, 2: 192, 3: 224}[pgr], {1: 64, 2: 96, 3: 128}[pgr], 48)
    withTail = scheduler.getNumVgpr(*_tileInfos())
    scheduler.config.hasTailLoop = False
    assert withTail == scheduler.getNumVgpr(*_tileInfos()) == main
    assert mainA + tail <= main


def _registers_of(tiles):
    return {reg for tile in tiles for reg in tile.regList.indices}


def test_tail_keeps_the_main_a_tiles_allocated(gfx950_rocisa):
    from rocisa.enum import RegisterType
    from rocisa.register import RegisterPool
    scheduler = _tailScheduler()
    writer = SimpleNamespace(vgprPool=RegisterPool(0, RegisterType.Vgpr, False))
    info = SimpleNamespace(mmaTileRegCount=8)
    scheduler.allocVgprTiles(writer, info, info, info, info)
    mainA = list(scheduler.vgprTilesA)
    scheduler._realloc_tail_tiles_flat(writer, scheduler._flat_tail_peaks)
    assert scheduler.vgprTilesA == mainA
    # No register is both a kept A tile and a reallocated B or scale tile.
    others = _registers_of(scheduler.vgprTilesB + scheduler.vgprTilesSA + scheduler.vgprTilesSB)
    assert not _registers_of(mainA) & others
