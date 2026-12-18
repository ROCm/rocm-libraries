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
    DtvReuseGapError, LogicalScheduler, ReadGranularity, SchedulerConfig, UnschedulableKernelError, WaitGRCounts,
)
from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
from tensilelite.Components.Subtile.Kernel import buildWithSpareSetOnReuseGap
from tensilelite.Components.Subtile.SubtileDTVEmit import (
    DtvAOffsets, allocDtvOffsetRegs, deallocDtvOffsetRegs, dtvLoadOffsets, dtvLoadsPerDepthU, dtvLoadsPerTile,
    dtvSoffsetBytes, emitDtvLoads, initDtvOffsets,
)

pytestmark = pytest.mark.unit

MMA_TILE_BYTES = 16 * 128
WAVEFRONT = 64


def test_fp8_tile_is_two_wave_loads():
    assert dtvLoadsPerTile(MMA_TILE_BYTES, WAVEFRONT) == 2


def test_load_offsets_step_by_half_tile_then_k_window():
    assert dtvLoadOffsets(0, MMA_TILE_BYTES, WAVEFRONT) == [(0, 0), (0, 1024)]
    assert dtvLoadOffsets(1, MMA_TILE_BYTES, WAVEFRONT) == [(0, 2048), (0, 3072)]


def test_load_offsets_beyond_the_immediate_move_the_multiple_of_4096_to_soffset():
    got = {window: dtvLoadOffsets(window, MMA_TILE_BYTES, WAVEFRONT) for window in range(2, 8)}
    assert got == {
        2: [(4096, 0), (4096, 1024)], 3: [(4096, 2048), (4096, 3072)],
        4: [(8192, 0), (8192, 1024)], 5: [(8192, 2048), (8192, 3072)],
        6: [(12288, 0), (12288, 1024)], 7: [(12288, 2048), (12288, 3072)]}


@pytest.mark.parametrize("window", range(8))
def test_load_offsets_recombine_to_the_byte_offset(window):
    for half, (soffset, offset12) in enumerate(dtvLoadOffsets(window, MMA_TILE_BYTES, WAVEFRONT)):
        assert soffset % 4096 == 0 and 0 <= offset12 <= 4095
        assert soffset + offset12 == window * MMA_TILE_BYTES + half * 1024


@pytest.mark.parametrize("numWindows, expected", [(2, []), (4, [4096]), (8, [4096, 8192, 12288])])
def test_soffset_values_per_depthu(numWindows, expected):
    assert dtvSoffsetBytes(numWindows, MMA_TILE_BYTES, WAVEFRONT) == expected


class _Pool:
    def __init__(self, first):
        self.next = first
        self.checkedIn = []

    def checkOut(self, size=1, **kwargs):
        reg = self.next
        self.next += size
        return reg

    def checkIn(self, reg):
        self.checkedIn.append(reg)


def _writer(modTile=None):
    states = SimpleNamespace(modTileGlobalReadDims=set(), regCaps={"MaxSgpr": 102},
                             kernel={"MIWaveGroup": [1, 1], "MIWaveTile": [1, 1]},
                             oddScaleScheme=(None, None))
    if modTile:
        waves, tiles = modTile
        states.oddScaleScheme = ("modtile", None)
        states.kernel = {"MIWaveGroup": [waves, 1], "MIWaveTile": [tiles, 1]}
    return SimpleNamespace(vgprPool=_Pool(40), sgprPool=_Pool(60), states=states, db={"AssertOnSgprOverflow": False})


def _init(numWavesM=2, numTiles=2, soffsets=None, writer=None, numWavesN=1):
    writer = writer or _writer()
    tileInfo = SimpleNamespace(mmaTileShape=[16, 128], localMMATileGrid=[numTiles, 2])
    regs = DtvAOffsets(voffsets=[10 + t for t in range(numTiles)], soffsets=soffsets or {})
    kernel = {"WavefrontSize": WAVEFRONT, "MIWaveGroup": [numWavesM, numWavesN]}
    module = initDtvOffsets(writer, kernel, tileInfo, regs)
    return [str(inst).strip() for inst in module.flatitems()]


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


def test_init_of_a_single_wave_along_m_has_no_wave_id_arithmetic():
    lines = _init(numWavesM=1, numTiles=3)
    assert not any("wave id" in line or "wave position" in line or "first tile row block" in line
                   for line in lines)
    # The row block of a tile is the tile itself, not a per-tile add of a wave row.
    assert not any("row block of tile" in line for line in lines)
    for voffset, tile in ((10, 0), (11, 1), (12, 2)):
        assert any(re.match(r"v_mul_lo_u32 v%u, s\d+, %u " % (voffset, tile), line) for line in lines)


def test_init_of_several_waves_keeps_the_wave_id_arithmetic():
    lines = _init(numWavesM=4)
    assert any(line.startswith("v_lshrrev_b32") for line in lines)
    assert any("v_and_b32" in line and ", 0x3, " in line for line in lines)


@pytest.mark.parametrize("numWavesM", [1, 2, 4])
@pytest.mark.parametrize("numWavesN", [2, 4])
def test_init_is_the_same_for_every_wave_count_along_n(numWavesM, numWavesN):
    # M waves are the fastest wave index, so the mask keeps the M position and waves along N load the same rows.
    assert _init(numWavesM=numWavesM, numWavesN=numWavesN) == _init(numWavesM=numWavesM)


def test_init_under_the_modtile_ownership_is_the_same_for_waves_along_n():
    withN = _init(numWavesM=2, numTiles=3, writer=_writer(modTile=(2, 3)), numWavesN=2)
    assert withN == _init(numWavesM=2, numTiles=3, writer=_writer(modTile=(2, 3)))


def test_init_sets_each_soffset_constant_once():
    lines = _init(soffsets={4096: 70, 8192: 71})
    movs = [line.split("//")[0].split() for line in lines if line.startswith("s_mov_b32")]
    assert movs == [["s_mov_b32", "s70,", "0x1000"], ["s_mov_b32", "s71,", "0x2000"]]
    assert not [line for line in _init() if line.startswith("s_mov_b32")]


def test_init_under_the_modtile_ownership_places_the_mod_tile_after_the_pair_parts():
    # 3 tiles on 2 waves: wave w owns tiles 2w, 2w + 1 and the mod tile at row block 2 * 2 + w.
    writer = _writer(modTile=(2, 3))
    lines = _init(numWavesM=2, numTiles=3, writer=writer)
    assert writer.states.modTileGlobalReadDims == {0}
    assert any(line.startswith("v_add_u32 v12, vcc_lo, 4, v") and "row block of the mod tile" in line
               for line in lines)
    # The pair part starts at w * (n - 1) = w * 2, and the mod tile row block is scaled in place.
    assert any(line.startswith("v_mul_lo_u32 v40, 2, v40") for line in lines)
    assert any(line.startswith("v_mul_lo_u32 v12, s60, v12") for line in lines)


def test_init_without_a_modtile_scheme_leaves_the_global_read_dims_alone():
    writer = _writer()
    _init(numWavesM=2, numTiles=3, writer=writer)
    assert writer.states.modTileGlobalReadDims == set()


def _allocWriter():
    writer = _writer()
    writer.stopOnOverflowedResources = lambda kernel: None
    writer._reportTmpSgprOverflow = lambda num, tag: None
    return writer


def _alloc(depthU, writer=None):
    writer = writer or _allocWriter()
    tileInfo = SimpleNamespace(mmaTileShape=[16, 128], bpe=1, localMMATileGrid=[2, 2])
    kernel = {"DepthU": depthU, "MatrixInstK": 128, "WavefrontSize": WAVEFRONT}
    return writer, allocDtvOffsetRegs(writer, kernel, tileInfo)


def test_alloc_takes_a_sgpr_per_distinct_soffset():
    _, regs = _alloc(256)
    assert regs.soffsets == {} and len(regs.voffsets) == 2
    _, regs = _alloc(512)
    assert list(regs.soffsets) == [4096]
    _, regs = _alloc(1024)
    assert list(regs.soffsets) == [4096, 8192, 12288]
    assert len(set(regs.soffsets.values())) == 3


def test_dealloc_checks_in_the_vgprs_and_the_soffset_sgprs():
    writer, regs = _alloc(1024)
    deallocDtvOffsetRegs(writer, regs)
    assert writer.vgprPool.checkedIn == regs.voffsets
    assert writer.sgprPool.checkedIn == list(regs.soffsets.values())


def test_soffset_sgpr_past_the_cap_is_reported_and_stops_the_kernel():
    writer = _allocWriter()
    writer.states.regCaps["MaxSgpr"] = 61
    reported, stopped = [], []
    writer._reportTmpSgprOverflow = lambda num, tag: reported.append(tag)
    writer.stopOnOverflowedResources = lambda kernel: stopped.append(kernel)
    _alloc(1024, writer)
    assert reported == ["allocDtvOffsetRegs_soffset8192", "allocDtvOffsetRegs_soffset12288"]
    assert len(stopped) == 2


def test_soffset_sgpr_overflow_raises_under_the_assert_debug_flag():
    writer = _allocWriter()
    writer.states.regCaps["MaxSgpr"] = 60
    writer.db = {"AssertOnSgprOverflow": True}
    with pytest.raises(RuntimeError, match="soffset SGPR overflow"):
        _alloc(512, writer)


def _tileInfo():
    return SimpleNamespace(mmaTileShape=[16, 128], bpe=1)


def _loads(tileId, subIterK, soffsets=None):
    regs = DtvAOffsets(voffsets=[5, 6], soffsets=soffsets or {})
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
    # The tile step stays in the vgpr offset; soffset is zero while the window fits the immediate.
    got = [_LOAD_RE.match(line).groups() for line in _loads(1, 1)]
    assert got == [("20", "23", "6", "0", "2048"), ("24", "27", "6", "0", "3072")]


def test_window_beyond_the_immediate_loads_through_its_soffset_sgpr(gfx950_rocisa):
    soffsets = {4096: 70, 8192: 71}
    got = [_LOAD_RE.match(line).groups() for line in _loads(1, 3, soffsets)]
    assert got == [("20", "23", "6", "s70", "2048"), ("24", "27", "6", "s70", "3072")]
    got = [_LOAD_RE.match(line).groups() for line in _loads(0, 4, soffsets)]
    assert got == [("20", "23", "5", "s71", "0"), ("24", "27", "5", "s71", "1024")]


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
    with pytest.raises(AssertionError, match="pgr=1, 2 or 3 and plr=1, 2 or 3"):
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


# ---- DepthU above 256: more K windows per DepthU, one operand set per window and prefetched DepthU ----

def _deepScheduler(pgr, numSubIterK):
    scheduler = LogicalScheduler(_config(
        pgr=pgr, numSubIterK=numSubIterK, grB=_grans(2, numSubIterK),
        grSA=_grans(1, numSubIterK), grSB=_grans(1, numSubIterK)))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    return scheduler


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("numSubIterK", [2, 4, 8])
def test_operand_sets_and_unroll_follow_the_k_windows(pgr, numSubIterK):
    scheduler = _deepScheduler(pgr, numSubIterK)
    numTilesM = 2
    assert scheduler.config._num_operand_sets("A") == (pgr + 1) * numSubIterK
    # The A tiles alone close the period: pgr + 1 DepthUs, however many windows each has.
    assert scheduler.unroll_factor == pgr + 1
    assert scheduler.tile_peaks["A"] == (pgr + 1) * numSubIterK * numTilesM


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("numSubIterK", [2, 4, 8])
def test_every_window_of_a_depthu_is_loaded_once_into_a_set_no_read_shares(pgr, numSubIterK):
    scheduler = _deepScheduler(pgr, numSubIterK)
    slots = _slots(scheduler)
    grs = [gr for slot in slots for gr in slot.grs if gr.tensor == "A"]
    cells = [(tile, window) for gr in grs
             for tile in range(gr.tiles.tileId_start, gr.tiles.tileId_end)
             for window in range(gr.tiles.subIterK_start, gr.tiles.subIterK_end)]
    assert sorted(cells) == [(tile, window) for tile in range(2) for window in range(numSubIterK)]
    for unrollIter in range(scheduler.unroll_factor):
        read = _tile_set(slot.mfma.vgpr_tile_maps["A"][unrollIter] for slot in slots)
        written = _tile_set(gr.vgpr_tile_map[unrollIter] for gr in grs)
        ahead = _tile_set(slot.mfma.vgpr_tile_maps["A"][(unrollIter + pgr) % scheduler.unroll_factor]
                          for slot in slots)
        assert len(read) == numSubIterK * 2
        assert not read & written
        assert written == ahead


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("numSubIterK", [4, 8])
def test_deeper_depthu_has_one_tagged_wait_per_a_mfma_slot_and_passes_the_live_operand_checks(pgr, numSubIterK):
    scheduler = _deepScheduler(pgr, numSubIterK)
    for emitted in (scheduler._emitted, scheduler._nll_emitted):
        for slot in emitted[0]:
            assert len([em for em in slot if em.opType == "wait_gr" and em.source.dtvA]) == 1
    scheduler._check_dtv_loads_avoid_live_operands()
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


@pytest.mark.parametrize("pgr", [1, 3])
@pytest.mark.parametrize("numSubIterK", [4, 8])
def test_deeper_depthu_tail_runs_every_window_but_the_last_in_the_main_tiles(pgr, numSubIterK):
    scheduler = _deepScheduler(pgr, numSubIterK)
    scheduler._kernel = {"MatrixInstK": 128, "enableTDMA": False, "enableTDMB": False,
                         "ProblemType": {"DataTypeA": SimpleNamespace(isBFloat16=lambda: False)}}
    scheduler.build_tailloop_pgr0()
    assert scheduler._flat_tail_peaks["A"] == 0
    grs = _tailGrs(scheduler, "A")
    assert [gr.tiles.subIterK_start for gr in grs] == list(range(numSubIterK - 1))
    mfmas = [em.source for em in _tailOps(scheduler) if em.opType == "mfma"]
    assert [m.subIterK for m in mfmas] == list(range(numSubIterK - 1))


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


# ---- tail windows whose main-loop set was read too recently get tiles of their own ----

def _owningWindows(numSubIterK, numTilesM, numTilesN, **overrides):
    scheduler = LogicalScheduler(_config(
        numSubIterK=numSubIterK, numMFMATilesM=numTilesM, numMFMATilesN=numTilesN, **overrides))
    return [w for w in range(numSubIterK - 1) if scheduler._tailWindowOwnsTiles(w)]


@pytest.mark.parametrize("numSubIterK, numTilesM, numTilesN, owning", [
    # The last body reads window w, then (numSubIterK - 1 - w) windows of M * N MFMAs: fewer than 4 means own tiles.
    (4, 1, 1, [0, 1, 2]),
    (8, 1, 1, [4, 5, 6]),
    (4, 1, 2, [2]),
    (4, 2, 1, [2]),
    (8, 1, 2, [6]),
    (4, 1, 3, [2]),
    (4, 3, 1, [2]),
    (2, 2, 2, []),
    (4, 2, 2, []),
    (4, 4, 1, []),
    (2, 1, 1, [0]),
    (2, 1, 3, [0]),
], ids=lambda value: str(value))
def test_tail_window_owns_tiles_when_fewer_than_the_guard_gap_of_mfmas_follow_its_last_read(
        numSubIterK, numTilesM, numTilesN, owning):
    assert _owningWindows(numSubIterK, numTilesM, numTilesN) == owning


def test_tail_window_decision_uses_the_guard_constant(monkeypatch):
    assert _owningWindows(4, 1, 2) == [2]
    monkeypatch.setattr(scheduler_module, "DTV_MIN_MFMA_GAP", 2)
    assert _owningWindows(4, 1, 2) == []


def test_a_tensor_that_is_not_direct_to_vgpr_never_owns_tail_tiles():
    assert _owningWindows(4, 1, 1, dtvTensors=()) == []


def _smallTailScheduler(pgr=1, numSubIterK=4, numTilesM=1, numTilesN=2, **overrides):
    scheduler = LogicalScheduler(_config(
        pgr=pgr, numSubIterK=numSubIterK, numMFMATilesM=numTilesM, numMFMATilesN=numTilesN,
        grB=_grans(2, numSubIterK), grSA=_grans(1, numSubIterK), grSB=_grans(1, numSubIterK), **overrides))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    scheduler._kernel = {"MatrixInstK": 128, "enableTDMA": False, "enableTDMB": False,
                         "ProblemType": {"DataTypeA": SimpleNamespace(isBFloat16=lambda: False)}}
    scheduler.build_tailloop_pgr0()
    return scheduler


def _reallocatedTail(scheduler):
    from rocisa.enum import RegisterType
    from rocisa.register import RegisterPool
    writer = SimpleNamespace(vgprPool=RegisterPool(0, RegisterType.Vgpr, False))
    scheduler.allocVgprTiles(writer, *_tileInfos())
    mainA = list(scheduler.vgprTilesA)
    mainB = list(scheduler.vgprTilesB)
    scheduler._realloc_tail_tiles_flat(writer, scheduler._flat_tail_peaks)
    return writer, mainA, mainB


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_own_tail_windows_load_and_run_in_tiles_no_main_body_reads(gfx950_rocisa, pgr):
    scheduler = _smallTailScheduler(pgr=pgr)
    mainTiles = scheduler.tile_peaks["A"]
    perSet = scheduler._dtvTilesPerSet["A"]
    owning = [w for w in range(3) if scheduler._tailWindowOwnsTiles(w)]
    assert owning == [2]
    loads = {gr.tiles.subIterK_start: gr.vgpr_tile_map[0] for gr in _tailGrs(scheduler, "A")}
    mfmas = {em.source.subIterK: em.source.vgpr_tile_maps["A"][0]
             for em in _tailOps(scheduler) if em.opType == "mfma"}
    assert loads == mfmas
    for window, tileMap in loads.items():
        main = scheduler._dtv_operand_tiles[("A", 0, window)]
        if window in owning:
            assert set(tileMap.values()) == set(range(mainTiles, mainTiles + perSet))
            continue
        assert tileMap == main

    _writer, mainA, _mainB = _reallocatedTail(scheduler)
    assert len(scheduler.vgprTilesA) == mainTiles + len(owning) * perSet
    assert scheduler.vgprTilesA[:mainTiles] == mainA
    ownRegisters = _registers_of(scheduler.vgprTilesA[mainTiles:])
    assert ownRegisters and not ownRegisters & _registers_of(mainA)


def test_own_tail_tiles_are_taken_before_the_main_b_and_scale_tiles_are_freed(gfx950_rocisa):
    # A register the main loop's B or scale tiles free is read by the last MFMAs: reusing it breaks the gap.
    scheduler = _smallTailScheduler()
    _writer, mainA, mainB = _reallocatedTail(scheduler)
    own = _registers_of(scheduler.vgprTilesA[len(mainA):])
    assert not own & _registers_of(mainB)


def test_a_window_with_enough_mfmas_behind_it_keeps_the_main_tiles(gfx950_rocisa):
    scheduler = _smallTailScheduler(numTilesM=2, numTilesN=2)
    assert not any(scheduler._tailWindowOwnsTiles(w) for w in range(3))
    _writer, mainA, _mainB = _reallocatedTail(scheduler)
    assert scheduler.vgprTilesA == mainA


def test_own_tail_tiles_count_in_the_register_budget():
    scheduler = _smallTailScheduler(numTilesM=1, numTilesN=1)
    own = scheduler._tailOwnTileCount()
    assert own == 3 * scheduler._dtvTilesPerSet["A"] == 3
    main = _registers(scheduler.tile_peaks)
    # The own tiles are taken while the main loop's tiles are still held.
    assert scheduler.getNumVgpr(*_tileInfos()) == main + own * 8
    scheduler.config.hasTailLoop = False
    assert scheduler.getNumVgpr(*_tileInfos()) == main
    assert scheduler._tailOwnTileCount() == 0


def test_own_tail_tiles_are_freed_with_the_rest(gfx950_rocisa):
    scheduler = _smallTailScheduler()
    writer, _mainA, _mainB = _reallocatedTail(scheduler)
    before = writer.vgprPool.size()
    scheduler.deallocVgprTiles(writer)
    assert scheduler.vgprTilesA == []
    assert writer.vgprPool.size() == before
    assert writer.vgprPool.available() == writer.vgprPool.size()


# ---- PrefetchLocalRead 2 and 3: A has no local reads, so the lookahead only deepens B and the scales ----

def _plrScheduler(plr, pgr=1, numSubIterK=4):
    scheduler = LogicalScheduler(_config(
        plr=plr, pgr=pgr, numSubIterK=numSubIterK, grB=_grans(2, numSubIterK),
        grSA=_grans(1, numSubIterK), grSB=_grans(1, numSubIterK)))
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    return scheduler


@pytest.mark.parametrize("plr", [2, 3])
def test_a_operand_sets_do_not_depend_on_the_local_read_lookahead(plr):
    deep, shallow = _plrScheduler(plr), _plrScheduler(1)
    assert deep.config._num_operand_sets("A") == shallow.config._num_operand_sets("A") == 8
    assert deep.tile_peaks["A"] == shallow.tile_peaks["A"]
    assert deep.config.lrLookaheadFor("B") == plr
    assert deep.tile_peaks["B"] > shallow.tile_peaks["B"]


@pytest.mark.parametrize("plr", [2, 3])
def test_deeper_local_read_has_no_a_local_read_and_counts_only_the_other_operands(plr):
    scheduler = _plrScheduler(plr)
    for emitted in (scheduler._emitted, scheduler._nll_emitted):
        ops = [em for slot in emitted[0] for em in slot]
        assert not [em for em in ops if em.opType == "lr" and em.source.tensor == "A"]
        assert {em.source.tensor for em in ops if em.opType == "lr"} == {"B", "SA", "SB"}
        # The MFMA waits are counted: the reads they cover were issued well before them.
        assert [em for em in ops if em.opType == "wait_lr" and em.source.counted]
        assert [em for em in ops if em.opType == "wait_gr" and em.source.dtvA]


@pytest.mark.parametrize("pgr, plr, numSubIterK, unroll", [(1, 2, 4, 6), (1, 2, 2, 6), (1, 3, 4, 2), (2, 2, 4, 3), (3, 3, 4, 4)])
def test_unroll_closes_over_the_a_sets_and_the_deeper_b_sets(pgr, plr, numSubIterK, unroll):
    # A repeats every pgr + 1 DepthUs, B and the scales every plr + 1 sets over numSubIterK chunks: the unroll is their lcm.
    assert _plrScheduler(plr, pgr=pgr, numSubIterK=numSubIterK).unroll_factor == unroll


@pytest.mark.parametrize("pgr, plr, numSubIterK", [(3, 2, 4), (3, 2, 2), (3, 3, 4)])
def test_a_b_ring_that_would_need_too_many_copies_is_rounded_up_to_close_with_a(pgr, plr, numSubIterK):
    # 3 sets over 4 chunks repeat every 3 DepthUs, so beside A's 4 they need 12 copies: a fourth set closes at 4.
    scheduler = _plrScheduler(plr, pgr=pgr, numSubIterK=numSubIterK)
    assert scheduler.unroll_factor == pgr + 1
    assert scheduler.tile_peaks["B"] == 4 * 2


def test_the_rounded_ring_is_only_used_when_the_plain_one_exceeds_the_limit():
    plain = _plrScheduler(2, pgr=1, numSubIterK=4)
    assert plain.unroll_factor == 6 and plain.tile_peaks["B"] == 3 * 2


def test_a_lookahead_that_needs_more_than_the_unroll_limit_is_an_unschedulable_kernel(monkeypatch):
    monkeypatch.setattr(scheduler_module, "MAX_UNROLL", 3)
    with pytest.raises(UnschedulableKernelError, match="main loop needs"):
        _plrScheduler(1, pgr=3, numSubIterK=4)


# ---- The spare A set: one more DepthU of A registers for tiles whose DepthU holds too few MFMAs for the reuse gap ----

def _oneTileConfig(**overrides):
    # MIWaveTile 1x1: a DepthU of two K windows holds two MFMAs, so a load a DepthU after the last read is 2 MFMAs behind it.
    return _config(numMFMATilesM=1, numMFMATilesN=1, grB=_grans(1, 2), **overrides)


def _build(config):
    scheduler = LogicalScheduler(config)
    scheduler.build()
    scheduler.build_preloop()
    scheduler.build_nll()
    return scheduler


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("numSubIterK", [2, 4, 8])
def test_spare_set_adds_one_depthu_of_a_sets(pgr, numSubIterK):
    plain = _config(pgr=pgr, numSubIterK=numSubIterK)
    spare = _config(pgr=pgr, numSubIterK=numSubIterK, dtvSpareSet=True)
    assert plain._num_operand_sets("A") == (pgr + 1) * numSubIterK
    assert spare._num_operand_sets("A") == (pgr + 2) * numSubIterK
    assert spare._num_operand_sets("B") == plain._num_operand_sets("B")


def test_spare_set_needs_a_direct_to_vgpr_tensor():
    with pytest.raises(AssertionError, match="dtvSpareSet requires"):
        _config(dtvTensors=(), dtvSpareSet=True)


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_spare_set_makes_a_repeat_every_pgr_plus_two_depthus(pgr):
    scheduler = _build(_oneTileConfig(pgr=pgr, dtvSpareSet=True))
    assert scheduler.unroll_factor == pgr + 2 and scheduler.tile_peaks["A"] == (pgr + 2) * 2


@pytest.mark.parametrize("pgr, plr, unroll", [(1, 1, 3), (1, 2, 3), (2, 2, 4), (3, 1, 5), (3, 2, 5)])
def test_spare_unroll_stays_within_the_loop_copy_limit(pgr, plr, unroll):
    # A rotates over pgr + 2 DepthUs; a 3-set ring beside it (2 chunks per DepthU) would need 3 * (pgr + 2) copies,
    # so the ring is rounded up to the next size that divides them.
    scheduler = _build(_oneTileConfig(pgr=pgr, plr=plr, dtvSpareSet=True))
    assert scheduler.unroll_factor == unroll <= scheduler_module.MAX_UNROLL


def test_spare_ring_rounding_takes_the_next_divisor_of_the_a_period():
    # B's 3 sets over 2 chunks do not divide the 10 chunks of A's 5 DepthUs; 4 does not either, 5 does.
    scheduler = _build(_oneTileConfig(pgr=3, plr=2, dtvSpareSet=True))
    assert scheduler.tile_peaks["B"] == 5


def test_spare_set_does_not_change_the_rounding_of_a_kernel_without_it():
    scheduler = _plrScheduler(2, pgr=3, numSubIterK=4)
    assert scheduler.unroll_factor == 4 and scheduler.tile_peaks["B"] == 4 * 2


def test_a_depthu_with_two_mfmas_raises_the_reuse_gap_error_without_the_spare_set():
    with pytest.raises(DtvReuseGapError, match="only 2 MFMAs after its last read, below 4"):
        _build(_oneTileConfig())


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_spare_set_passes_the_reuse_gap_check_and_the_live_operand_check(pgr):
    scheduler = _build(_oneTileConfig(pgr=pgr, dtvSpareSet=True))
    scheduler._check_dtv_loads_avoid_live_operands()
    scheduler._check_dtv_mfma_gap("A", _slots(scheduler))


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_a_load_counts_as_issued_after_the_first_mfma_of_its_slot(pgr):
    # MIWaveTile 1x2: 4 MFMAs per DepthU, but the loads of a slot sit between its two MFMAs: 3 MFMAs behind the last read.
    with pytest.raises(DtvReuseGapError, match="only 3 MFMAs"):
        _build(_config(numMFMATilesM=1, numMFMATilesN=2, pgr=pgr))
    _build(_config(numMFMATilesM=1, numMFMATilesN=2, pgr=pgr, dtvSpareSet=True))


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_a_big_tile_never_needs_the_spare_set(pgr):
    _build(_config(pgr=pgr))


def test_other_unschedulable_kernels_are_not_reuse_gap_errors(monkeypatch):
    monkeypatch.setattr(scheduler_module, "MAX_UNROLL", 4)
    with pytest.raises(UnschedulableKernelError, match="main loop needs 5 copies") as info:
        _build(_oneTileConfig(pgr=3, dtvSpareSet=True))
    assert not isinstance(info.value, DtvReuseGapError)


def test_spare_set_is_built_when_the_plain_rotation_leaves_a_reuse_gap():
    calls = []

    def build(dtvSpareSet):
        calls.append(dtvSpareSet)
        if not dtvSpareSet:
            raise DtvReuseGapError("gap")
        return "schedule"

    assert buildWithSpareSetOnReuseGap(build) == "schedule"
    assert calls == [False, True]


def test_plain_rotation_is_built_once_when_it_has_no_reuse_gap():
    calls = []
    assert buildWithSpareSetOnReuseGap(lambda dtvSpareSet: calls.append(dtvSpareSet) or "schedule") == "schedule"
    assert calls == [False]


def test_other_failures_do_not_retry_with_the_spare_set():
    calls = []

    def build(dtvSpareSet):
        calls.append(dtvSpareSet)
        raise UnschedulableKernelError("main loop needs 30 copies")

    with pytest.raises(UnschedulableKernelError, match="30 copies"):
        buildWithSpareSetOnReuseGap(build)
    assert calls == [False]


def test_a_reuse_gap_with_the_spare_set_propagates():
    calls = []

    def build(dtvSpareSet):
        calls.append(dtvSpareSet)
        raise DtvReuseGapError("gap")

    with pytest.raises(DtvReuseGapError):
        buildWithSpareSetOnReuseGap(build)
    assert calls == [False, True]
