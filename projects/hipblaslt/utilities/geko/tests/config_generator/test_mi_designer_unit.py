# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

from geko.config_generator import mi_designer as mid
from geko.schemas import GemmConfig, GemmType


def _config(streamk: bool = False) -> dict:
    gt = GemmType.from_tensile("N", "N", "H", "H", "S")
    return {
        "ARCH": "gfx950",
        "CUs": 256,
        "MI_FILTER": 1,
        "StreamK": streamk,
        "GemmProblem": GemmConfig(gt, [[16, 16, 1, 16]]),
    }


def test_calculate_granularities_and_mfma_parameters() -> None:
    out = mid.MIDesign.calculate_granularities(
        MT0=64,
        MT1=64,
        M=128,
        N=128,
        batch_count=1,
        CUs=64,
        LSU=1,
        GSU=1,
        wave=[2, 2],
    )
    assert out.NumTile0 == 2.0
    assert out.NumTile1 == 2.0

    mi = mid.MFMA(M=16, N=16, K=16, B=1, MIBlockM=1, waveTileM=2, waveTileN=2, waveM=2, waveN=2)
    params = mid.MIDesign.calculate_mfma_parameters(mi)
    assert params.MT0 > 0 and params.MT1 > 0


def test_generate_all_mfmas_uses_override(tmp_path: Path) -> None:
    cfg = _config()
    cfg["MFMA"] = [16, 16, 16, 1]
    d = mid.MIDesign(tmp_path, cfg)
    valid, sm, sn = d.generate_all_mfmas()
    assert sm == 16 and sn == 16
    assert len(valid) > 0


def test_sort_and_remove_gsu_duplicates_and_log_path(tmp_path: Path) -> None:
    d = mid.MIDesign(tmp_path, _config())
    entries = [
        mid.MFMACandidate(totalGranularity=0.8, TilesPerCU=2.2, mfma=mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2), NumTile0=0, NumTile1=0, Tile0Granularity=0, Tile1Granularity=0, TotalTiles=0, CUGranularity=0, waveGranularity=0, GSU=2, LSU=1, MT0=64, MT1=64, TT0=1, TT1=1, WG0=16, WG1=16, MIBlockM=1),
        mid.MFMACandidate(totalGranularity=0.9, TilesPerCU=2.2, mfma=mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2), NumTile0=0, NumTile1=0, Tile0Granularity=0, Tile1Granularity=0, TotalTiles=0, CUGranularity=0, waveGranularity=0, GSU=3, LSU=1, MT0=64, MT1=64, TT0=1, TT1=1, WG0=16, WG1=16, MIBlockM=1),
    ]
    sorted_entries = d._sort_mfmas(entries[:])
    assert len(sorted_entries) == 2
    dedup = d._remove_GSU_duplicates(sorted_entries)
    assert len(dedup) == 1
    p = d.get_mi_finder_log_name((16, 32, 1, 64))
    assert p.name.endswith("_M16_N32_B1_K64.log")


def test_to_group_dimension_and_generate_for_size_streamk(monkeypatch, tmp_path: Path) -> None:
    cfg = _config(streamk=True)
    d = mid.MIDesign(tmp_path, cfg)

    fake_mfma = [
        mid.MFMACandidate(totalGranularity=1.0, TilesPerCU=2.0, mfma=mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2), NumTile0=1, NumTile1=1, Tile0Granularity=1, Tile1Granularity=1, TotalTiles=1, CUGranularity=1, waveGranularity=1, GSU=1, LSU=1, MT0=64, MT1=64, TT0=1, TT1=1, WG0=16, WG1=16, MIBlockM=1),
        mid.MFMACandidate(totalGranularity=1.0, TilesPerCU=2.0, mfma=mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2), NumTile0=1, NumTile1=1, Tile0Granularity=1, Tile1Granularity=1, TotalTiles=1, CUGranularity=1, waveGranularity=1, GSU=4, LSU=1, MT0=64, MT1=64, TT0=1, TT1=1, WG0=16, WG1=16, MIBlockM=1),
    ]

    monkeypatch.setattr(d, "_find_mi_for_size", lambda *_a, **_k: (fake_mfma, 2.0))

    out = d.generate_for_size((16, 16, 1, 16))
    assert len(out) == 1
    assert "MatrixInstruction" in out[0]
    fp = out[0]["MatrixInstruction"]
    assert fp.name == "MatrixInstruction"
    assert fp.metadata["MT"] == (64, 64)


def test_find_mi_for_size_refine_filter_level2(monkeypatch, tmp_path: Path) -> None:
    cfg = _config(streamk=False)
    cfg["MI_FILTER"] = 2
    d = mid.MIDesign(tmp_path, cfg)

    # Force deterministic MT/WG properties for two candidate MIs so refine filtering runs.
    def _calc_mfma(MI, waveFrontSize=64):
        mi = MI
        if isinstance(mi, mid.MFMA):
          m_val = mi.M
        else:
          m_val = mi[0]
        if m_val == 16:
            return mid.MFMAParameters(MT0=64, MT1=64, TT0=2, TT1=2, WG0=8, WG1=8, MIBlockM=1)
        return mid.MFMAParameters(MT0=128, MT1=128, TT0=1, TT1=1, WG0=4, WG1=4, MIBlockM=1)

    monkeypatch.setattr(mid.MIDesign, "calculate_mfma_parameters", staticmethod(_calc_mfma))

    # Keep granularity formulas simple and drive a spread in rounds/granularity.
    def _calc_gran(
        MT0, MT1, M, N, batch_count, CUs, LSU, GSU, wave
    ):
        total_tiles = max(1, (M // max(MT0, 1)) * (N // max(MT1, 1)) * batch_count * GSU * LSU)
        tiles_per_cu = total_tiles / CUs
        gran = 1.0 if (MT0, MT1) == (64, 64) else 0.35
        return mid.GranularityMetrics(
            NumTile0=M / MT0,
            NumTile1=N / MT1,
            Tile0Granularity=1.0,
            Tile1Granularity=1.0,
            TotalTiles=total_tiles,
            TilesPerCU=tiles_per_cu,
            CUGranularity=min(1.0, tiles_per_cu),
            waveGranularity=1.0,
            totalGranularity=gran,
        )

    monkeypatch.setattr(mid.MIDesign, "calculate_granularities", staticmethod(_calc_gran))

    valid_mfmas = [
        mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2),
        mid.MFMA(32, 32, 16, 1, 1, 1, 1, 2, 2),
    ]

    mfma_list, max_tiles = d._find_mi_for_size(valid_mfmas, 16, 16, (512, 512, 1, 2048))
    assert max_tiles >= 0
    # Level-2 filter should still leave at least one candidate.
    assert len(mfma_list) >= 1


def test_local_split_changes_waves_not_workgroup_count() -> None:
    # 8x8 output tiles, batch 2 and two global splits launch 256 workgroups.
    def grid(lsu):
        return mid.MIDesign.calculate_granularities(32, 32, 256, 256, 2, 512, lsu, 2, (1, 1))

    single, local = grid(1), grid(4)
    assert single.TotalTiles == local.TotalTiles == 256
    assert single.CUGranularity == local.CUGranularity == 0.5
    assert (single.waveGranularity, local.waveGranularity) == (0.25, 1.0)


def test_balanced_split_does_not_evict_unsplit_tile(tmp_path: Path) -> None:
    # 192 unsplit tiles occupy 3/4 of the CUs. The alternative fills the
    # machine only with two splits (128x2) and requires a reduction.
    cfg = _config()
    cfg['MI_FILTER'] = 2
    design = mid.MIDesign(tmp_path, cfg)
    unsplit = mid.MFMA(16, 16, 16, 1, 1, 1, 2, 2, 2)
    split = mid.MFMA(16, 16, 16, 1, 1, 1, 3, 2, 2)
    found, _ = design._find_mi_for_size([unsplit, split], 16, 16, (256, 1536, 1, 512))
    assert {(unsplit, 1), (split, 2)} <= {(c.mfma, c.GSU) for c in found}


def test_clean_two_wave_tile_competes_without_relaxing_all_edges(tmp_path: Path) -> None:
    cfg = _config(streamk=True)
    cfg['MI_FILTER'] = 2
    design = mid.MIDesign(tmp_path, cfg)
    clean = mid.MFMA(16, 16, 16, 1, 1, 1, 5, 2, 1)  # 32 x 80
    edge = mid.MFMA(16, 16, 16, 1, 1, 1, 7, 2, 1)  # 32 x 112
    found, _ = design._find_mi_for_size([clean, edge], 16, 16, (4096, 160, 1, 512))
    assert [(c.mfma, c.LSU, c.GSU) for c in found] == [(clean, 1, 1)]


def test_proxy_pruning_preserves_real_split_options(tmp_path: Path) -> None:
    # A one-CU grid with a padded edge never reaches totalGranularity == 1.
    tile = mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2)
    for streamk, per_mi in ((True, False), (True, True), (False, False)):
        cfg = dict(_config(streamk), CUs=1, GSU_PER_MI=per_mi)
        design = mid.MIDesign(tmp_path, cfg)
        found, _ = design._find_mi_for_size([tile], 16, 16, (63, 64, 1, 2048))
        assert [c.GSU for c in found] == ([1] if streamk and not per_mi else list(range(1, 9)))


def test_streamk_ranks_by_unsplit_grid_without_rewriting_cost_metadata(tmp_path: Path) -> None:
    for mi_filter in (0, 1, 2):
        design = mid.MIDesign(tmp_path, dict(_config(True), MI_FILTER=mi_filter))
        # The 120-tile option can fill 240 slots only with a hypothetical split.
        # Both are admitted; the actual 210-tile grid should be presented first.
        design._valid_mfmas = [mid.MFMA(16, 16, 16, 1, 1, 1, n, 2, 2) for n in (5, 3)]
        groups = design.generate_for_size((960, 640, 1, 512))
        metadata = [g['MatrixInstruction'].metadata for g in groups]
        assert [(m['MT'], m['GSU']) for m in metadata] == [((32, 96), 1), ((32, 160), 2)]
        assert all('GlobalSplitU' not in g for g in groups)


def test_large_tile_does_not_set_round_budget_for_smaller_tiles(tmp_path: Path) -> None:
    design = mid.MIDesign(tmp_path, dict(_config(True), MI_FILTER=2))
    # The 320x320 grid takes three rounds. The other two need four and five.
    tiles = [mid.MFMA(16, 16, 16, 1, 1, m, n, 2, 2) for m, n in [(10, 10), (8, 8), (8, 7)]]
    found, _ = design._find_mi_for_size(tiles, 16, 16, (8192, 8192, 1, 256))
    assert {c.mfma for c in found} == set(tiles)


def test_local_reduction_does_not_evict_whole_tile_grid(tmp_path: Path) -> None:
    design = mid.MIDesign(tmp_path, dict(_config(True), MI_FILTER=2))
    split = mid.MFMA(16, 16, 16, 1, 1, 1, 6, 1, 1)  # 16x96 LSU=4, 256 WGs
    whole = mid.MFMA(16, 16, 16, 1, 1, 1, 2, 2, 2)  # 32x64 LSU=1, 192 WGs
    found, _ = design._find_mi_for_size([split, whole], 16, 16, (32, 12288, 1, 256))
    # The narrow-grid exception also admits the one-wave, LSU=1 variant.
    assert {(c.mfma, c.LSU) for c in found} == {(split, 1), (split, 4), (whole, 1)}


def test_narrow_admission_respects_tile_area_and_long_grid(tmp_path: Path) -> None:
    design = mid.MIDesign(tmp_path, dict(_config(True), MI_FILTER=2))
    # Both two-wave tiles give a whole round, but only one fits the narrow
    # area limit. The single-wave 16x16 tile has many rounds of work already.
    small = mid.MFMA(16, 16, 16, 1, 1, 1, 8, 2, 1)
    large = mid.MFMA(16, 16, 16, 1, 1, 1, 32, 2, 1)
    tiny = mid.MFMA(16, 16, 16, 1, 1, 1, 1, 1, 1)
    found, _ = design._find_mi_for_size([small, large, tiny], 16, 16, (32, 32768, 1, 256))
    assert (small, 1) in {(c.mfma, c.LSU) for c in found}
    assert all(c.mfma != large or c.LSU != 1 for c in found)
    assert all(c.mfma != tiny for c in found)


def test_narrow_admission_applies_at_f1_and_skips_redundant_one_wave_large_tile(tmp_path: Path) -> None:
    # On 96 CUs, 6144x64 has 96 tiles of 64x64. 4-wave 64x64 already exists, so
    # the 1-wave 64x64 tile (min(MT0,MT1) > 32) must not enter via narrow rescue,
    # while a narrow 2-wave 32x80 tile is admitted at both MI_FILTER=1 and 2.
    one_wave_64 = mid.MFMA(16, 16, 16, 1, 1, 4, 4, 1, 1)
    four_wave_64 = mid.MFMA(16, 16, 16, 1, 1, 2, 2, 2, 2)
    for mi_filter in (1, 2):
        design = mid.MIDesign(tmp_path, dict(_config(True), CUs=96, MI_FILTER=mi_filter))
        found, _ = design._find_mi_for_size([one_wave_64, four_wave_64], 16, 16, (6144, 64, 1, 512))
        assert {(c.mfma, c.LSU) for c in found} == {(four_wave_64, 1)}

        two_wave_32x80 = mid.MFMA(16, 16, 16, 1, 1, 1, 5, 2, 1)
        d256 = mid.MIDesign(tmp_path, dict(_config(True), CUs=256, MI_FILTER=mi_filter))
        found2, _ = d256._find_mi_for_size([two_wave_32x80], 16, 16, (4096, 160, 1, 512))
        assert [(c.mfma, c.LSU, c.GSU) for c in found2] == [(two_wave_32x80, 1, 1)]


def test_physical_score_avoids_dp_replica_flood_and_streamk_split_cliff() -> None:
    # DP: for the same tile at large K, GSU>=2 must not jump GSU=1.
    gsu1 = mid.MIDesign.physical_score(1024, 256, 1, 65536, 128, 128, cus=256, waves=4, lsu=1, gsu=1)
    gsu8 = mid.MIDesign.physical_score(1024, 256, 1, 65536, 128, 128, cus=256, waves=4, lsu=1, gsu=8)
    assert gsu1 < gsu8
    # LocalSplitU incurs a K-amortized reduction surcharge relative to LSU=1.
    lsu1 = mid.MIDesign.physical_score(1024, 1024, 1, 512, 64, 64, cus=256, waves=4, lsu=1, gsu=None)
    lsu4 = mid.MIDesign.physical_score(1024, 1024, 1, 512, 64, 64, cus=256, waves=4, lsu=4, gsu=None)
    assert lsu1 < lsu4
    # StreamK: continuous split avoids a sharp cliff around t=2/3.
    just_above = mid.MIDesign.physical_score(3048, 1696, 1, 10432, 192, 160, cus=256, waves=4, lsu=1, gsu=None)
    just_below = mid.MIDesign.physical_score(3048, 1696, 1, 10432, 192, 192, cus=256, waves=4, lsu=1, gsu=None)
    assert abs(just_above - just_below) < 0.25
    # Operand byte helper handles FP4 packing and MX block-scale overhead.
    assert mid.MIDesign.operand_bytes("B") == (2.0, 2.0)
    assert mid.MIDesign.operand_bytes("F4") == (0.5, 0.5)
    assert mid.MIDesign.operand_bytes("F4", (32, 32)) == (0.5 + 1.0 / 32.0, 0.5 + 1.0 / 32.0)


def test_dp_generate_for_size_ranks_unsplit_ahead_of_high_gsu_replicas(tmp_path: Path) -> None:
    design = mid.MIDesign(tmp_path, dict(_config(False), MI_FILTER=0))
    design._valid_mfmas = [mid.MFMA(16, 16, 16, 1, 1, 4, 4, 2, 2)]  # 128x128
    groups = design.generate_for_size((1024, 256, 1, 16384))
    gsus = [g["MatrixInstruction"].metadata["GSU"] for g in groups]
    assert gsus[0] == 1 and max(gsus) > 1


def test_batched_skinny_empty_pool_fallback_preserves_candidates(tmp_path: Path) -> None:
    # On 96 CUs at B=192, TilesPerCU hits 2.0 for low-wave tiles on (1, 16, 192, 31).
    # Empty-only fallback keeps edge-feasible GSU=1 rows instead of emitting zero groups.
    for streamk in (False, True):
        cfg = dict(_config(streamk), ARCH="gfx1250_96cu", CUs=96, MI_FILTER=2)
        design = mid.MIDesign(tmp_path, cfg)
        groups = design.generate_for_size((1, 16, 192, 31), wavefront_size=32)
        assert len(groups) > 0
        assert all(g["MatrixInstruction"].metadata["GSU"] == 1 for g in groups)
