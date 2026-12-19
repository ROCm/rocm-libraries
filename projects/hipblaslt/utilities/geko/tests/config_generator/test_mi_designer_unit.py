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


def test_physical_grid_and_f2_admission_guards(tmp_path: Path) -> None:
    # LSU adds intra-WG waves, not extra output workgroups.
    g1 = mid.MIDesign.calculate_granularities(32, 32, 256, 256, 2, 512, 1, 2, (1, 1))
    g4 = mid.MIDesign.calculate_granularities(32, 32, 256, 256, 2, 512, 4, 2, (1, 1))
    assert g1.TotalTiles == g4.TotalTiles == 256 and (g1.waveGranularity, g4.waveGranularity) == (0.25, 1.0)

    # Split GSU=2 must not evict unsplit GSU=1 via max_unsplit; giant 320x320 must not cap 256x256/256x224 rounds.
    dp = mid.MIDesign(tmp_path, dict(_config(False), MI_FILTER=2))
    unsplit, split = mid.MFMA(16, 16, 16, 1, 1, 1, 2, 2, 2), mid.MFMA(16, 16, 16, 1, 1, 1, 3, 2, 2)
    found, _ = dp._find_mi_for_size([unsplit, split], 16, 16, (256, 1536, 1, 512))
    assert {(unsplit, 1), (split, 2)} <= {(c.mfma, c.GSU) for c in found}

    sk = mid.MIDesign(tmp_path, dict(_config(True), MI_FILTER=2))
    tiles = [mid.MFMA(16, 16, 16, 1, 1, m, n, 2, 2) for m, n in ((10, 10), (8, 8), (8, 7))]
    assert {c.mfma for c in sk._find_mi_for_size(tiles, 16, 16, (8192, 8192, 1, 256))[0]} == set(tiles)

    # StreamK proxy-GSU early break must still preserve real splits in DP / GSU_PER_MI.
    tile = mid.MFMA(16, 16, 16, 1, 1, 1, 1, 2, 2)
    for streamk, per_mi in ((True, False), (True, True), (False, False)):
        d = mid.MIDesign(tmp_path, dict(_config(streamk), CUs=1, GSU_PER_MI=per_mi))
        assert [c.GSU for c in d._find_mi_for_size([tile], 16, 16, (63, 64, 1, 2048))[0]] == ([1] if streamk and not per_mi else list(range(1, 9)))


def test_narrow_admission_and_empty_pool_fallback(tmp_path: Path) -> None:
    # Narrow rescue admits 2-wave 32x128 at F1/F2, rejects oversized 32x512 & multi-round 1-wave 16x16, and blocks 1-wave 64x64 on 96 CUs.
    small, large, tiny = mid.MFMA(16, 16, 16, 1, 1, 1, 8, 2, 1), mid.MFMA(16, 16, 16, 1, 1, 1, 32, 2, 1), mid.MFMA(16, 16, 16, 1, 1, 1, 1, 1, 1)
    one_w, four_w = mid.MFMA(16, 16, 16, 1, 1, 4, 4, 1, 1), mid.MFMA(16, 16, 16, 1, 1, 2, 2, 2, 2)
    for f in (1, 2):
        d256 = mid.MIDesign(tmp_path, dict(_config(True), CUs=256, MI_FILTER=f))
        got = {(c.mfma, c.LSU) for c in d256._find_mi_for_size([small, large, tiny], 16, 16, (32, 32768, 1, 256))[0]}
        assert (small, 1) in got and (large, 1) not in got and all(m != tiny for m, _ in got)
        w2 = mid.MFMA(16, 16, 16, 1, 1, 1, 5, 2, 1)
        assert [(c.mfma, c.LSU) for c in d256._find_mi_for_size([w2], 16, 16, (4096, 160, 1, 512))[0]] == [(w2, 1)]
        d96 = mid.MIDesign(tmp_path, dict(_config(True), CUs=96, MI_FILTER=f))
        assert {(c.mfma, c.LSU) for c in d96._find_mi_for_size([one_w, four_w], 16, 16, (6144, 64, 1, 512))[0]} == {(four_w, 1)}
    # Empty-only fallback prevents zero-group collapse on batched skinnies (B=192 on 96 CUs).
    for streamk in (False, True):
        groups = mid.MIDesign(tmp_path, dict(_config(streamk), ARCH="gfx1250_96cu", CUs=96, MI_FILTER=2)).generate_for_size((1, 16, 192, 31), wavefront_size=32)
        assert groups and all(g["MatrixInstruction"].metadata["GSU"] == 1 for g in groups)


def test_physical_ranking_streamk_and_dp(tmp_path: Path) -> None:
    # StreamK ranks unsplit 32x96 ahead of proxy-GSU=2 32x160 across F0/F2 without rewriting GSU metadata.
    for f in (0, 2):
        d = mid.MIDesign(tmp_path, dict(_config(True), MI_FILTER=f))
        d._valid_mfmas = [mid.MFMA(16, 16, 16, 1, 1, 1, n, 2, 2) for n in (5, 3)]
        meta = [g["MatrixInstruction"].metadata for g in d.generate_for_size((960, 640, 1, 512))]
        assert [(m["MT"], m["GSU"]) for m in meta] == [((32, 96), 1), ((32, 160), 2)]
    # DP ranks GSU=1 ahead of high-GSU replicas at large K (prevents F0 replica flooding), and operand_bytes handles FP4+MX.
    dp = mid.MIDesign(tmp_path, dict(_config(False), MI_FILTER=0))
    dp._valid_mfmas = [mid.MFMA(16, 16, 16, 1, 1, 4, 4, 2, 2)]
    gsus = [g["MatrixInstruction"].metadata["GSU"] for g in dp.generate_for_size((1024, 256, 1, 16384))]
    assert gsus[0] == 1 and max(gsus) > 1
    assert mid.MIDesign.operand_bytes("F4", (32, 32)) == (0.5 + 1.0 / 32.0, 0.5 + 1.0 / 32.0)
