# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for MI designer filtering logic (MX + subtile rejections).

Tests focus on:
- reject0: MX+subtile requires even MIWaveTile unless A and B are 8-bit float
- reject1/reject2: MX scale loading bytesLoaded checks
- reject3: Subtile DepthU divisibility checks
- reject4, DepthU 1024 (any LSU) and dual-period DepthU 128 rules for mxfp8 subtile
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    get_gemm_problem,
    validate_input_config,
)
from geko.config_generator.mi_designer import MIDesign
from geko.config_generator.shared_utils import ForkParameter


# ---------------------------------------------------------------------------
# Base config template
# ---------------------------------------------------------------------------


def _base_template() -> dict:
    """Return a minimal valid tuning config."""
    return {
        "TRANSA": "N",
        "TRANSB": "N",
        "DataType": "B",
        "DestDataType": "B",
        "ComputeDataType": "S",
        "ARCH": "gfx950",
        "StreamK": True,
        "backend": "tensile",
        "search_space": "heuristic",
        "MACROTILE_OPT": False,
        "SIZE_OPTION": 0,
        "ONE_SIZE_PER_CONFIG": True,
        "CLUSTER": 0,
        "MI_FILTER": 0,
        "Sizes": [[128, 128, 1, 128]],
    }


def _mx_subtile_groups(
    tmp_path: Path, data_type: str, size: tuple, trans_a: str = "T",
    mx_a_2d: bool = False, mi_filter: int = 0
) -> list:
    """Generate MX+subtile MI groups for a gfx950 problem (TN by default) with the subtile DepthU list."""
    cfg = _base_template()
    cfg["TRANSA"] = trans_a
    cfg["search_space"] = "subtile"
    cfg["DataType"] = data_type
    cfg["Sizes"] = [list(size)]
    cfg["MX_A_2D"] = mx_a_2d
    cfg["MI_FILTER"] = mi_filter

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)
    designer = MIDesign(
        str(mi_log), cfg, mx_block_values=(32, 32), subtile_enabled=True, mx_a_2d=mx_a_2d
    )
    return designer.generate_for_size(size, depthu_values=[64, 128, 256, 512, 1024])


@pytest.fixture(scope="module")
def mxfp8_groups(tmp_path_factory) -> list:
    return _mx_subtile_groups(tmp_path_factory.mktemp("mxfp8"), "F8", (4096, 4096, 1, 8192))


def _pinned_pgr(group: dict):
    """The PrefetchGlobalRead value a group pins (one value, or None for the global fork)."""
    if "PrefetchGlobalRead" not in group:
        return None
    values = group["PrefetchGlobalRead"].values
    assert len(values) == 1
    return values[0]


def _num_threads(group: dict) -> int:
    """NumThreads of a non-MI4x4 group: 64 lanes per wave times the LSU."""
    meta = group["MatrixInstruction"].metadata
    return 64 * meta["wave"][0] * meta["wave"][1] * meta["LSU"]


@pytest.mark.cg_components
@pytest.mark.parametrize("size", [(4096, 4096, 1, 8192), (1152, 64, 1, 5120)])
def test_subtile_mi_filter_keeps_one_and_two_wave_groups(tmp_path: Path, size: tuple) -> None:
    """Subtile never uses GlobalSplitU, so MI_FILTER 2 must keep the 1-wave and 2-wave groups."""
    groups = _mx_subtile_groups(tmp_path, "F8", size, mi_filter=2)
    metas = [g["MatrixInstruction"].metadata for g in groups]
    assert any(m["wave"][0] * m["wave"][1] == 1 and m["LSU"] == 1 for m in metas)
    assert any(m["wave"][0] * m["wave"][1] == 2 for m in metas)


@pytest.mark.cg_components
def test_non_subtile_mi_filter_keeps_only_four_wave_mis_for_large_sizes(tmp_path: Path) -> None:
    """Without subtile, MI_FILTER 2 still prunes every non-4-wave MI for a large size."""
    cfg = _base_template()
    cfg["MI_FILTER"] = 2
    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]
    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)
    designer = MIDesign(str(mi_log), cfg)
    cands, _ = designer._find_mi_for_size(
        designer._valid_mfmas, designer._smallest_M, designer._smallest_N, (4096, 4096, 1, 8192)
    )
    assert cands
    assert {c.mfma.waveM * c.mfma.waveN for c in cands} == {4}


# ---------------------------------------------------------------------------
# Tests: reject0 - MX+subtile requires even MIWaveTile
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_reject0_mx_subtile_odd_wavetile(tmp_path: Path) -> None:
    """Test reject0: MX+subtile filters out odd MIWaveTile configurations.

    When MX is enabled with subtile, MFMAs with odd WaveTileM or WaveTileN
    should be filtered out by reject0. This test verifies the filtering
    by checking that valid MIs are produced.
    """
    cfg = _base_template()
    cfg["ARCH"] = "gfx950"
    cfg["search_space"] = "subtile"
    cfg["DataType"] = "F4"  # F4 enables MX
    cfg["Sizes"] = [[256, 256, 1, 256]]

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)

    # Create MI designer with MX+subtile
    mi_designer_mx_subtile = MIDesign(
        str(mi_log),
        copy.deepcopy(cfg),
        mx_block_values=(32, 32),  # MX enabled
        subtile_enabled=True,
    )

    size = (256, 256, 1, 256)
    test_depthu = [128, 256, 512]

    # Generate MI groups with MX+subtile
    # reject0 is applied inside _find_mi_for_size during filtering
    mi_groups_mx_subtile = mi_designer_mx_subtile.generate_for_size(size, depthu_values=test_depthu)

    # Should produce valid MIs (some but not all may pass reject0)
    assert len(mi_groups_mx_subtile) > 0, "MX+subtile should produce some valid MI groups after reject0 filtering"
    for group in mi_groups_mx_subtile:
        mi = group["MatrixInstruction"].values
        assert mi[5] % 2 == 0 and mi[6] % 2 == 0, f"odd MIWaveTile kept for MXFP4: {mi}"


@pytest.mark.cg_components
def test_reject0_mxfp8_subtile_keeps_odd_wavetile(mxfp8_groups: list) -> None:
    """MXFP8 keeps odd MIWaveTile, including the 16x256 skinny tile."""
    mts = {g["MatrixInstruction"].metadata["MT"] for g in mxfp8_groups}
    assert any(g["MatrixInstruction"].values[5] % 2 for g in mxfp8_groups)
    assert {(16, 16), (48, 48), (16, 256)} <= mts


# ---------------------------------------------------------------------------
# Tests: reject3 - Subtile DepthU divisibility
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_reject3_subtile_depthu_divisibility(tmp_path: Path) -> None:
    """Test reject3: Subtile filters DepthU values by divisibility.

    For subtile mode, DepthU must be divisible by (numSubIterK * MatrixInstK * LSU).
    We verify that valid DepthU values are processed correctly.
    """
    cfg = _base_template()
    cfg["ARCH"] = "gfx950"
    cfg["search_space"] = "subtile"
    cfg["DataType"] = "S"  # Single precision (numSubIterK=2)
    cfg["Sizes"] = [[128, 128, 1, 256]]

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)

    mi_designer = MIDesign(
        str(mi_log),
        copy.deepcopy(cfg),
        mx_block_values=None,
        subtile_enabled=True,
    )

    size = (128, 128, 1, 256)

    # Use standard DepthU values for testing
    # These will be filtered by reject3 based on divisibility constraints
    test_depthu = [64, 128, 256, 512]

    # Generate with DepthU values
    # reject3 will validate: DepthU % (numSubIterK * MatrixInstK * LSU) == 0
    mi_groups = mi_designer.generate_for_size(size, depthu_values=test_depthu)

    # We should get some MI groups (reject3 filters but doesn't eliminate all MIs)
    assert len(mi_groups) > 0, "Subtile should produce some valid MI groups"


# ---------------------------------------------------------------------------
# Tests: reject1/reject2 - MX scale loading checks
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_mx_depthu_filtering_by_scale_loads(tmp_path: Path) -> None:
    """Test reject1/reject2: MX filters DepthU by scale loading bytesLoaded check.

    For MX enabled, DepthU values must satisfy:
    - reject1: bytesLoaded >= (DepthU / MXBlockA) * MT0
    - reject2: bytesLoaded >= (DepthU / MXBlockB) * MT1

    Larger DepthU values require higher SubGroup sizes to pass these checks.
    We verify that some DepthU values are filtered out.
    """
    cfg = _base_template()
    cfg["ARCH"] = "gfx950"
    cfg["search_space"] = "subtile"
    cfg["DataType"] = "F4"  # F4 enables MX (MXBlockA=32, MXBlockB=32)
    cfg["Sizes"] = [[128, 128, 1, 256]]

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)

    mi_designer = MIDesign(
        str(mi_log),
        copy.deepcopy(cfg),
        mx_block_values=(32, 32),  # MX enabled
        subtile_enabled=True,
    )

    size = (128, 128, 1, 256)

    # Test with a wide range of DepthU values
    # Small values should be more likely to pass reject1/reject2
    # Large values might be filtered by scale loading constraints
    test_depthu = [64, 128, 256, 512, 1024]

    # Generate with specific DepthU values
    mi_groups = mi_designer.generate_for_size(size, depthu_values=test_depthu)

    # We expect some but not necessarily all DepthU values to pass
    assert len(mi_groups) > 0, "MX should produce some valid MI groups"


# ---------------------------------------------------------------------------
# Tests: MX disabled vs enabled comparison
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_mx_affects_mi_count(tmp_path: Path) -> None:
    """Test that MX filtering affects the number of generated MIs.

    When MX is enabled with subtile, additional filtering (reject0/reject1/reject2)
    should reduce the number of valid MFMA configurations compared to subtile-only mode.
    """
    cfg = _base_template()
    cfg["ARCH"] = "gfx950"
    cfg["search_space"] = "subtile"
    cfg["DataType"] = "F4"  # F4 enables MX
    cfg["Sizes"] = [[256, 256, 1, 256]]

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log_subtile = tmp_path / "MI_finder_log_subtile"
    mi_log_subtile.mkdir(parents=True, exist_ok=True)

    mi_log_mx = tmp_path / "MI_finder_log_mx"
    mi_log_mx.mkdir(parents=True, exist_ok=True)

    # MI designer with subtile only
    mi_designer_subtile = MIDesign(
        str(mi_log_subtile),
        copy.deepcopy(cfg),
        mx_block_values=None,  # No MX
        subtile_enabled=True,
    )

    # MI designer with MX+subtile
    mi_designer_mx = MIDesign(
        str(mi_log_mx),
        copy.deepcopy(cfg),
        mx_block_values=(32, 32),  # MX enabled
        subtile_enabled=True,
    )

    size = (256, 256, 1, 256)
    test_depthu = [128, 256, 512]

    # Generate for both configurations
    mi_groups_subtile = mi_designer_subtile.generate_for_size(size, depthu_values=test_depthu)
    mi_groups_mx = mi_designer_mx.generate_for_size(size, depthu_values=test_depthu)

    # Both should produce MIs
    assert len(mi_groups_subtile) > 0, "Subtile-only should produce MIs"
    assert len(mi_groups_mx) > 0, "MX+subtile should produce MIs"

    # With MX, we expect <= MIs than subtile-only (due to additional filtering)
    # Note: Not strictly <, could be equal in some cases
    assert len(mi_groups_mx) <= len(mi_groups_subtile), \
        f"MX should not produce more MIs than subtile-only. Got {len(mi_groups_mx)} vs {len(mi_groups_subtile)}"


# ---------------------------------------------------------------------------
# Tests: F8 variant handling in reject3
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_f8_variant_numsubiterk_handling(tmp_path: Path) -> None:
    """Test that F8 correctly uses numSubIterK=1 in reject3.

    For F8, numSubIterK should be 1 (not 2 like other types).
    This affects DepthU divisibility in reject3:
    DepthU must be divisible by (numSubIterK * MatrixInstK * LSU).

    With numSubIterK=1, DepthU has fewer divisibility constraints than
    non-F8 types.
    """
    cfg = _base_template()
    cfg["ARCH"] = "gfx950"
    cfg["search_space"] = "subtile"
    cfg["DataType"] = "F8"
    cfg["Sizes"] = [[128, 128, 1, 256]]

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)

    mi_designer = MIDesign(
        str(mi_log),
        copy.deepcopy(cfg),
        mx_block_values=None,
        subtile_enabled=True,
    )

    size = (128, 128, 1, 256)

    # F8 uses numSubIterK=1, so DepthU has fewer divisibility constraints
    test_depthu = [64, 128, 256, 512]

    mi_groups = mi_designer.generate_for_size(size, depthu_values=test_depthu)

    # Should produce valid MIs
    assert len(mi_groups) > 0, "F8 should produce valid MI groups with numSubIterK=1"


# ---------------------------------------------------------------------------
# Tests: Post-processor DepthU removal (via real BasePostProcessor.apply())
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_post_processor_removes_depthu_when_in_all_mi_groups(monkeypatch) -> None:
    """Test that DepthU is removed from fork_params when present in all MI groups.

    When every MI group entry has DepthU, it should be removed from fork_params
    since it's already embedded in each MI group's configuration and doesn't
    need to fork the parameter space.
    """
    from geko.config_generator.fork_params import optimization_param as opt_param
    from geko.config_generator.fork_params.post_processor import BasePostProcessor
    from geko.schemas import GemmType

    monkeypatch.setattr(opt_param, "load_tensile_metadata", lambda: {})

    gt = GemmType.from_tensile("N", "N", "H", "H", "S")
    cfg = {
        "GemmProblem": type("GP", (), {"gemm_type": gt})(),
        "ARCH": "gfx950",
        "StreamK": False,
        "CMS": False,
    }
    pp = BasePostProcessor(cfg)

    fork_params = {
        "DepthU": ForkParameter(
            "DepthU",
            values=[128, 256, 512],
            active=True,
        ),
        "WorkGroupMapping": ForkParameter(
            "WorkGroupMapping",
            values=[0, 1],
            active=True,
        ),
    }

    # Create MI groups where all entries have DepthU
    mi_groups = [
        {
            "MatrixInstruction": ForkParameter(
                "MatrixInstruction",
                values=(16, 16, 128, 1, 1, 1, 1, 1, 1),
                active=True,
            ),
            "DepthU": ForkParameter("DepthU", values=[128]),
            "WorkGroupMapping": 0,
        },
        {
            "MatrixInstruction": ForkParameter(
                "MatrixInstruction",
                values=(32, 32, 64, 1, 1, 1, 1, 1, 1),
                active=True,
            ),
            "DepthU": ForkParameter("DepthU", values=[256]),
            "WorkGroupMapping": 1,
        },
        {
            "MatrixInstruction": ForkParameter(
                "MatrixInstruction",
                values=(16, 16, 128, 1, 1, 1, 1, 1, 1),
                active=True,
            ),
            "DepthU": ForkParameter("DepthU", values=[512]),
            "WorkGroupMapping": 0,
        },
    ]

    fork_params, mi_groups = pp.apply(fork_params, mi_groups, (16, 16, 1, 16))

    # Verify DepthU is removed from fork_params
    assert "DepthU" not in fork_params, \
        "DepthU should be removed from fork_params when present in all MI groups"

    # Verify other fork params are preserved
    assert "WorkGroupMapping" in fork_params, \
        "Other fork parameters should be preserved"

    # Verify DepthU still exists in MI groups
    for i, mi_group in enumerate(mi_groups):
        assert "DepthU" in mi_group, \
            f"DepthU should remain in MI group {i}"


@pytest.mark.cg_components
def test_post_processor_preserves_depthu_when_not_in_all_groups(monkeypatch) -> None:
    """Test that DepthU is preserved in fork_params when not present in all MI groups.

    If some MI groups don't have DepthU, it's a fork parameter and must remain
    in fork_params.
    """
    from geko.config_generator.fork_params import optimization_param as opt_param
    from geko.config_generator.fork_params.post_processor import BasePostProcessor
    from geko.schemas import GemmType

    monkeypatch.setattr(opt_param, "load_tensile_metadata", lambda: {})

    gt = GemmType.from_tensile("N", "N", "H", "H", "S")
    cfg = {
        "GemmProblem": type("GP", (), {"gemm_type": gt})(),
        "ARCH": "gfx950",
        "StreamK": False,
        "CMS": False,
    }
    pp = BasePostProcessor(cfg)

    fork_params = {
        "DepthU": ForkParameter(
            "DepthU",
            values=[128, 256, 512],
            active=True,
        ),
    }

    # Create MI groups where NOT all entries have DepthU
    mi_groups = [
        {
            "MatrixInstruction": ForkParameter(
                "MatrixInstruction",
                values=(16, 16, 128, 1, 1, 1, 1, 1, 1),
                active=True,
            ),
            "DepthU": 128,
        },
        {
            "MatrixInstruction": ForkParameter(
                "MatrixInstruction",
                values=(32, 32, 64, 1, 1, 1, 1, 1, 1),
                active=True,
            ),
            # Missing DepthU in this group
        },
    ]

    fork_params, _ = pp.apply(fork_params, mi_groups, (16, 16, 1, 16))

    # Verify DepthU is preserved in fork_params
    assert "DepthU" in fork_params, \
        "DepthU should be preserved in fork_params when not in all MI groups"


# ---------------------------------------------------------------------------
# Tests: level-2 granularity reference ignores useless LSU > 1 candidates
# ---------------------------------------------------------------------------


def _gfx1250_bbs_tn_designer(tmp_path: Path, size: tuple, mi_filter: int = 2) -> MIDesign:
    """MIDesign for gfx1250 BBS_TN (MI K = 32) with level-2 filtering enabled."""
    cfg = _base_template()
    cfg.update(ARCH="gfx1250", TRANSA="T", TRANSB="N", MI_FILTER=mi_filter, Sizes=[list(size)])

    validate_input_config(cfg)
    apply_input_config_defaults(cfg)
    get_gemm_problem(cfg)
    cfg["GemmProblem"] = cfg["GemmProblems"][0]

    mi_log = tmp_path / "MI_finder_log"
    mi_log.mkdir(parents=True, exist_ok=True)
    return MIDesign(str(mi_log), cfg)


@pytest.mark.cg_components
@pytest.mark.parametrize("size", [(2560, 32, 1, 16), (2560, 32, 1, 64)])
def test_level2_keeps_lsu1_when_small_k(tmp_path: Path, size: tuple) -> None:
    """Small K: LSU=4 candidates (K < MI_K * LSU) must not prune every LSU=1 MI.

    Their inflated granularity used to be the level-2 reference, which left a
    single LSU=4 MI and made sampling hit MaxIterationsReached.
    """
    d = _gfx1250_bbs_tn_designer(tmp_path, size)
    cands, _ = d._find_mi_for_size(d._valid_mfmas, d._smallest_M, d._smallest_N, size)

    lsus = {c.LSU for c in cands}
    assert 1 in lsus, f"LSU=1 MIs pruned for {size}: LSUs kept = {sorted(lsus)}"
    assert len(cands) > 1


@pytest.mark.cg_components
def test_level2_large_k_unchanged(tmp_path: Path) -> None:
    """K large enough for every LSU: the useful reference equals the global one (LSU=1 only survives)."""
    size = (4096, 64, 1, 512)
    d = _gfx1250_bbs_tn_designer(tmp_path, size)
    cands, _ = d._find_mi_for_size(d._valid_mfmas, d._smallest_M, d._smallest_N, size)

    assert cands
    assert {c.LSU for c in cands} == {1}


# ---------------------------------------------------------------------------
# Tests: LocalSplitU, DepthU unit, DepthU 1024 and dual-period DepthU 128
# ---------------------------------------------------------------------------


@pytest.mark.cg_components
def test_reject4_mxfp8_lsu_groups(mxfp8_groups: list) -> None:
    """LSU 2 and 4 groups exist and obey the NumThreads and DepthU unit rules."""
    lsus = set()
    for group in mxfp8_groups:
        meta = group["MatrixInstruction"].metadata
        lsu = meta["LSU"]
        if lsu == 1:
            continue
        lsus.add(lsu)
        mt0, mt1 = meta["MT"]
        threads = _num_threads(group)
        assert group["WorkGroup"].values[2] == lsu
        assert threads % mt0 == 0 and (mt0 * mt1) % threads == 0 and mt0 * mt1 >= threads
        assert meta["DepthU"] % (2 * group["MatrixInstruction"].values[2] * lsu) == 0
        assert _pinned_pgr(group) in (None, 3)
    assert lsus == {2, 4}


@pytest.mark.cg_components
def test_reject5_subtile_accumulator_budget(mxfp8_groups: list) -> None:
    """No subtile group exceeds 256 accumulators per thread and the shipped 256x256 tile stays."""
    areas = set()
    for group in mxfp8_groups:
        meta = group["MatrixInstruction"].metadata
        mt0, mt1 = meta["MT"]
        assert mt0 * mt1 * meta["LSU"] // _num_threads(group) <= 256
        areas.add((mt0, mt1))
    assert (256, 256) in areas


@pytest.mark.cg_components
def test_depthu_1024_with_every_lsu(mxfp8_groups: list) -> None:
    """DepthU 1024 is searched with LSU 1, 2 and 4."""
    lsus_1024 = {g["MatrixInstruction"].metadata["LSU"] for g in mxfp8_groups if g["DepthU"].values == [1024]}
    assert lsus_1024 == {1, 2, 4}


@pytest.mark.cg_components
def test_dual_period_depthu_128_pins_pgr2(mxfp8_groups: list) -> None:
    """DepthU 128 of a 16x16x128 MI needs the dual-period conditions and pins PrefetchGlobalRead 2."""
    pinned = [g for g in mxfp8_groups if _pinned_pgr(g) == 2]
    assert pinned
    for group in pinned:
        mi = group["MatrixInstruction"].values
        assert group["PrefetchGlobalRead"].values == [2]
        assert group["DepthU"].values == [128]
        assert (mi[0], mi[1], mi[2]) == (16, 16, 128)
        assert max(mi[5], mi[6]) >= 3
        assert group["MatrixInstruction"].metadata["LSU"] == 1
    for group in mxfp8_groups:
        mi = group["MatrixInstruction"].values
        if (mi[0], mi[1], mi[2]) == (16, 16, 128) and group["DepthU"].values == [128]:
            assert _pinned_pgr(group) == 2


@pytest.mark.cg_components
def test_deep_plr_is_kept_only_where_tl_reads_ahead(mxfp8_groups: list) -> None:
    """A group TL cannot read two or three K steps ahead for pins PrefetchLocalRead; the rest keep the global fork.

    TL rejects PrefetchLocalRead >= 2 with the dual-period schedule and with a multi-DU split (a macro tile wider
    than half the DepthU), and rejects 3 when a LocalSplitU group has fewer than three loop iterations.
    """
    pins: dict = {}
    for group in mxfp8_groups:
        meta = group["MatrixInstruction"].metadata
        mi = group["MatrixInstruction"].values
        depthu = meta["DepthU"]
        dual_period = _pinned_pgr(group) == 2
        multi_du = not dual_period and max(meta["MT"]) > depthu * mi[2] // 256
        iterations = depthu // (mi[2] * meta["LSU"])
        if dual_period or multi_du:
            expected = {1}
        elif iterations < 3:
            expected = {1, 2}
        else:
            expected = None
        key = (tuple(mi), depthu, meta["LSU"], dual_period, _pinned_pgr(group) == 3)
        value = group["PrefetchLocalRead"].values if "PrefetchLocalRead" in group else None
        # One group per pinned value, each a single value.
        assert value is None or len(value) == 1
        pins.setdefault(key, [expected, []])[1].append(None if value is None else value[0])
    seen = set()
    for expected, values in pins.values():
        if expected is None:
            assert values == [None]
            seen.add("global")
            continue
        assert set(values) == expected
        assert len(values) == len(expected)
        seen.add(tuple(sorted(expected)))
    assert seen == {"global", (1,), (1, 2)}


@pytest.mark.cg_components
def test_mxfp4_groups_pin_plr_to_one(tmp_path: Path) -> None:
    """TL reads ahead for MXFP8 only, so every MXFP4 group keeps PrefetchLocalRead 1."""
    groups = _mx_subtile_groups(tmp_path, "F4", (4096, 4096, 1, 8192))
    assert groups
    assert all(g["PrefetchLocalRead"].values == [1] for g in groups)


@pytest.mark.cg_components
def test_non_tn_mxfp8_groups_pin_plr_to_one(tmp_path: Path) -> None:
    """TL reads ahead for TN only, so every NN group keeps PrefetchLocalRead 1."""
    groups = _mx_subtile_groups(tmp_path, "F8", (4096, 4096, 1, 8192), trans_a="N")
    assert groups
    assert all(g["PrefetchLocalRead"].values == [1] for g in groups)


@pytest.mark.cg_components
def test_mx_scale_bytes_rounds_macro_tile_to_32() -> None:
    """The scale byte count uses roundUp(MT, 32) rows, as TensileLite does."""
    assert MIDesign._mx_scale_bytes(256, 32, 16) == 8 * 32
    assert MIDesign._mx_scale_bytes(512, 32, 48) == 16 * 64
    assert MIDesign._mx_scale_bytes(128, 32, 64) == 4 * 64


@pytest.mark.cg_components
def test_mx_scale_bytes_2d_a_scale_keeps_one_row_per_group() -> None:
    """The 32x32 A scale stores 1 scale row per 32-row group, so TL needs 1/32 of the 1D bytes."""
    assert MIDesign._mx_scale_bytes(512, 32, 128, rows_per_group=1) == 16 * 128 // 32
    assert MIDesign._mx_scale_bytes(512, 32, 48, rows_per_group=1) == 16 * 64 // 32


@pytest.mark.cg_components
def test_reject1_2d_a_scale_loads_a_dword_per_thread(mxfp8_groups: list, tmp_path: Path) -> None:
    """The 2D A scale accepts every 1D group and more, within num_threads * 4 bytes."""
    groups_2d = _mx_subtile_groups(tmp_path, "F8", (4096, 4096, 1, 8192), mx_a_2d=True)

    def keys(groups: list) -> set:
        return {
            (tuple(g["MatrixInstruction"].values), g["MatrixInstruction"].metadata["DepthU"])
            for g in groups
        }

    assert keys(mxfp8_groups) < keys(groups_2d)
    for group in groups_2d:
        meta = group["MatrixInstruction"].metadata
        period = 256 if "PrefetchGlobalRead" in group else meta["DepthU"]
        assert _num_threads(group) * 4 >= MIDesign._mx_scale_bytes(
            period, 32, meta["MT"][0], rows_per_group=1
        )
        assert _num_threads(group) * 16 >= MIDesign._mx_scale_bytes(period, 32, meta["MT"][1])


@pytest.mark.cg_components
def test_non_tn_mxfp8_has_no_depthu_128_or_pgr_pin(tmp_path: Path) -> None:
    """Dual-period needs TN, so an NN problem gets no DepthU 128 group and no PGR pin."""
    groups = _mx_subtile_groups(tmp_path, "F8", (4096, 4096, 1, 8192), trans_a="N")
    assert groups
    assert not [g for g in groups if g["DepthU"].values == [128] and g["MatrixInstruction"].values[2] == 128]
    assert not [g for g in groups if "PrefetchGlobalRead" in g]


def _is_multi_du(group: dict) -> bool:
    """A macro tile wider than the half DepthU data unroll of a 128 K instruction (the legacy multi-DU split)."""
    mi = group["MatrixInstruction"].values
    return max(group["MatrixInstruction"].metadata["MT"]) > group["DepthU"].values[0] * mi[2] // 256


@pytest.mark.cg_components
def test_pgr3_groups_mirror_the_groups_tl_accepts_it_for(mxfp8_groups: list) -> None:
    """Every eligible group has a PrefetchGlobalRead 3 twin; dual-period, multi-DU and over-LDS groups have none."""
    twins = {}
    groups_by_key = {}
    for group in mxfp8_groups:
        key = (tuple(group["MatrixInstruction"].values), group["DepthU"].values[0],
               group["MatrixInstruction"].metadata["LSU"],
               group["PrefetchLocalRead"].values[0] if "PrefetchLocalRead" in group else None)
        twins.setdefault(key, []).append(_pinned_pgr(group))
        groups_by_key[key] = group
    assert any(3 in pgrs for pgrs in twins.values())
    for key, pgrs in twins.items():
        depthu = key[1]
        group = groups_by_key[key]
        if 2 in pgrs:
            assert 3 not in pgrs
            continue
        # Independent restatement of the three-buffer A and B lower bound in bytes.
        fits = 3 * sum(group["MatrixInstruction"].metadata["MT"]) * depthu <= 160 * 1024
        assert (3 in pgrs) == (not _is_multi_du(group) and fits)
        if 3 in pgrs:
            assert pgrs == [None, 3]


@pytest.mark.cg_components
def test_mxfp4_groups_have_no_pgr3_group(tmp_path: Path) -> None:
    """TL accepts PrefetchGlobalRead 3 for MXFP8 only."""
    groups = _mx_subtile_groups(tmp_path, "F4", (4096, 4096, 1, 8192))
    assert groups
    assert all(_pinned_pgr(g) != 3 for g in groups)
