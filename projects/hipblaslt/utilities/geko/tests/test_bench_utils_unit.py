# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from geko.bench import utils as butils


def _mock_bench_out() -> str:
    return """[0]:transA,transB,batch_count,m,n,k,a_type,b_type,c_type,d_type,compute_type,hipblaslt-Gflops,hipblaslt-GB/s,us
N,N,1,16,16,16,f16_r,f16_r,f16_r,f16_r,c_f32_r,1.0,1.0,1.0
--kernel name: k0
--Solution name: s0
--Solution index: 7
--Solution UID:   0uR2wCMAxx2r
"""


def test_parse_benchmark_output_happy_path(tmp_path: Path) -> None:
    f = tmp_path / "a.out"
    f.write_text(_mock_bench_out())
    df = butils.parse_benchmark_output(f)
    assert len(df) == 1
    assert df.iloc[0]["kernel"] == "k0"
    assert df.iloc[0]["solution"] == "s0"
    assert str(df.iloc[0]["solutionIdx"]) == "7"


def test_ensure_scale_columns_defaults_to_zero() -> None:
    df = pd.DataFrame([{"M": 16}])
    butils.ensure_scale_columns(df)
    assert df["scaleA"].iloc[0] == 0
    assert df["scaleB"].iloc[0] == 0


def test_ensure_scale_columns_keeps_existing_values() -> None:
    df = pd.DataFrame([{"M": 16, "scaleA": 3, "scaleB": 3}])
    butils.ensure_scale_columns(df)
    assert df["scaleA"].iloc[0] == 3
    assert df["scaleB"].iloc[0] == 3


def test_parse_benchmark_output_invalid_format_raises(tmp_path: Path) -> None:
    f = tmp_path / "a.out"
    f.write_text("invalid\n")
    with pytest.raises(ValueError, match="correct format"):
        butils.parse_benchmark_output(f)


def test_parse_benchmark_output_dir_aggregates_and_skips_yaml(tmp_path: Path) -> None:
    (tmp_path / "one.out").write_text(_mock_bench_out())
    (tmp_path / "two.out").write_text(_mock_bench_out())
    yaml.safe_dump([{"dummy": 1}], (tmp_path / "skip.yaml").open("w"), sort_keys=False)

    df = butils.parse_benchmark_output_dir(tmp_path)
    assert len(df) == 2


def test_parse_benchmark_output_dir_raises_when_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No latency logs"):
        butils.parse_benchmark_output_dir(tmp_path)


def test_as_dashboard_format_drops_and_renames_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "kernel": "k",
                "solutionIdx": 1,
                "lib": "x",
                "ratio": 1.1,
                "error_tuned": 0.0,
                "us_tuned": 1.0,
                "us_reference": 2.0,
            }
        ]
    )
    out = butils.as_dashboard_format(df)
    assert "solution_name" in out.columns
    assert "solution_index" in out.columns
    assert "us" in out.columns
    assert "us_reference" not in out.columns
    assert "lib" not in out.columns


def test_update_lib_source_handles_missing_match_table(tmp_path: Path) -> None:
    df = pd.DataFrame([{"solutionIdx": 0}])
    out = butils.update_lib_source(df, tmp_path / "missing.yaml")
    assert out.iloc[0]["lib_source"] == "NotFound"


def test_resolve_match_table_path_solo_build_skips_gpu_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    dev_dir = tmp_path / "build/release/device-library"
    dev_dir.mkdir(parents=True)
    default_table = dev_dir / "MatchTable.yaml"
    default_table.write_text("{}\n")

    fake_gpu_arch = types.SimpleNamespace(
        detect_gpu_arch=lambda: (_ for _ in ()).throw(AssertionError("should not probe"))
    )
    monkeypatch.setitem(sys.modules, "tensilelite", types.SimpleNamespace(GpuArch=fake_gpu_arch))
    monkeypatch.setitem(sys.modules, "tensilelite.GpuArch", fake_gpu_arch)

    assert butils.resolve_match_table_path(tmp_path) == default_table
    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250-strict") == default_table


def test_resolve_match_table_path_multi_group_selects_matching_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    dev_dir = tmp_path / "build/release/device-library"
    dev_dir.mkdir(parents=True)
    default_table = dev_dir / "MatchTable.yaml"
    strict_table = dev_dir / "MatchTable_gfx1250-strict.yaml"
    default_table.write_text("{}\n")
    strict_table.write_text("{}\n")

    # Explicit arch trusts the hint without probing (important on A0 silicon
    # when HSA_DISABLE_GFX12_STRICT=0 is only set in child processes).
    fake_gpu_arch = types.SimpleNamespace(detect_gpu_arch=lambda: "gfx1250")
    monkeypatch.setitem(sys.modules, "tensilelite", types.SimpleNamespace(GpuArch=fake_gpu_arch))
    monkeypatch.setitem(sys.modules, "tensilelite.GpuArch", fake_gpu_arch)

    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250-strict") == strict_table
    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250-strict_96cu") == strict_table
    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250-strict:xnack-") == strict_table
    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250v0") == strict_table
    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250v0_96cu") == strict_table
    assert butils.resolve_match_table_path(tmp_path, arch="gfx1250") == default_table

    # Auto-detection uses tensilelite.GpuArch when arch is omitted.
    fake_gpu_arch.detect_gpu_arch = lambda: "gfx1250-strict"
    assert butils.resolve_match_table_path(tmp_path) == strict_table

    fake_gpu_arch.detect_gpu_arch = lambda: None
    assert butils.resolve_match_table_path(tmp_path) == default_table
