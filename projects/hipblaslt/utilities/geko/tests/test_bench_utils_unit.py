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
--Solution UID:   0u7
"""


def test_parse_benchmark_output_happy_path(tmp_path: Path) -> None:
    f = tmp_path / "a.out"
    f.write_text(_mock_bench_out())
    df = butils.parse_benchmark_output(f)
    assert len(df) == 1
    assert df.iloc[0]["kernel"] == "k0"
    assert df.iloc[0]["solution"] == "s0"
    assert str(df.iloc[0]["solutionUid"]) == "0u7"


def _two_gemm_bench_out(second_uid_line: str) -> str:
    """Build bench output for two GEMMs, the second with the given UID line.

    Args:
        second_uid_line: The ``--Solution UID:`` line of the second GEMM, or an
            empty string for a solution the bench prints no UID for.

    Returns:
        The bench output text.

    Raises:
        None.
    """
    header = (
        "transA,transB,batch_count,m,n,k,a_type,b_type,c_type,d_type,compute_type,"
        "hipblaslt-Gflops,hipblaslt-GB/s,us"
    )
    return (
        f"[0]:{header}\n"
        "N,N,1,16,16,16,f16_r,f16_r,f16_r,f16_r,c_f32_r,1.0,1.0,1.0\n"
        "--kernel name: k0\n--Solution name: s0\n--Solution UID:   0u7\n"
        f"[1]:{header}\n"
        "N,N,1,32,64,128,f16_r,f16_r,f16_r,f16_r,c_f32_r,1.0,1.0,1.0\n"
        f"--kernel name: k1\n--Solution name: s1\n{second_uid_line}"
    )


def test_parse_benchmark_output_keeps_each_uid_on_its_own_gemm(tmp_path: Path) -> None:
    """Each row gets the UID printed in its own block.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If a UID lands on the wrong row.
    """
    f = tmp_path / "a.out"
    f.write_text(_two_gemm_bench_out("--Solution UID:   0u9\n"))
    df = butils.parse_benchmark_output(f)
    assert list(df["solutionUid"]) == ["0u7", "0u9"]


def test_parse_benchmark_output_keeps_a_missing_uid_missing(tmp_path: Path) -> None:
    """Output that mixes UID and no-UID solutions parses, for callers that need only timing.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the parse fails or invents a UID.
    """
    f = tmp_path / "a.out"
    f.write_text(_two_gemm_bench_out(""))
    df = butils.parse_benchmark_output(f)
    assert df["solutionUid"].iloc[0] == "0u7"
    assert pd.isna(df["solutionUid"].iloc[1])
    assert list(df["us"]) == [1.0, 1.0]


def test_require_solution_uids_names_the_gemm_whose_solution_has_no_uid(
    tmp_path: Path,
) -> None:
    """A caller that needs UIDs fails with a message naming the GEMM without one.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the error does not name the GEMM or the reason.
    """
    f = tmp_path / "a.out"
    f.write_text(_two_gemm_bench_out(""))
    df = butils.parse_benchmark_output(f)
    with pytest.raises(ValueError, match=r"1 of 2 GEMMs .*m=32, n=64, k=128.*rocRoller"):
        butils.require_solution_uids(df, f)


def test_require_solution_uids_names_output_with_no_uid(tmp_path: Path) -> None:
    """Output where no GEMM has a UID fails by name, not with a bare ``KeyError``.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the frame keeps a UID column or the error is unnamed.
    """
    f = tmp_path / "a.out"
    f.write_text(_mock_bench_out().replace("--Solution UID:   0u7\n", ""))
    df = butils.parse_benchmark_output(f)
    assert "solutionUid" not in df.columns
    with pytest.raises(ValueError, match=r"a\.out: none of the 1 GEMMs .*rocRoller"):
        butils.require_solution_uids(df, f)


def test_update_lib_source_marks_a_gemm_without_a_uid(tmp_path: Path) -> None:
    """A GEMM without a UID is annotated ``NoSolutionUID``; a log without the column is an error.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If a GEMM is dropped or annotated from the table.
    """
    table = tmp_path / "MatchTable.yaml"
    table.write_text("0u7: [/a/default/logic.yaml, 0]\n")
    f = tmp_path / "a.out"
    f.write_text(_two_gemm_bench_out(""))

    mixed = butils.update_lib_source(butils.parse_benchmark_output(f), table)
    assert list(mixed["lib_source"]) == ["default", butils.NO_SOLUTION_UID]

    f.write_text(_mock_bench_out().replace("--Solution UID:   0u7\n", ""))
    with pytest.raises(ValueError, match="missing the 'solutionUid' column"):
        butils.update_lib_source(butils.parse_benchmark_output(f), table)


def test_solution_uids_in_match_table(tmp_path: Path) -> None:
    """A frame matches a table that holds every UID it records; a missing table cannot tell.

    A frame without the column predates UIDs and never matches; a GEMM
    without a UID is not checked.

    Args:
        tmp_path: Temporary directory for the MatchTable.

    Returns:
        None.

    Raises:
        AssertionError: If a UID outside the table is not reported.
    """
    table = tmp_path / "MatchTable.yaml"
    table.write_text("0u7: [/a/logic.yaml, 0]\n0u8: [/a/logic.yaml, 1]\n")

    assert butils.solution_uids_in_match_table(pd.DataFrame({"solutionUid": ["0u7", "0u8"]}), table)
    assert butils.solution_uids_in_match_table(pd.DataFrame({"solutionUid": ["0u7", None]}), table)
    assert not butils.solution_uids_in_match_table(
        pd.DataFrame({"solutionUid": ["0u7", "0u9"]}), table
    )
    assert not butils.solution_uids_in_match_table(pd.DataFrame({"us": [1.0]}), table)
    assert butils.solution_uids_in_match_table(
        pd.DataFrame({"solutionUid": ["0u9"]}), tmp_path / "missing.yaml"
    )


def test_invalidate_output_deletes_the_output_and_its_chunks(tmp_path: Path) -> None:
    """Invalidation removes the output and its chunk dir, and tolerates both missing.

    Args:
        tmp_path: Per-test temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If either survives, or a missing one raises.
    """
    out = tmp_path / "a.out"
    out.write_text("cached\n")
    chunks = tmp_path / "a_chunks"
    chunks.mkdir()
    (chunks / "chunk_0.out").write_text("cached\n")

    butils.invalidate_output(out)

    assert not out.exists()
    assert not chunks.exists()
    butils.invalidate_output(out)  # missing output and chunks: no error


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
                "solutionUid": "0u1",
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
    assert "solution_uid" in out.columns
    assert "us" in out.columns
    assert "us_reference" not in out.columns
    assert "lib" not in out.columns


def test_update_lib_source_handles_missing_match_table(tmp_path: Path) -> None:
    df = pd.DataFrame([{"solutionUid": "0u0"}])
    out = butils.update_lib_source(df, tmp_path / "missing.yaml")
    assert out.iloc[0]["lib_source"] == "NotFound"


def test_update_lib_source_names_the_library_directory_of_each_uid(tmp_path: Path) -> None:
    """``lib_source`` is the directory of the logic file that holds the solution UID.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a library source differs.
    """
    table = tmp_path / "MatchTable.yaml"
    table.write_text(
        yaml.safe_dump({"0u1": ["/libs/origami/a.yaml", 0], "0u2": ["/libs/tuned/b.yaml", 3]})
    )
    df = pd.DataFrame([{"solutionUid": "0u1"}, {"solutionUid": "0u2"}])

    out = butils.update_lib_source(df, table)

    assert list(out["lib_source"]) == ["origami", "tuned"]
