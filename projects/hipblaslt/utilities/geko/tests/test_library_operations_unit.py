# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import shutil
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import yaml

from geko.library import Library
from geko.library import operations
from geko.library.solution_uid import encode_solution_uid
from tests.uid_codec import install_codec, remove_codec


@pytest.fixture(autouse=True)
def _solution_id_gen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide the SolutionUID codec without installing tensilelite.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        None.
    """
    install_codec(monkeypatch)


def _make_min_library() -> Library:
    data = [
        None,
        None,
        "gfx950",
        None,
        {"DataType": 0},
        [{"SolutionIndex": 0, "StaggerU": 0}],
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 0.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    return Library(data, "test_lib.yaml")


def _make_min_dict_library() -> Library:
    data = {
        "ArchitectureName": "gfx950",
        "ProblemType": {"TransposeA": 0, "TransposeB": 0, "DataType": 0, "DestDataType": 0},
        "DefaultSolution": {"StaggerU": 0},
        "Solutions": [{"SolutionIndex": 0, "StaggerU": 0}],
        "IndexOrder": [2, 3, 0, 1],
        "ExactLogic": [[[16, 16, 1, 16], [0, 0.0]]],
        "PerfMetric": "DeviceEfficiency",
        "LibraryType": "Equality",
    }
    return Library(data, "dict_test_lib.yaml")


def _write_library_yaml(path: Path, lib_name: str = "lib.yaml") -> Path:
    data = [
        None,
        None,
        "gfx950",
        None,
        {
            "TransposeA": 0,
            "TransposeB": 0,
            "DataType": 0,
            "DestDataType": 0,
            "ComputeDataType": 0,
        },
        [{"SolutionIndex": 0, "StaggerU": 0}],
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 100.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    p = path / lib_name
    yaml.safe_dump(data, p.open("w"), sort_keys=False)
    return p


def _write_match_table(path: Path, entries) -> Path:
    match_table = {
        encode_solution_uid(uid): [library_path, solution_index]
        for uid, (library_path, solution_index) in enumerate(entries, start=1)
    }
    p = path / "MatchTable.yaml"
    yaml.safe_dump(match_table, p.open("w"), sort_keys=False)
    return p


def test_load_collection_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        operations.load_collection(tmp_path / "missing")


def test_merge_solutions_no_files_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No valid YAML libraries"):
        operations.merge_solutions(tmp_path)


def test_merge_solutions_happy_path(tmp_path: Path) -> None:
    ldir = tmp_path / "b1" / "3_LibraryLogic"
    ldir.mkdir(parents=True)
    _write_library_yaml(ldir, "x.yaml")

    merged = operations.merge_solutions(tmp_path, epilogues=False)
    assert len(merged) == 1
    assert merged[0].name == "x.yaml"


def test_merge_solutions_rejects_library_type_mismatch(tmp_path: Path) -> None:
    for build, lib_type in (("b1", "Equality"), ("b2", "GridBased")):
        ldir = tmp_path / build / "3_LibraryLogic"
        ldir.mkdir(parents=True)
        path = _write_library_yaml(ldir, "x.yaml")
        data = yaml.safe_load(path.read_text())
        data[11] = lib_type
        yaml.safe_dump(data, path.open("w"), sort_keys=False)

    with pytest.raises(ValueError, match="Library type mismatch"):
        operations.merge_solutions(tmp_path, epilogues=False)


def _write_uid_builds(tmp_path: Path, stagger_us: tuple[int, int]) -> list[Path]:
    """Write one library per build whose single solution has UID ``0u5``.

    Each build covers a different size, so ``trim`` keeps both sizes.

    Args:
        tmp_path: Directory that receives ``b1/lib`` and ``b2/lib``.
        stagger_us: ``StaggerU`` of the solution in each build. Equal values
            make the two solutions the same solution.

    Returns:
        Paths of the written library files.

    Raises:
        OSError: If a file cannot be written.
    """
    paths = []
    for m, build, stagger_u in zip((16, 32), ("b1", "b2"), stagger_us):
        ldir = tmp_path / build / "lib"
        ldir.mkdir(parents=True)
        path = _write_library_yaml(ldir, "x.yaml")
        data = yaml.safe_load(path.read_text())
        data[5][0].update({"SolutionUID": "0u5", "StaggerU": stagger_u})
        data[7][0][0][0] = m
        yaml.safe_dump(data, path.open("w"), sort_keys=False)
        paths.append(path)
    return paths


def test_merge_solutions_makes_shared_uids_unique_without_editing_inputs(tmp_path: Path) -> None:
    """Two different solutions sharing a UID leave the merge with distinct UIDs.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the first UID changes, the second is kept, or an
            input file changes.
    """
    paths = _write_uid_builds(tmp_path, (0, 1))
    before = [path.read_text() for path in paths]

    merged = operations.merge_solutions(tmp_path, epilogues=False, pattern="*/lib/*.yaml")

    assert [s["SolutionUID"] for s in merged[0].solutions] == ["0u5", "0u1"]
    assert [path.read_text() for path in paths] == before


def test_merge_solutions_keeps_the_uid_of_a_solution_in_two_files(tmp_path: Path) -> None:
    """The same solution in two files is merged first, so its UID is kept.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the solution is not merged or its UID changes.
    """
    _write_uid_builds(tmp_path, (0, 0))

    merged = operations.merge_solutions(tmp_path, epilogues=False, pattern="*/lib/*.yaml")

    assert [s["SolutionUID"] for s in merged[0].solutions] == ["0u5"]
    assert len(merged[0].sizes) == 2


def test_merge_solutions_rejects_a_missing_codec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A merge without the SolutionUID codec fails instead of keeping duplicates.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the import error is not raised.
    """
    _write_uid_builds(tmp_path, (0, 1))
    remove_codec(monkeypatch)

    with pytest.raises(ImportError, match="needs the tensilelite package"):
        operations.merge_solutions(tmp_path, epilogues=False, pattern="*/lib/*.yaml")


def test_merge_rejects_missing_hipblaslt_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        operations.merge(tmp_path / "missing", "orig", "inc", "out")


def test_merge_invokes_tensile_merge_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    (hip / "tensilelite/tensilelite/bin").mkdir(parents=True)
    called = {}

    def _fake_run(cmd):
        called["cmd"] = cmd

    monkeypatch.setattr(operations, "run_silent_command", _fake_run)
    operations.merge(hip, "orig", "inc", "out", eff=False, force=True)
    assert "TensileMergeLibrary" in called["cmd"][0]
    assert "--no_eff" in called["cmd"]


def test_create_rejects_missing_hip_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        operations.create(tmp_path / "missing", tmp_path / "libs", tmp_path / "out")


def test_create_rejects_empty_library_dir(tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    libs = tmp_path / "libs"
    libs.mkdir()
    with pytest.raises(ValueError, match="No valid libraries"):
        operations.create(hip, libs, tmp_path / "out")


def test_create_invokes_tensile_create_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    (hip / "tensilelite/tensilelite/bin").mkdir(parents=True)
    libs = tmp_path / "libs"
    libs.mkdir()
    _write_library_yaml(libs, "x.yaml")

    called = {}

    def _fake_run(cmd, cwd=None):
        called["cmd"] = cmd
        called["cwd"] = cwd

    monkeypatch.setattr(operations, "run_silent_command", _fake_run)
    monkeypatch.chdir(tmp_path)
    operations.create(hip, libs, "out")
    assert "TensileCreateLibrary" in called["cmd"][0]
    # The build's MatchTable.yaml lands in its own output directory.
    out = (tmp_path / "out").resolve()
    assert called["cwd"] == out and out.is_dir()
    assert called["cmd"][called["cmd"].index(out) - 1] == libs.resolve()


def test_create_accepts_a_relative_hipblaslt_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A checkout path relative to the caller's directory still names TensileCreateLibrary.

    Args:
        monkeypatch: Pytest fixture used to stub the command and change directory.
        tmp_path: Temporary directory holding the checkout, logic and output.

    Returns:
        None.

    Raises:
        AssertionError: If the command is relative and so would be looked up in ``out``.
    """
    hip = tmp_path / "repo" / "projects" / "hipblaslt"
    tool = hip / "tensilelite/tensilelite/bin/TensileCreateLibrary"
    tool.parent.mkdir(parents=True)
    tool.write_text("")
    libs = tmp_path / "libs"
    libs.mkdir()
    _write_library_yaml(libs, "x.yaml")
    called = {}

    def _fake_run(cmd: list, cwd: Path | None = None) -> None:
        """Record the command and its directory.

        Args:
            cmd: The command.
            cwd: Its working directory.

        Returns:
            None.

        Raises:
            None.
        """
        called["cmd"] = cmd
        called["cwd"] = cwd

    monkeypatch.setattr(operations, "run_silent_command", _fake_run)
    monkeypatch.chdir(tmp_path / "repo")
    operations.create("projects/hipblaslt", libs, "out")

    command = Path(called["cmd"][0])
    assert command.is_absolute()
    assert command == tool.resolve()
    assert (called["cwd"] / command).is_file()


def test_from_dataframe_requires_lib_column(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {
                "M": 16,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
            }
        ]
    )
    with pytest.raises(ValueError, match="must contain the lib"):
        operations.from_dataframe(df, tmp_path)


def test_from_dataframe_requires_gemm_fields(tmp_path: Path) -> None:
    df = pd.DataFrame([{"lib": "a.yaml", "M": 16}])
    with pytest.raises(ValueError, match="missing fields"):
        operations.from_dataframe(df, tmp_path)


def test_from_dataframe_happy_path(tmp_path: Path) -> None:
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    _write_library_yaml(lib_dir, "a.yaml")

    df = pd.DataFrame(
        [
            {
                "lib": "a.yaml",
                "M": 16,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
            }
        ]
    )

    libs = operations.from_dataframe(df, lib_dir)
    assert len(libs) == 1
    assert libs[0].name == "a.yaml"
    assert len(libs[0].solutions) == 1
    assert len(libs[0].sizes) == 1


def test_from_full_dataframe_replaces_a_copied_reference_uid(tmp_path: Path) -> None:
    """A reference solution copied into full_libs must not keep its source UID.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the copied Origami UID is still stored.
    """
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    tuned = [
        None,
        None,
        "gfx950",
        None,
        {
            "TransposeA": 0,
            "TransposeB": 0,
            "DataType": 0,
            "DestDataType": 0,
            "ComputeDataType": 0,
        },
        [{"SolutionIndex": 0, "StaggerU": 0}],
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 100.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    yaml.safe_dump(tuned, (lib_dir / "a.yaml").open("w"), sort_keys=False)

    origami = tmp_path / "origami.yaml"
    origami_data = [
        None,
        None,
        "gfx950",
        None,
        {"TransposeA": 0, "TransposeB": 0, "DataType": 0, "DestDataType": 0, "ComputeDataType": 0},
        [{"SolutionIndex": 0, "SolutionUID": "0u5", "StaggerU": 0}],
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 100.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Origami",
    ]
    yaml.safe_dump(origami_data, origami.open("w"), sort_keys=False)
    match_table = tmp_path / "MatchTable.yaml"
    yaml.safe_dump({"0u5": [str(origami), 0]}, match_table.open("w"))

    df = pd.DataFrame(
        [
            {
                "lib": "a.yaml",
                "M": 16,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
                "winner": "reference",
                "solutionUid_reference": "0u5",
            }
        ]
    )

    libs = operations.from_full_dataframe(df, lib_dir, match_table)

    uid = libs[0].solutions[0]["SolutionUID"]
    assert uid != "0u5"
    assert uid.startswith("0u")


def _reference_row(m: int, uid: str) -> dict:
    """Make a ``from_full_dataframe`` row whose winner is a reference solution.

    Args:
        m: Size used for M, N and K.
        uid: Encoded UID of the reference solution.

    Returns:
        Row as a dict.

    Raises:
        None.
    """
    return {
        "lib": "a.yaml",
        "M": m,
        "N": m,
        "K": m,
        "batch_count": 1,
        "transA": "N",
        "transB": "N",
        "a_type": "f16_r",
        "b_type": "f16_r",
        "c_type": "f16_r",
        "d_type": "f16_r",
        "compute_type": "f32_r",
        "scaleA": 1,
        "scaleB": 1,
        "winner": "reference",
        "solutionUid_reference": uid,
    }


def _write_reference_fixture(tmp_path: Path) -> tuple:
    """Write a tuned library, a reference library and a MatchTable.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        Tuple ``(lib_dir, match_table_path)``.

    Raises:
        None.
    """
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    problem_type = {
        "TransposeA": 0,
        "TransposeB": 0,
        "DataType": 0,
        "DestDataType": 0,
        "ComputeDataType": 0,
    }
    for path, kind, solution in (
        (lib_dir / "a.yaml", "Equality", {"SolutionIndex": 0, "StaggerU": 0}),
        (tmp_path / "origami.yaml", "Origami", {"SolutionIndex": 0, "SolutionUID": "0u1"}),
    ):
        data = [
            None,
            None,
            "gfx950",
            None,
            problem_type,
            [solution],
            [2, 3, 0, 1],
            [[[16, 16, 1, 16], [0, 100.0]]],
            None,
            None,
            "DeviceEfficiency",
            kind,
        ]
        yaml.safe_dump(data, path.open("w"), sort_keys=False)
    return lib_dir, _write_match_table(tmp_path, [[str(tmp_path / "origami.yaml"), 0]])


def test_from_full_dataframe_reuses_a_reference_solution_across_sizes(tmp_path: Path) -> None:
    """Two sizes that pick the same reference UID share one copied solution.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the solution is copied twice.
    """
    lib_dir, match_table = _write_reference_fixture(tmp_path)
    df = pd.DataFrame([_reference_row(16, "0u1"), _reference_row(32, "0u1")])

    libs = operations.from_full_dataframe(df, lib_dir, match_table)

    assert len(libs[0].solutions) == 1
    assert [size[1][0] for size in libs[0].sizes] == [0, 0]


def test_from_full_dataframe_rejects_an_unknown_reference_uid(tmp_path: Path) -> None:
    """A reference UID that is not in the MatchTable is an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    lib_dir, match_table = _write_reference_fixture(tmp_path)
    df = pd.DataFrame([_reference_row(16, "0u9")])

    with pytest.raises(ValueError, match="not found in MatchTable"):
        operations.from_full_dataframe(df, lib_dir, match_table)


def test_from_full_dataframe_keeps_the_tuned_solution_when_the_reference_has_no_uid(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A reference win without a SolutionUID names no solution to copy.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        caplog: Pytest fixture capturing the warning.

    Returns:
        None.

    Raises:
        AssertionError: If the GEMM does not keep its tuned solution with a warning.
    """
    lib_dir, match_table = _write_reference_fixture(tmp_path)
    df = pd.DataFrame([_reference_row(16, None)])

    with caplog.at_level("WARNING", logger="GEKO"):
        libs = operations.from_full_dataframe(df, lib_dir, match_table)

    assert "has no SolutionUID; keeping the tuned solution" in caplog.text
    assert libs[0].solutions[0]["StaggerU"] == 0
    assert "SolutionUID" in libs[0].solutions[0]
    assert libs[0].sizes == [[[16, 16, 1, 16], [0, 100.0]]]


def _write_reordered_reference(tmp_path: Path, stored_uids: tuple) -> Path:
    """Write a reference library whose solutions are listed as ``[1, 0]``.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        stored_uids: SolutionUIDs stored on the solutions declaring index 1 and 0.

    Returns:
        A MatchTable mapping ``0u1`` to SolutionIndex 0 and ``0u2`` to 1.

    Raises:
        None.
    """
    reference = tmp_path / "reference.yaml"
    data = [
        None,
        None,
        "gfx950",
        None,
        {"TransposeA": 0, "TransposeB": 0, "DataType": 0, "DestDataType": 0, "ComputeDataType": 0},
        [
            {"SolutionIndex": 1, "SolutionUID": stored_uids[0], "StaggerU": 1},
            {"SolutionIndex": 0, "SolutionUID": stored_uids[1], "StaggerU": 0},
        ],
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 100.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    yaml.safe_dump(data, reference.open("w"), sort_keys=False)
    return _write_match_table(tmp_path, [[str(reference), 0], [str(reference), 1]])


def test_from_full_dataframe_resolves_the_declared_solution_index(tmp_path: Path) -> None:
    """MatchTable's index is the declared SolutionIndex, not a list position.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the solution at list position 0 is copied.
    """
    lib_dir, _ = _write_reference_fixture(tmp_path)
    match_table = _write_reordered_reference(tmp_path, ("0u2", "0u1"))

    libs = operations.from_full_dataframe(
        pd.DataFrame([_reference_row(16, "0u1")]), lib_dir, match_table
    )

    assert libs[0].solutions[0]["StaggerU"] == 0


def test_from_full_dataframe_rejects_a_table_that_disagrees_with_the_stored_uid(
    tmp_path: Path,
) -> None:
    """A stored SolutionUID other than the one the table maps is an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    lib_dir, _ = _write_reference_fixture(tmp_path)
    match_table = _write_reordered_reference(tmp_path, ("0u2", "0u7"))

    with pytest.raises(ValueError, match="SolutionIndex 0 stores SolutionUID 0u7"):
        operations.from_full_dataframe(
            pd.DataFrame([_reference_row(16, "0u1")]), lib_dir, match_table
        )


def test_extract_solutions_resolves_the_declared_solution_index(tmp_path: Path) -> None:
    """With records ordered ``[1, 0]``, each UID extracts the solution declaring its index.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a solution is taken by list position.
    """
    match_table = _write_reordered_reference(tmp_path, ("0u2", "0u1"))
    df = pd.DataFrame([{"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"}])

    libs = operations.extract_solutions(df, match_table)

    assert [s["StaggerU"] for s in libs[0].solutions] == [0]


def test_extract_solutions_rejects_a_table_that_disagrees_with_the_stored_uid(
    tmp_path: Path,
) -> None:
    """A table entry whose solution stores another UID is an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    match_table = _write_reordered_reference(tmp_path, ("0u2", "0u7"))
    df = pd.DataFrame([{"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"}])

    with pytest.raises(ValueError, match="maps UID 1 to it"):
        operations.extract_solutions(df, match_table)


def test_extract_solutions_rejects_an_index_no_solution_declares(tmp_path: Path) -> None:
    """A table entry naming an index that no solution declares is an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` is raised.
    """
    p = _write_library_yaml(tmp_path, "a.yaml")
    match_table = _write_match_table(tmp_path, [[str(p), 3]])
    df = pd.DataFrame([{"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"}])

    with pytest.raises(ValueError, match="has no solution with SolutionIndex 3"):
        operations.extract_solutions(df, match_table)


def test_from_dataframe_reuses_solution_for_multiple_sizes(tmp_path: Path) -> None:
    """Regression test: multiple sizes may map to the same source solution.

    run_search-style selections can include different GEMM sizes that resolve to the
    same source solution index. The generated library should keep one solution and
    reference it from each size mapping.
    """
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()

    data = [
        None,
        None,
        "gfx950",
        None,
        {
            "TransposeA": 0,
            "TransposeB": 0,
            "DataType": 0,
            "DestDataType": 0,
            "ComputeDataType": 0,
        },
        [{"SolutionIndex": 0, "StaggerU": 0}],
        [2, 3, 0, 1],
        [
            [[16, 16, 1, 16], [0, 100.0]],
            [[32, 16, 1, 16], [0, 95.0]],
        ],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    yaml.safe_dump(data, (lib_dir / "a.yaml").open("w"), sort_keys=False)

    df = pd.DataFrame(
        [
            {
                "lib": "a.yaml",
                "M": 16,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
            },
            {
                "lib": "a.yaml",
                "M": 32,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
            },
        ]
    )

    libs = operations.from_dataframe(df, lib_dir)
    assert len(libs) == 1
    assert libs[0].name == "a.yaml"
    assert len(libs[0].sizes) == 2

    # Expected behavior: both sizes should point to the same deduplicated solution.
    assert len(libs[0].solutions) == 1
    assert libs[0].sizes[0][1][0] == 0
    assert libs[0].sizes[1][1][0] == 0


def test_from_full_dataframe_reuses_tuned_solution_for_multiple_sizes(tmp_path: Path) -> None:
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()

    data = [
        None,
        None,
        "gfx950",
        None,
        {
            "TransposeA": 0,
            "TransposeB": 0,
            "DataType": 0,
            "DestDataType": 0,
            "ComputeDataType": 0,
        },
        [{"SolutionIndex": 0, "StaggerU": 0}],
        [2, 3, 0, 1],
        [
            [[16, 16, 1, 16], [0, 100.0]],
            [[32, 16, 1, 16], [0, 95.0]],
        ],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    yaml.safe_dump(data, (lib_dir / "a.yaml").open("w"), sort_keys=False)

    match_table = tmp_path / "MatchTable.yaml"
    yaml.safe_dump({}, match_table.open("w"), sort_keys=False)

    df = pd.DataFrame(
        [
            {
                "lib": "a.yaml",
                "M": 16,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
                "winner": "tuned",
                "solutionUid_reference": "0u1",
            },
            {
                "lib": "a.yaml",
                "M": 32,
                "N": 16,
                "K": 16,
                "batch_count": 1,
                "transA": "N",
                "transB": "N",
                "a_type": "f16_r",
                "b_type": "f16_r",
                "c_type": "f16_r",
                "d_type": "f16_r",
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
                "winner": "tuned",
                "solutionUid_reference": "0u1",
            },
        ]
    )

    libs = operations.from_full_dataframe(df, lib_dir, match_table)

    assert len(libs) == 1
    assert libs[0].name == "a.yaml"
    assert len(libs[0].sizes) == 2
    assert len(libs[0].solutions) == 1
    assert libs[0].sizes[0][1][0] == 0
    assert libs[0].sizes[1][1][0] == 0


def test_extract_solutions_requires_solution_uid(tmp_path: Path) -> None:
    """Results without a ``solutionUid`` column are an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names the column.
    """
    df = pd.DataFrame([{"m": 16}])
    with pytest.raises(ValueError, match="missing the 'solutionUid' column"):
        operations.extract_solutions(df, tmp_path / "MatchTable.yaml")


def test_extract_solutions_rejects_index_only_results(tmp_path: Path) -> None:
    """Results Geko wrote before it recorded UIDs are rejected with what to do.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` says to benchmark again.
    """
    df = pd.DataFrame([{"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionIdx": 7}])
    with pytest.raises(ValueError, match="'solutionIdx'.*must be benchmarked again"):
        operations.extract_solutions(df, tmp_path / "MatchTable.yaml")


def test_extract_solutions_keeps_a_uid_above_2_53_exact_and_the_frame_unchanged(
    tmp_path: Path,
) -> None:
    """A UID above 2^53 next to float columns resolves exactly, and the caller's frame is kept.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the lookup fails, the frame changes, or a second call fails.
    """
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    p = _write_library_yaml(lib_dir, "a.yaml")
    big = 2**53 + 1
    mt = tmp_path / "MatchTable.yaml"
    # The neighbour a float would round to maps elsewhere, so rounding would pick it.
    yaml.safe_dump(
        {encode_solution_uid(big): [str(p), 0], encode_solution_uid(big - 1): ["other.yaml", 0]},
        mt.open("w"),
    )
    df = pd.DataFrame(
        [{"m": 16, "n": 16, "batch_count": 1, "k": 16, "us": 1.5,
          "solutionUid": encode_solution_uid(big)}]
    )
    before = df.copy()

    first = operations.extract_solutions(df, mt)
    pd.testing.assert_frame_equal(df, before)
    second = operations.extract_solutions(df, mt)

    for libs in (first, second):
        assert [lib.name for lib in libs] == ["a.yaml"]
        assert libs[0].sizes == [[[16, 16, 1, 16], [0, 0.0]]]


def test_extract_solutions_happy_path(tmp_path: Path) -> None:
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    p = _write_library_yaml(lib_dir, "a.yaml")

    mt = _write_match_table(tmp_path, [[str(p), 0]])
    df = pd.DataFrame(
        [
            {
                "m": 16,
                "n": 16,
                "batch_count": 1,
                "k": 16,
                "solutionUid": "0u1",
            }
        ]
    )

    libs = operations.extract_solutions(df, mt)
    assert len(libs) == 1
    assert len(libs[0].sizes) == 1


def test_extract_solutions_ignores_measured_gflops(tmp_path: Path) -> None:
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    p = _write_library_yaml(lib_dir, "a.yaml")

    mt = _write_match_table(tmp_path, [[str(p), 0]])
    df = pd.DataFrame(
        [
            {
                "m": 16,
                "n": 16,
                "batch_count": 1,
                "k": 16,
                "solutionUid": "0u1",
                "compute_type": "f32_r",
                "hipblaslt-Gflops": 123.4,
            }
        ]
    )

    libs = operations.extract_solutions(df, mt)
    assert libs[0].sizes[0][0] == [16, 16, 1, 16]
    assert libs[0].sizes[0][1][1] == 0.0

    with pytest.raises(TypeError):
        operations.extract_solutions(df, mt, fill_perf=True)


def test_extract_solutions_float_size_columns(tmp_path: Path) -> None:
    """Float-typed size columns still become integer size dimensions.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a size dimension is not an integer.
    """
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    p = _write_library_yaml(lib_dir, "a.yaml")

    mt = _write_match_table(tmp_path, [[str(p), 0]])
    df = pd.DataFrame(
        [
            {
                "m": 16.0,
                "n": 16.0,
                "batch_count": 1.0,
                "k": 16.0,
                "solutionUid": "0u1",
                "hipblaslt-Gflops": 123.4,
            }
        ]
    )

    libs = operations.extract_solutions(df, mt)
    assert len(libs) == 1
    size, (sol_idx, perf) = libs[0].sizes[0]
    assert size == [16, 16, 1, 16]
    assert all(isinstance(v, int) for v in size)
    assert sol_idx == 0
    assert perf == 0.0


def test_prune_library_missing_hipblaslt_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        operations.prune_library(tmp_path / "missing", _make_min_library())


def test_prune_library_requires_library_type(tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    with pytest.raises(TypeError, match="Must be of type 'Library'"):
        operations.prune_library(hip, base_lib={})


def test_prune_library_requires_sizes(tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_library()
    lib.data[7] = None
    with pytest.raises(ValueError, match="size-solution mappings"):
        operations.prune_library(hip, base_lib=lib)


def test_prune_library_rejects_a_missing_codec_before_benchmarks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing tensilelite package fails before clustering and benchmarks.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the import error is not raised or clustering ran.
    """
    hip = tmp_path / "hip"
    hip.mkdir()
    remove_codec(monkeypatch)
    cluster = MagicMock()
    monkeypatch.setattr(operations._bank, "cluster_solutions", cluster)

    with pytest.raises(ImportError, match="needs the tensilelite package"):
        operations.prune_library(hip, base_lib=_make_min_library(), workdir=tmp_path / "w")
    cluster.assert_not_called()


def test_prune_library_raises_on_cluster_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_library()

    monkeypatch.setattr(operations._bank, "cluster_solutions", lambda *_args, **_kwargs: {"k": {"solutions": lib.solutions, "sizes": lib.sizes}})

    class _FailRunner:
        def __init__(self, **_kwargs):
            return None

        def __call__(self, _workdir):
            return []

    monkeypatch.setattr(operations, "Runner", _FailRunner)

    with pytest.raises(RuntimeError, match="Cluster pruning failed"):
        operations.prune_library(hip, lib, workdir=tmp_path / "w")


def test_prune_library_uses_non_cluster_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_library()

    monkeypatch.setattr(operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(
        operations._bank,
        "min_assigment",
        lambda *_a, **_k: (lib.solutions, lib.sizes),
    )

    class _PassRunner:
        def __init__(self, items, worker_impl, devices, n_slots=1):
            self.items = items
            self.worker_impl = worker_impl
            self.device = devices[0]

        def __call__(self, workdir):
            for item in self.items:
                w = self.worker_impl(item, self.device, 0, None, None)
                w.setup()
                w.run()
                w.teardown()
            return self.items

    monkeypatch.setattr(operations, "Runner", _PassRunner)
    monkeypatch.setattr(operations, "merge_solutions", lambda *_a, **_k: [lib])

    out = operations.prune_library(hip, lib, workdir=tmp_path / "w", cluster=False, devices=[0])
    assert out.name == lib.name


def test_every_prune_run_rebuilds_the_cluster_from_its_current_logic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Each run rebuilds every cluster, and solutions without a UID get one first.

    A build or latency log left by an earlier run may come from other cluster
    logic, such as a replaced solution at the same local index, so nothing of
    it may survive into the next run's build.

    Args:
        monkeypatch: Pytest fixture used to stub the build, benchmark and runner.
        tmp_path: Temporary directory for the working directory.
        caplog: Pytest fixture capturing the warning.

    Returns:
        None.

    Raises:
        AssertionError: If a run reuses a build, or a solution reaches the
            build without a UID.
    """
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_library()
    lib.solutions = [lib.solutions[0], dict(lib.solutions[0], SolutionIndex=1)]
    lib.sizes = [[[16, 16, 1, 16], [0, 0.0]], [[32, 32, 1, 32], [1, 0.0]]]
    builds = []
    built_uids = []

    def _create(_hip: Path, lib_dir: Path, out: Path) -> None:
        """Record a build and the UIDs of its logic, and write a built library.

        Args:
            _hip: Unused hipBLASLt path.
            lib_dir: Logic directory of the cluster.
            out: Build output directory.

        Returns:
            None.

        Raises:
            None.
        """
        stale = Path(out) / "stale"
        builds.append(stale.exists())
        for path in Path(lib_dir).glob("*.yaml"):
            built_uids.append([s.get("SolutionUID") for s in yaml.safe_load(path.read_text())[5]])
        dat = Path(out) / "library" / "gfx942" / "TensileLibrary_lazy_gfx942.dat.zlib"
        dat.parent.mkdir(parents=True, exist_ok=True)
        dat.write_text("built")
        stale.write_text("from this run")

    def _min_assigment(_hip, cluster_lib, cluster_dir, *_a, **_k):
        """Return the cluster unpruned.

        Args:
            _hip: Unused hipBLASLt path.
            cluster_lib: The cluster library.
            cluster_dir: Unused cluster directory.
            *_a: Unused.
            **_k: Unused.

        Returns:
            The cluster's solutions and sizes, unpruned.

        Raises:
            None.
        """
        return cluster_lib.solutions, cluster_lib.sizes

    class _PassRunner:
        def __init__(self, items, worker_impl, devices, n_slots=1):
            self.items = items
            self.worker_impl = worker_impl
            self.device = devices[0]

        def __call__(self, workdir):
            for item in self.items:
                w = self.worker_impl(item, self.device, 0, None, None)
                w.setup()
                w.run()
                w.teardown()
            return self.items

    monkeypatch.setattr(operations, "create", _create)
    monkeypatch.setattr(operations._bank, "min_assigment", _min_assigment)
    monkeypatch.setattr(operations, "Runner", _PassRunner)
    monkeypatch.setattr(operations, "merge_solutions", lambda *_a, **_k: [lib])
    workdir = tmp_path / "w"

    def _prune() -> None:
        """Prune the library without clustering.

        Args:
            None.

        Returns:
            None.

        Raises:
            RuntimeError: If pruning fails.
        """
        operations.prune_library(hip, lib, workdir=workdir, cluster=False, devices=[0])

    with caplog.at_level("WARNING", logger="GEKO"):
        _prune()
    assert "added SolutionUIDs to 2 solutions" in caplog.text
    assert all(uid for uid in built_uids[0]) and len(set(built_uids[0])) == 2
    assert all("SolutionUID" not in s for s in lib.solutions)
    _prune()
    assert builds == [False, False]


def test_prune_library_uses_non_cluster_path_with_dict_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_dict_library()

    monkeypatch.setattr(operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(
        operations._bank,
        "min_assigment",
        lambda *_a, **_k: (lib.solutions, lib.sizes),
    )

    class _PassRunner:
        def __init__(self, items, worker_impl, devices, n_slots=1):
            self.items = items
            self.worker_impl = worker_impl
            self.device = devices[0]

        def __call__(self, workdir):
            for item in self.items:
                w = self.worker_impl(item, self.device, 0, None, None)
                w.setup()
                w.run()
                w.teardown()
            return self.items

    monkeypatch.setattr(operations, "Runner", _PassRunner)
    monkeypatch.setattr(operations, "merge_solutions", lambda *_a, **_k: [lib])

    out = operations.prune_library(hip, lib, workdir=tmp_path / "w", cluster=False, devices=[0])
    assert out.name == lib.name


def test_prune_library_raises_with_error_details(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_library()
    sols = [lib.solutions[0], dict(lib.solutions[0], SolutionIndex=1)]
    sizes = [
        [[16, 16, 1, 16], [0, 0.0]],
        [[32, 32, 1, 32], [1, 0.0]],
    ]

    monkeypatch.setattr(
        operations._bank,
        "cluster_solutions",
        lambda *_args, **_kwargs: {
            (1, 2): {"solutions": sols, "sizes": sizes},
            (3, 4): {"solutions": sols, "sizes": sizes},
        },
    )

    monkeypatch.setattr(operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(
        operations._bank,
        "min_assigment",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    class _PartialRunner:
        def __init__(self, items, worker_impl, devices, n_slots=1):
            self.items = items
            self.worker_impl = worker_impl
            self.device = devices[0]

        def __call__(self, workdir):
            for item in self.items:
                w = self.worker_impl(item, self.device, 0, None, None)
                w.setup()
                w.run()
                w.teardown()
            return []

    monkeypatch.setattr(operations, "Runner", _PartialRunner)

    with pytest.raises(RuntimeError, match="boom"):
        operations.prune_library(hip, lib, workdir=tmp_path / "w")


def test_prune_library_raises_when_merge_returns_multiple(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    lib = _make_min_library()

    monkeypatch.setattr(operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(operations._bank, "min_assigment", lambda *_a, **_k: (lib.solutions, lib.sizes))

    class _PassRunner:
        def __init__(self, items, worker_impl, devices, n_slots=1):
            self.items = items
            self.worker_impl = worker_impl
            self.device = devices[0]

        def __call__(self, workdir):
            for item in self.items:
                w = self.worker_impl(item, self.device, 0, None, None)
                w.setup()
                w.run()
                w.teardown()
            return self.items

    monkeypatch.setattr(operations, "Runner", _PassRunner)
    monkeypatch.setattr(operations, "merge_solutions", lambda *_a, **_k: [lib, lib])

    with pytest.raises(RuntimeError, match="Found 2 libraries"):
        operations.prune_library(hip, lib, workdir=tmp_path / "w", cluster=False, devices=[0])


# ---------------------------------------------------------------------------
# normalize tests
# ---------------------------------------------------------------------------

def _make_tensile_mocks(calls: dict):
    """Return (sys.modules patch dict, mock modules) for tensilelite imports."""
    tensile_mod = types.ModuleType("tensilelite")
    library_io_mod = types.ModuleType("tensilelite.LibraryIO")
    custom_yaml_mod = types.ModuleType("tensilelite.CustomYamlLoader")
    merge_lib_mod = types.ModuleType("tensilelite.merge_library")

    def _load_yaml_stream(path, loader):
        calls["load"] = path
        return [None, None, "gfx950"]  # must be a list – function validates this

    def _convert_to_dict(data, path):
        calls["convert"] = path
        return {"converted": True}

    def _normalize_dict(data):
        calls["normalize"] = data

    def _write_yaml(path, data, **kwargs):
        calls["write"] = (path, data)

    library_io_mod.writeYAML = _write_yaml
    custom_yaml_mod.load_yaml_stream = _load_yaml_stream
    merge_lib_mod.convertToDict = _convert_to_dict
    merge_lib_mod.normalizeDictLibraryLayout = _normalize_dict
    tensile_mod.LibraryIO = library_io_mod

    patch = {
        "tensilelite": tensile_mod,
        "tensilelite.LibraryIO": library_io_mod,
        "tensilelite.CustomYamlLoader": custom_yaml_mod,
        "tensilelite.merge_library": merge_lib_mod,
    }
    return patch


def test_normalize_raises_if_library_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Library path not found"):
        operations.normalize(tmp_path / "missing.yaml", tmp_path / "out.yaml")


def test_normalize_raises_if_hipblaslt_path_not_found(tmp_path: Path) -> None:
    lib = tmp_path / "lib.yaml"
    lib.touch()
    with pytest.raises(FileNotFoundError, match="hipBLASLt path not found"):
        operations.normalize(lib, tmp_path / "out.yaml", hipblaslt_path=tmp_path / "missing")


def test_normalize_raises_if_data_not_list(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib = tmp_path / "lib.yaml"
    lib.touch()

    calls: dict = {}
    mocks = _make_tensile_mocks(calls)
    # Override load to return a non-list (dict format is unsupported as input)
    mocks["tensilelite.CustomYamlLoader"].load_yaml_stream = lambda *_a, **_k: {"dict": "format"}
    for mod_name, mod in mocks.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    with pytest.raises(ValueError, match="not in list format"):
        operations.normalize(lib, tmp_path / "out.yaml")


def test_normalize_calls_tensile_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    lib = tmp_path / "lib.yaml"
    yaml.safe_dump([None, None, "gfx950"], lib.open("w"))
    out = tmp_path / "out.yaml"

    calls: dict = {}
    for mod_name, mod in _make_tensile_mocks(calls).items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    operations.normalize(lib, out)

    assert calls["load"] == lib
    assert calls["convert"] == str(lib)
    assert calls["normalize"] == {"converted": True}
    assert calls["write"] == (str(out), {"converted": True})


def test_normalize_appends_tensile_to_sys_path_when_hipblaslt_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = tmp_path / "lib.yaml"
    lib.touch()
    hip = tmp_path / "hip"
    hip.mkdir()
    expected = str(hip / "tensilelite")

    calls: dict = {}
    for mod_name, mod in _make_tensile_mocks(calls).items():
        monkeypatch.setitem(sys.modules, mod_name, mod)

    original_path = list(sys.path)
    operations.normalize(lib, tmp_path / "out.yaml", hipblaslt_path=hip)

    assert expected in sys.path
    # cleanup to avoid polluting other tests
    if expected not in original_path:
        sys.path.remove(expected)


# ---------------------------------------------------------------------------
# Helpers for default_solution mismatch tests
# ---------------------------------------------------------------------------

def _write_library_yaml_with_default(path: Path, lib_name: str, default_solution) -> Path:
    """Write a minimal library YAML, optionally setting DefaultSolution (index 12)."""
    data = [
        None,
        None,
        "gfx950",
        None,
        {
            "TransposeA": 0,
            "TransposeB": 0,
            "DataType": 0,
            "DestDataType": 0,
            "ComputeDataType": 0,
        },
        [{"SolutionIndex": 0, "StaggerU": 0}],
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 100.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
        default_solution,  # index 12 – DefaultSolution
    ]
    p = path / lib_name
    yaml.safe_dump(data, p.open("w"), sort_keys=False)
    return p


# ---------------------------------------------------------------------------
# merge_solutions – default_solution mismatch checks (line 181)
# ---------------------------------------------------------------------------

def test_merge_solutions_raises_on_default_solution_mismatch(tmp_path: Path) -> None:
    ldir1 = tmp_path / "b1" / "3_LibraryLogic"
    ldir2 = tmp_path / "b2" / "3_LibraryLogic"
    ldir1.mkdir(parents=True)
    ldir2.mkdir(parents=True)
    _write_library_yaml_with_default(ldir1, "x.yaml", {"StaggerU": 0})
    _write_library_yaml_with_default(ldir2, "x.yaml", {"StaggerU": 1})

    with pytest.raises(NotImplementedError, match="Default solution mismatch"):
        operations.merge_solutions(tmp_path, epilogues=False)


def test_merge_solutions_ok_with_matching_default_solution(tmp_path: Path) -> None:
    ldir1 = tmp_path / "b1" / "3_LibraryLogic"
    ldir2 = tmp_path / "b2" / "3_LibraryLogic"
    ldir1.mkdir(parents=True)
    ldir2.mkdir(parents=True)
    _write_library_yaml_with_default(ldir1, "x.yaml", {"StaggerU": 0})
    _write_library_yaml_with_default(ldir2, "x.yaml", {"StaggerU": 0})

    merged = operations.merge_solutions(tmp_path, epilogues=False)
    assert len(merged) == 1


def test_merge_solutions_ok_when_both_default_solution_none(tmp_path: Path) -> None:
    ldir1 = tmp_path / "b1" / "3_LibraryLogic"
    ldir2 = tmp_path / "b2" / "3_LibraryLogic"
    ldir1.mkdir(parents=True)
    ldir2.mkdir(parents=True)
    _write_library_yaml_with_default(ldir1, "x.yaml", None)
    _write_library_yaml_with_default(ldir2, "x.yaml", None)

    merged = operations.merge_solutions(tmp_path, epilogues=False)
    assert len(merged) == 1


# ---------------------------------------------------------------------------
# extract_solutions – default_solution mismatch checks (line 268)
# ---------------------------------------------------------------------------

def test_extract_solutions_raises_on_default_solution_mismatch(tmp_path: Path) -> None:
    lib_dir1 = tmp_path / "libs1"
    lib_dir2 = tmp_path / "libs2"
    lib_dir1.mkdir()
    lib_dir2.mkdir()
    p1 = _write_library_yaml_with_default(lib_dir1, "a.yaml", {"StaggerU": 0})
    p2 = _write_library_yaml_with_default(lib_dir2, "a.yaml", {"StaggerU": 1})

    # Two match-table entries pointing to different paths but same filename
    mt = _write_match_table(tmp_path, [[str(p1), 0], [str(p2), 0]])
    df = pd.DataFrame(
        [
            {"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"},
            {"m": 32, "n": 32, "batch_count": 1, "k": 32, "solutionUid": "0u2"},
        ]
    )

    with pytest.raises(NotImplementedError, match="Default solution mismatch"):
        operations.extract_solutions(df, mt)


def test_extract_solutions_falls_back_on_default_solution_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the external-merge fallback when a hipBLASLt path is supplied.

    Args:
        tmp_path (Path): Temporary test directory.
        monkeypatch (pytest.MonkeyPatch): Fixture used to replace the external merger.

    Returns:
        None.

    Raises:
        AssertionError: If the fallback is not called or loses an exact-logic row.
    """
    lib_dir1 = tmp_path / "libs1"
    lib_dir2 = tmp_path / "libs2"
    lib_dir1.mkdir()
    lib_dir2.mkdir()
    p1 = _write_library_yaml_with_default(lib_dir1, "a.yaml", {"StaggerU": 0})
    p2 = _write_library_yaml_with_default(lib_dir2, "a.yaml", {"StaggerU": 1})
    mt = _write_match_table(tmp_path, [[str(p1), 0], [str(p2), 0]])
    df = pd.DataFrame(
        [
            {"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"},
            {"m": 32, "n": 32, "batch_count": 1, "k": 32, "solutionUid": "0u2"},
        ]
    )
    calls: list[Path] = []

    def _fake_external_merge(
        hipblaslt_path: str | Path,
        original: Library,
        incremental: Library,
    ) -> Library:
        """Combine extracted test libraries while recording fallback use.

        Args:
            hipblaslt_path (str | Path): Supplied hipBLASLt path.
            original (Library): First extracted library.
            incremental (Library): Second extracted library.

        Returns:
            Library: Combined test library.

        Raises:
            None.
        """
        calls.append(Path(hipblaslt_path))
        operations._reindex_and_append(original, incremental)
        original.default_solution = incremental.default_solution
        return original

    monkeypatch.setattr(
        operations,
        "_merge_extracted_libraries",
        _fake_external_merge,
    )

    hipblaslt_path = tmp_path / "hipblaslt"
    libs = operations.extract_solutions(
        df,
        mt,
        hipblaslt_path=hipblaslt_path,
    )

    assert calls == [hipblaslt_path]
    assert len(libs) == 1
    assert len(libs[0].solutions) == 2
    assert len(libs[0].sizes) == 2


def test_extract_solutions_ok_with_matching_default_solution(tmp_path: Path) -> None:
    lib_dir1 = tmp_path / "libs1"
    lib_dir2 = tmp_path / "libs2"
    lib_dir1.mkdir()
    lib_dir2.mkdir()
    p1 = _write_library_yaml_with_default(lib_dir1, "a.yaml", {"StaggerU": 0})
    p2 = _write_library_yaml_with_default(lib_dir2, "a.yaml", {"StaggerU": 0})

    mt = _write_match_table(tmp_path, [[str(p1), 0], [str(p2), 0]])
    df = pd.DataFrame(
        [
            {"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"},
            {"m": 32, "n": 32, "batch_count": 1, "k": 32, "solutionUid": "0u2"},
        ]
    )

    libs = operations.extract_solutions(df, mt)
    assert len(libs) == 1
    assert [sol["SolutionIndex"] for sol in libs[0].solutions] == [0, 1]
    assert [size[1][0] for size in libs[0].sizes] == [0, 1]


def test_extract_solutions_ok_when_both_default_solution_none(tmp_path: Path) -> None:
    lib_dir1 = tmp_path / "libs1"
    lib_dir2 = tmp_path / "libs2"
    lib_dir1.mkdir()
    lib_dir2.mkdir()
    p1 = _write_library_yaml_with_default(lib_dir1, "a.yaml", None)
    p2 = _write_library_yaml_with_default(lib_dir2, "a.yaml", None)

    mt = _write_match_table(tmp_path, [[str(p1), 0], [str(p2), 0]])
    df = pd.DataFrame(
        [
            {"m": 16, "n": 16, "batch_count": 1, "k": 16, "solutionUid": "0u1"},
            {"m": 32, "n": 32, "batch_count": 1, "k": 32, "solutionUid": "0u2"},
        ]
    )

    libs = operations.extract_solutions(df, mt)
    assert len(libs) == 1
