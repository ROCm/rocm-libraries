# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for SolutionUID assignment through the installed tensilelite codec."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from geko.library.uid_uniqueness import (
    assign_fresh_solution_uids,
    claim_unique_solution_uids,
    fill_missing_logic_uids,
    fill_missing_solution_uids,
)
from tests.uid_codec import install_codec, remove_codec


def test_fill_missing_solution_uids_keeps_stored_uids(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Only a solution without a UID gets one, never the value a later solution stores.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        caplog: Pytest fixture capturing the warning.

    Returns:
        None.

    Raises:
        AssertionError: If a stored UID changes or the filled one collides.
    """
    install_codec(monkeypatch)
    library = SimpleNamespace(solutions=[{}, {"SolutionUID": "0u1"}])

    with caplog.at_level("WARNING", logger="GEKO"):
        assert fill_missing_solution_uids([library], "lib.yaml") == 1

    assert [s["SolutionUID"] for s in library.solutions] == ["0u2", "0u1"]
    assert "lib.yaml: added SolutionUIDs to 1 solutions" in caplog.text


def test_fill_missing_solution_uids_does_nothing_when_every_solution_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A library whose solutions all have UIDs does not need the codec.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the codec is imported or a UID changes.
    """
    remove_codec(monkeypatch)
    library = SimpleNamespace(solutions=[{"SolutionUID": "0u1"}])

    assert fill_missing_solution_uids([library], "lib.yaml") == 0
    assert library.solutions == [{"SolutionUID": "0u1"}]


def _write_logic(path: Path, solutions: list) -> str:
    """Write a list-format logic file with the given solutions.

    Args:
        path: The file.
        solutions: Solution dicts.

    Returns:
        The written text.

    Raises:
        OSError: If the file cannot be written.
    """
    data = [
        {"MinimumRequiredVersion": "5.0.0"},
        "aquavanjaram",
        "gfx950",
        [{"Architecture": "gfx950"}],
        {"DataType": 4},
        solutions,
        [2, 3, 0, 1],
        [[[16, 16, 1, 16], [0, 1.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
    ]
    text = yaml.safe_dump(data, sort_keys=False)
    path.write_text(text)
    return text


def test_fill_missing_logic_uids_backs_up_and_fills_only_the_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file with a solution without a UID is backed up once, then filled.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        caplog: Pytest fixture capturing the warning.

    Returns:
        None.

    Raises:
        AssertionError: If the backup differs from the original, a stored
            UID changes, a complete file is touched, or a backup is overwritten.
    """
    pytest.importorskip("tensilelite.TensileGenerateUID")
    logic = tmp_path / "sub" / "a.yaml"
    logic.parent.mkdir()
    original = _write_logic(
        logic,
        [
            {"SolutionIndex": 0, "SolutionNameMin": "s0", "SolutionUID": "0u7"},
            {"SolutionIndex": 1, "SolutionNameMin": "s1"},
        ],
    )
    complete = tmp_path / "b.yaml"
    complete_text = _write_logic(
        complete, [{"SolutionIndex": 0, "SolutionNameMin": "s0", "SolutionUID": "0u8"}]
    )

    with caplog.at_level("WARNING", logger="GEKO"):
        added = fill_missing_logic_uids(tmp_path)

    assert added == {logic: 1}
    assert (tmp_path / "sub" / "a.yaml.bak").read_text() == original
    uids = [s.get("SolutionUID") for s in yaml.safe_load(logic.read_text())[5]]
    assert uids[0] == "0u7"
    assert uids[1] and uids[1] not in ("0u7", "0u8")
    assert complete.read_text() == complete_text
    assert not (tmp_path / "b.yaml.bak").exists()
    assert "added 1 missing SolutionUIDs" in caplog.text

    _write_logic(logic, [{"SolutionIndex": 0, "SolutionNameMin": "s0"}])
    assert fill_missing_logic_uids(tmp_path) == {logic: 1}
    assert (tmp_path / "sub" / "a.yaml.bak").read_text() == original
    assert fill_missing_logic_uids(tmp_path) == {}


def test_fill_missing_logic_uids_rejects_a_missing_directory(tmp_path: Path) -> None:
    """A logic directory that does not exist is an error.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``FileNotFoundError`` is raised.
    """
    with pytest.raises(FileNotFoundError, match="Logic directory not found"):
        fill_missing_logic_uids(tmp_path / "missing")


def test_fill_missing_logic_uids_rejects_a_missing_tensilelite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without tensilelite the files cannot be filled, and none is changed.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ImportError`` is raised or a backup is written.
    """
    monkeypatch.setitem(sys.modules, "tensilelite", None)
    _write_logic(tmp_path / "a.yaml", [{"SolutionIndex": 0}])

    with pytest.raises(ImportError, match="Filling missing SolutionUIDs needs"):
        fill_missing_logic_uids(tmp_path)
    assert not (tmp_path / "a.yaml.bak").exists()


def test_fill_missing_logic_uids_needs_no_tensilelite_when_nothing_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A directory whose solutions all have a UID, or that has none, is left alone.

    Geko's CI installs no ``tensilelite``, and a reference whose logic names
    every solution does not need it.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If ``tensilelite`` is imported or a file is touched.
    """
    monkeypatch.setitem(sys.modules, "tensilelite", None)
    assert fill_missing_logic_uids(tmp_path) == {}

    complete = tmp_path / "a.yaml"
    text = _write_logic(complete, [{"SolutionIndex": 0, "SolutionUID": "0u7"}])
    quoted = tmp_path / "b.yaml"
    quoted.write_text("- \"SolutionIndex\": 0\n  'SolutionUID': 0u8\n")

    assert fill_missing_logic_uids(tmp_path) == {}
    assert complete.read_text() == text
    assert not list(tmp_path.glob("*.bak"))


def test_assign_fresh_solution_uids_skips_an_empty_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty library list does not import the codec.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a UID is reported as assigned.
    """
    remove_codec(monkeypatch)

    assert assign_fresh_solution_uids([]) == 0
    assert assign_fresh_solution_uids([SimpleNamespace(solutions=[])]) == 0


def test_assign_fresh_solution_uids_rejects_a_missing_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing tensilelite package fails before any UID is removed.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the import error is not raised or the UID changed.
    """
    remove_codec(monkeypatch)
    library = SimpleNamespace(solutions=[{"SolutionUID": "0u5"}])

    with pytest.raises(ImportError, match="needs the tensilelite package"):
        assign_fresh_solution_uids([library])
    assert library.solutions == [{"SolutionUID": "0u5"}]


def test_assign_fresh_solution_uids_uses_the_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every solution loses its source UID and gets one shared-draw UID.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a source UID survives or two solutions share a UID.
    """
    install_codec(monkeypatch)
    first = SimpleNamespace(solutions=[{"SolutionUID": "0u5"}, {}])
    second = SimpleNamespace(solutions=[{"SolutionUID": "0u5"}])

    assert assign_fresh_solution_uids([first, second]) == 3
    assert [s["SolutionUID"] for s in first.solutions + second.solutions] == [
        "0u1",
        "0u2",
        "0u3",
    ]


def test_claim_unique_solution_uids_skips_an_empty_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty library list does not import the codec.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a UID is reported as changed.
    """
    remove_codec(monkeypatch)

    assert claim_unique_solution_uids([]) == 0
    assert claim_unique_solution_uids([SimpleNamespace(solutions=[])]) == 0


def test_claim_unique_solution_uids_rejects_a_missing_codec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing tensilelite package fails before any UID changes.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the import error is not raised or a UID changed.
    """
    remove_codec(monkeypatch)
    library = SimpleNamespace(solutions=[{"SolutionUID": "0u5"}, {"SolutionUID": "0u5"}])

    with pytest.raises(ImportError, match="needs the tensilelite package"):
        claim_unique_solution_uids([library])
    assert library.solutions == [{"SolutionUID": "0u5"}, {"SolutionUID": "0u5"}]


def test_claim_unique_solution_uids_keeps_unique_and_replaces_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unique UIDs survive; repeated, zero, and missing ones are drawn across libraries.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a unique UID changes, a bad one is kept, or the
            count is wrong.
    """
    install_codec(monkeypatch)
    first = SimpleNamespace(solutions=[{"SolutionUID": "0u5"}, {"SolutionUID": "0u7"}])
    second = SimpleNamespace(
        solutions=[{"SolutionUID": "0u5"}, {"SolutionUID": "0u0"}, {}, {"SolutionUID": "0u9"}]
    )

    assert claim_unique_solution_uids([first, second]) == 3
    assert [s["SolutionUID"] for s in first.solutions + second.solutions] == [
        "0u5",
        "0u7",
        "0u1",
        "0u2",
        "0u3",
        "0u9",
    ]
