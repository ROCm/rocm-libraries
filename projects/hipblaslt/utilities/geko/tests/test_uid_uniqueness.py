# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for SolutionUID assignment through the installed tensilelite codec."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from geko.library.uid_uniqueness import assign_fresh_solution_uids, claim_unique_solution_uids
from tests.uid_codec import install_codec, remove_codec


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


def test_assign_fresh_solution_uids_keeps_solutions_that_differ_only_in_xcc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The UID is drawn per solution, not derived from its kernel, so XCC variants get distinct UIDs.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If an XCC variant is skipped or shares a UID.
    """
    install_codec(monkeypatch)
    variants = [{"DepthU": 128, "WorkGroupMappingXCC": xcc} for xcc in (-1, 1, 2, 4, 8)]
    library = SimpleNamespace(solutions=variants)

    assert assign_fresh_solution_uids([library]) == 5
    assert len({s["SolutionUID"] for s in library.solutions}) == 5
    assert [s["WorkGroupMappingXCC"] for s in library.solutions] == [-1, 1, 2, 4, 8]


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
