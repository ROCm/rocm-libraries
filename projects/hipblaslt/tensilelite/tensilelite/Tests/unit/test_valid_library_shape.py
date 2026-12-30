# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Hermetic tests for the file-level shape checks of one logic library."""

import copy
from typing import Any

import pytest

import tensilelite.logic.valid_library_shape as shape
import tensilelite.logic.valid_logic_change as change

pytestmark = pytest.mark.unit

_LOGIC = change._LOGIC_MARK


def _rel(folder: str) -> str:
    """Return a repository-relative logic path in one library-type folder.

    Args:
        folder: Library-type folder name.

    Returns:
        The posix path.

    Raises:
        None.
    """
    return f"projects/hipblaslt/library/{_LOGIC}gfx950/{folder}/a.yaml"


def _library(kind: str = "Equality") -> dict[str, Any]:
    """Build a dict library of one tuning mode.

    Args:
        kind: ``LibraryType`` value.

    Returns:
        A library with every root key a matching table needs.

    Raises:
        None.
    """
    return {
        "MinimumRequiredVersion": "5.0.0",
        "ScheduleName": "gfx950",
        "ArchitectureName": "gfx950",
        "ProblemType": {"OperationType": "GEMM"},
        "Solutions": [{"SolutionIndex": 0}, {"SolutionIndex": 1}],
        "IndexOrder": [0, 1],
        "ExactLogic": [[[16, 16, 1, 16], [0, 0.5]], [[32, 16, 1, 16], [1, 0.5]]],
        "LibraryType": kind,
    }


def test_library_type_reads_both_formats() -> None:
    """The mode comes from ``LibraryType`` or from list index 11.

    Returns:
        None.

    Raises:
        AssertionError: If a mode is read wrongly.
    """
    assert shape.library_type(_library("GridBased")) == "GridBased"
    assert shape.library_type([None] * 11 + ["Equality"]) == "Equality"
    assert shape.library_type([None] * 3) == ""
    assert shape.library_type("text") == ""
    in_memory = {"LibraryType": "Matching", "Library": {"distance": "GridBased"}}
    assert shape.library_type(in_memory) == "GridBased"
    assert shape.library_type({"LibraryType": "Matching"}) == ""


def test_complete_dict_library_has_no_structure_error() -> None:
    """A library with every root key passes, and a list document is not checked.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    assert shape.dict_structure_errors(_library()) == []
    assert shape.dict_structure_errors([None] * 12) == []


@pytest.mark.parametrize("key", list(shape.REQUIRED_ROOT_KEYS) + list(shape.MATCHING_ROOT_KEYS))
def test_missing_root_key_is_named(key: str) -> None:
    """Every key ``parseLibraryLogicData`` reads is required.

    Args:
        key: The key to remove.

    Returns:
        None.

    Raises:
        AssertionError: If the missing key is not named.
    """
    data = _library()
    del data[key]
    errors = shape.dict_structure_errors(data)
    assert len(errors) == 1 and key in errors[0]


def test_empty_values_count_as_missing_except_for_the_size_table() -> None:
    """An empty ``ProblemType`` is missing; empty sizes and no solutions are not.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    data = _library()
    data["ProblemType"] = {}
    assert "ProblemType" in shape.dict_structure_errors(data)[0]
    data = _library()
    data["ExactLogic"] = None
    data["Solutions"] = []
    assert shape.dict_structure_errors(data) == []


def test_prediction_and_freesize_do_not_need_a_size_table() -> None:
    """Only matching tables need ``IndexOrder`` and ``ExactLogic``.

    Returns:
        None.

    Raises:
        AssertionError: If a Prediction library is rejected.
    """
    data = _library("Prediction")
    del data["IndexOrder"], data["ExactLogic"]
    assert shape.dict_structure_errors(data) == []


@pytest.mark.parametrize(
    ("kind", "folder"),
    [
        ("Equality", "Equality"),
        ("GridBased", "GridBased"),
        ("Prediction", "Origami"),
        ("Prediction", "Origami_nta4"),
        ("Prediction", "StreamK"),
        ("FreeSize", "FreeSize"),
        ("MLPClassification", "MLPNet"),
    ],
)
def test_library_type_in_its_folder_passes(kind: str, folder: str) -> None:
    """Each mode passes in the folder that holds it.

    Args:
        kind: ``LibraryType`` value.
        folder: Folder name.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    assert shape.library_type_folder_errors(_library(kind), _rel(folder)) == []


@pytest.mark.parametrize(
    ("kind", "folder", "text"),
    [
        ("Equality", "GridBased", "failed to match YAML LibraryType"),
        ("GridBased", "Equality", "failed to match YAML LibraryType"),
        ("Prediction", "GridBased", "Prediction belongs in an Origami folder"),
        ("Prediction", "Equality", "failed to match YAML LibraryType"),
        ("Equality", "Origami", "holds only Prediction"),
        ("GridBased", "Origami_ntb4", "holds only Prediction"),
    ],
)
def test_library_type_in_the_wrong_folder_fails(kind: str, folder: str, text: str) -> None:
    """A mode in another mode's folder is rejected with a readable message.

    Args:
        kind: ``LibraryType`` value.
        folder: Folder name.
        text: Text the message must contain.

    Returns:
        None.

    Raises:
        AssertionError: If the file passes or the message is wrong.
    """
    errors = shape.library_type_folder_errors(_library(kind), _rel(folder))
    assert any(text in error for error in errors)
    assert all("\n" not in error and "[Error]" not in error for error in errors)


def test_folder_check_leaves_a_missing_type_to_the_structure_check() -> None:
    """No ``LibraryType`` means no folder verdict.

    Returns:
        None.

    Raises:
        AssertionError: If a folder error is reported.
    """
    data = _library()
    del data["LibraryType"]
    assert shape.library_type_folder_errors(data, _rel("Equality")) == []


def test_unique_indices_that_exact_logic_can_resolve_pass() -> None:
    """A consistent library has no index error.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    assert shape.solution_index_errors(_library()) == []


def test_repeated_index_and_dangling_row_are_reported() -> None:
    """A repeated ``SolutionIndex`` and a row naming a missing one both fail.

    Returns:
        None.

    Raises:
        AssertionError: If either is missed.
    """
    data = _library()
    data["Solutions"][1]["SolutionIndex"] = 0
    data["ExactLogic"].append([[48, 16, 1, 16], [7, 0.5]])
    errors = shape.solution_index_errors(data)
    assert "SolutionIndex 0 is used by 2 solutions." in errors
    assert "ExactLogic refers to SolutionIndex 7, which no solution has." in errors


def test_rows_are_not_compared_when_a_solution_has_no_index() -> None:
    """Without an index on every solution only repeats are checked.

    Returns:
        None.

    Raises:
        AssertionError: If a dangling row is reported.
    """
    data = _library()
    del data["Solutions"][1]["SolutionIndex"]
    data["ExactLogic"].append([[48, 16, 1, 16], [7, 0.5]])
    assert shape.solution_index_errors(data) == []
    assert shape.solution_index_errors(_library() | {"Solutions": []}) == []


def test_non_list_exact_logic_and_malformed_rows_are_skipped() -> None:
    """A table of the wrong shape is ignored rather than crashing.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    data = _library()
    data["ExactLogic"] = "text"
    assert shape.solution_index_errors(data) == []
    data["ExactLogic"] = [["short"], [[16], "x"], [[16], [0, 0.5]]]
    assert shape.solution_index_errors(data) == []


def test_library_shape_errors_collects_every_check() -> None:
    """The combined check returns the messages of every check, in order.

    Returns:
        None.

    Raises:
        AssertionError: If a check is skipped.
    """
    data = _library("Equality")
    del data["ProblemType"]
    data["Solutions"][1]["SolutionIndex"] = 0
    errors = shape.library_shape_errors(data, _rel("GridBased"))
    assert len(errors) == 4
    assert errors[0].startswith("Dict library is missing")
    assert "failed to match YAML LibraryType" in errors[1]
    assert "used by 2 solutions" in errors[2] and "refers to SolutionIndex 1" in errors[3]


def test_an_edit_reports_only_the_shape_errors_it_adds() -> None:
    """A problem already in the base revision does not fail the edit; a new one does.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    rel = _rel("GridBased")
    base = _library("Equality")
    broken_before = copy.deepcopy(base)
    assert any("failed to match" in e for e in change.logic_change_errors(rel, base, None, True))
    assert not any("failed to match" in e for e in change.logic_change_errors(rel, broken_before, base, False))
    worse = copy.deepcopy(base)
    del worse["ArchitectureName"]
    assert any("missing ArchitectureName" in e for e in change.logic_change_errors(rel, worse, base, False))


def test_library_type_must_be_one_the_builder_knows() -> None:
    """Every known mode passes; an unknown or missing one is reported or left alone.

    Returns:
        None.

    Raises:
        AssertionError: If a mode is judged wrongly.
    """
    for kind in shape.KNOWN_LIBRARY_TYPES:
        assert shape.library_type_errors(_library(kind)) == []
    assert shape.library_type_errors(_library("Equalty")) == [
        "LibraryType Equalty is not one of " + ", ".join(shape.KNOWN_LIBRARY_TYPES) + "."
    ]
    assert shape.library_type_errors({}) == []


def test_equality_and_gridbased_need_size_rows() -> None:
    """An empty ExactLogic fails in a size-table library and nowhere else.

    Returns:
        None.

    Raises:
        AssertionError: If an empty table passes or another mode is flagged.
    """
    assert shape.size_table_errors(_library("Equality")) == []
    for kind in ("Equality", "GridBased"):
        empty = _library(kind)
        empty["ExactLogic"] = []
        assert shape.size_table_errors(empty) == [f"{kind} library has an empty ExactLogic."]
    empty = _library("Prediction")
    empty["ExactLogic"] = []
    assert shape.size_table_errors(empty) == []
    missing = _library("Equality")
    del missing["ExactLogic"]
    assert shape.size_table_errors(missing) == []
    listed = [None] * 12
    listed[11], listed[7] = "GridBased", []
    assert shape.size_table_errors(listed)
    assert shape.library_shape_errors(listed, _rel("GridBased"))
