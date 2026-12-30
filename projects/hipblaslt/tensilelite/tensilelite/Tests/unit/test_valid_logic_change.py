# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Hermetic tests for logic changes compared with a base revision.

The files live under ``tmp_path`` and are written with
``LibraryIO.writeLogicYAML``, so they have the layout the generator tools
write. Nothing here reads the shipped corpus.
"""

import copy
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from tensilelite import LibraryIO
import tensilelite.logic.valid_logic_change as change

pytestmark = pytest.mark.unit

_LOGIC = change._LOGIC_MARK


def _solution(index: int, uid: str, **params: Any) -> dict[str, Any]:
    """Build one dict-format solution with the identifying keys.

    Args:
        index: ``SolutionIndex``.
        uid: ``SolutionUID``.
        **params: Extra solution parameters.

    Returns:
        The solution mapping.

    Raises:
        None.
    """
    return {
        "SolutionIndex": index,
        "SolutionUID": uid,
        "KernelNameMin": f"K{index}",
        "SolutionNameMin": f"S{index}",
        **params,
    }


def _library(solutions: list[dict[str, Any]], rows: Optional[list] = None) -> dict[str, Any]:
    """Build a small dict-format library.

    Args:
        solutions: The solutions.
        rows: ``ExactLogic`` rows. One good row per solution when omitted.

    Returns:
        The library mapping.

    Raises:
        None.
    """
    if rows is None:
        rows = [[[16 * (i + 1), 16, 1, 16], [s["SolutionIndex"], 0.0]] for i, s in enumerate(solutions)]
    return {
        "MinimumRequiredVersion": "5.0.0",
        "ScheduleName": "gfx950",
        "ArchitectureName": "gfx950",
        "ProblemType": {"OperationType": "GEMM"},
        "DefaultSolution": {"Param": 1},
        "Solutions": solutions,
        "IndexOrder": [0, 1, 2],
        "ExactLogic": rows,
        "LibraryType": "Equality",
    }


def _list_library(solutions: list[dict[str, Any]]) -> list[Any]:
    """Build a small list-format library.

    Args:
        solutions: The solutions.

    Returns:
        The legacy list document with the solutions at index 5.

    Raises:
        None.
    """
    return [
        {"MinimumRequiredVersion": "5.0.0"},
        "gfx950",
        "gfx950",
        ["Device"],
        {"OperationType": "GEMM"},
        solutions,
        [0, 1, 2],
        [[[16, 16, 1, 16], [0, 0.0]]],
        None,
        None,
        "DeviceEfficiency",
        "Equality",
        {"Param": 1},
    ]


def _write(path: Path, data: Any) -> str:
    """Write a logic file with the generator's writer and return its text.

    Args:
        path: Output path.
        data: Dict- or list-format logic.

    Returns:
        The file text.

    Raises:
        OSError: If the file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    LibraryIO.writeLogicYAML(str(path), data)
    return path.read_text(encoding="utf-8")


def _run(tmp_path: Path, new: Any, base: Any = None, name: str = "a.yaml") -> list[str]:
    """Check one changed file against an optional base revision.

    Args:
        tmp_path: Temporary repository root.
        new: The changed file's data.
        base: The base revision's data, or None for a new file.
        name: File name.

    Returns:
        Error lines from ``check_changed_logic``.

    Raises:
        OSError: If a file cannot be written.
    """
    rel = f"projects/hipblaslt/library/{_LOGIC}gfx950/Equality/{name}"
    _write(tmp_path / rel, new)
    base_text = _write(tmp_path / "base" / name, base) if base is not None else None
    listed = tmp_path / "changed.txt"
    listed.write_text(rel + "\n", encoding="utf-8")
    return change.check_changed_logic(tmp_path, listed, lambda path: base_text)


def _good() -> dict[str, Any]:
    """Return a library that passes every check.

    Returns:
        A dict-format library with two solutions.

    Raises:
        None.
    """
    return _library([_solution(0, "0uA"), _solution(1, "0uB")])


def test_unchanged_good_file_passes(tmp_path: Path) -> None:
    """A file identical to its base revision has no error.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    assert _run(tmp_path, _good(), _good()) == []


def test_new_list_file_fails_and_edited_list_file_passes(tmp_path: Path) -> None:
    """A new list file is rejected; an edited one keeps its format.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    solutions = [_solution(0, "0uA")]
    assert "List-format library logic was added" in " ".join(_run(tmp_path, _list_library(solutions)))
    assert _run(tmp_path, _list_library(solutions), _list_library(solutions)) == []


def test_dict_to_list_format_change_fails(tmp_path: Path) -> None:
    """An edited file may not change from dict to list format.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the change is accepted.
    """
    solutions = [_solution(0, "0uA")]
    errors = _run(tmp_path, _list_library(solutions), _library(solutions))
    assert any("changed from dict format to list format" in error for error in errors)


def test_list_to_dict_conversion_passes(tmp_path: Path) -> None:
    """A list file converted to dict format passes every check.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the conversion is reported.
    """
    solutions = [_solution(0, "0uA")]
    assert _run(tmp_path, _library(solutions), _list_library(solutions)) == []
    assert change.format_errors(_library(solutions), _list_library(solutions), False) == []


def test_dict_solution_keys_out_of_order_fail_only_when_the_change_causes_it(tmp_path: Path) -> None:
    """A dict file that leaves the writer's key order fails; one already out of order does not.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    data = _good()
    shuffled = copy.deepcopy(data)
    shuffled["Solutions"][0] = dict(reversed(list(shuffled["Solutions"][0].items())))
    path = tmp_path / "shuffled.yaml"
    # Write the shuffled order as it is, bypassing the writer's layout.
    LibraryIO.writeYAML(str(path), shuffled, explicit_start=False, explicit_end=False, sort_keys=False)
    parsed = LibraryIO.readYAML(str(path))
    assert change.layout_errors(parsed, data) == [
        "Keys are not in the order LibraryIO.writeLogicYAML writes, first at /Solutions[0]."
    ]
    assert change.layout_errors(parsed, parsed) == []
    assert change.layout_errors(parsed, None) != []
    assert change.layout_errors(data, parsed) == []


def test_list_mapping_keys_must_be_sorted(tmp_path: Path) -> None:
    """List format keeps sorted mapping keys.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If an unsorted list file is accepted.
    """
    ordered = _list_library([dict(sorted(_solution(0, "0uA").items()))])
    unordered = copy.deepcopy(ordered)
    unordered[5][0] = dict(reversed(list(unordered[5][0].items())))
    assert change.layout_errors(ordered, ordered) == []
    assert change.layout_errors(unordered, ordered) != []
    assert change.layout_errors(unordered, unordered) == []


@pytest.mark.parametrize("missing", list(change.REQUIRED_SOLUTION_KEYS))
def test_every_identifying_key_is_required(tmp_path: Path, missing: str) -> None:
    """A solution without ``SolutionIndex``, ``SolutionUID`` or a name key fails.

    Args:
        tmp_path: Pytest temporary directory.
        missing: The key to remove.

    Returns:
        None.

    Raises:
        AssertionError: If the file passes.
    """
    data = _good()
    del data["Solutions"][1][missing]
    errors = _run(tmp_path, data, _good())
    assert any(f"missing {missing}" in error for error in errors)


def test_default_solution_may_not_hold_a_uid() -> None:
    """``DefaultSolution`` carries no ``SolutionUID``.

    Returns:
        None.

    Raises:
        AssertionError: If the default's UID is accepted.
    """
    data = _good()
    data["DefaultSolution"]["SolutionUID"] = "0uX"
    assert change.solution_key_errors(data) == ["DefaultSolution must not contain SolutionUID."]


def test_uid_change_on_an_unchanged_solution_fails() -> None:
    """A different UID on an otherwise identical solution is an error.

    Returns:
        None.

    Raises:
        AssertionError: If the change is accepted.
    """
    base = _good()
    new = copy.deepcopy(base)
    new["Solutions"][0]["SolutionUID"] = "0uZ"
    errors = change.solution_uid_errors(new, base)
    assert len(errors) == 1
    assert "SolutionIndex 0: SolutionUID changed from 0uA to 0uZ" in errors[0]


def test_uid_may_change_when_the_solution_changes() -> None:
    """A modified solution may take a new UID.

    Returns:
        None.

    Raises:
        AssertionError: If the change is rejected.
    """
    base = _good()
    new = copy.deepcopy(base)
    new["Solutions"][0]["SolutionUID"] = "0uZ"
    new["Solutions"][0]["Param"] = 2
    assert change.solution_uid_errors(new, base) == []


def test_renumbering_keeps_the_uid_check_quiet() -> None:
    """A solution moved to another ``SolutionIndex`` is the same solution.

    Returns:
        None.

    Raises:
        AssertionError: If a renumbered solution is reported.
    """
    base = _good()
    new = _library([_solution(0, "0uB", SolutionNameMin="S1", KernelNameMin="K1"), _solution(1, "0uA")])
    # Solution 0 of the new file is old solution 1 (same names, same UID).
    new["Solutions"][1]["SolutionNameMin"] = "S0"
    new["Solutions"][1]["KernelNameMin"] = "K0"
    base["Solutions"][1]["SolutionNameMin"] = "S1"
    assert change.solution_uid_errors(new, base) == []


def test_default_solution_change_does_not_make_a_solution_look_modified() -> None:
    """A parameter that moves into ``DefaultSolution`` leaves the solution unchanged.

    Returns:
        None.

    Raises:
        AssertionError: If the UID check ignores the default.
    """
    base = _library([_solution(0, "0uA", Param=1)])
    new = _library([_solution(0, "0uZ")])
    assert len(change.solution_uid_errors(new, base)) == 1


def test_new_file_has_no_uid_baseline() -> None:
    """A new file has no base solutions to compare with.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    assert change.solution_uid_errors(_good(), None) == []


@pytest.mark.parametrize("good", [0.0, float("inf")])
def test_new_file_accepts_zero_and_inf_performance(good: Any) -> None:
    """A new file may carry a 0.0 or infinite performance.

    Args:
        good: The performance value.

    Returns:
        None.

    Raises:
        AssertionError: If the value is rejected.
    """
    data = _library([_solution(0, "0uA")], rows=[[[16, 16, 1, 16], [0, good]]])
    assert change.performance_errors(data, None) == []


@pytest.mark.parametrize(
    "bad", [0.5, 1e-9, float("-inf"), float("nan"), -1.0, "x", None, True]
)
def test_new_file_rejects_other_performance(bad: Any) -> None:
    """A new file may not carry a performance other than 0.0 or inf.

    Args:
        bad: The performance value.

    Returns:
        None.

    Raises:
        AssertionError: If the value is accepted.
    """
    data = _library([_solution(0, "0uA")], rows=[[[16, 16, 1, 16], [0, bad]]])
    errors = change.performance_errors(data, None)
    assert len(errors) == 1
    assert "1 added or modified exact-logic row(s)" in errors[0]


def test_edited_file_checks_only_the_added_or_modified_rows() -> None:
    """A legacy row stays; an added or modified row must be 0.0 or inf.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    legacy = [[[16, 16, 1, 16], [0, 0.5]]]
    base = _library([_solution(0, "0uA")], rows=legacy)
    kept = _library([_solution(0, "0uA")], rows=legacy)
    assert change.performance_errors(kept, base) == []
    added_ok = _library([_solution(0, "0uA")], rows=legacy + [[[32, 16, 1, 16], [0, float("inf")]]])
    assert change.performance_errors(added_ok, base) == []
    added_bad = _library([_solution(0, "0uA")], rows=legacy + [[[32, 16, 1, 16], [0, 0.5]]])
    errors = change.performance_errors(added_bad, base)
    assert len(errors) == 1 and "size [32, 16, 1, 16]" in errors[0]
    base_zero = _library([_solution(0, "0uA")], rows=[[[16, 16, 1, 16], [0, 0.0]]])
    modified = _library([_solution(0, "0uA")], rows=[[[16, 16, 1, 16], [0, 0.5]]])
    assert len(change.performance_errors(modified, base_zero)) == 1


def test_performance_check_reads_list_format() -> None:
    """The exact-logic section is found at index 7 of a list document.

    Returns:
        None.

    Raises:
        AssertionError: If the bad row is missed.
    """
    data = _list_library([_solution(0, "0uA")])
    data[7] = [[[16, 16, 1, 16], [0, 0.5]]]
    assert len(change.performance_errors(data, None)) == 1


def test_libraries_without_exact_logic_have_no_performance_rows() -> None:
    """A Prediction or FreeSize library has nothing to check.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    data = _good()
    data["ExactLogic"] = None
    assert change.performance_errors(data, None) == []


def test_changed_logic_paths_skips_other_files_and_deleted_ones(tmp_path: Path) -> None:
    """Only existing YAML under the Tensile logic folder is checked.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the wrong files are listed.
    """
    kept = f"projects/hipblaslt/library/{_LOGIC}gfx950/Equality/a.yaml"
    other = "projects/hipblaslt/library/src/other.yaml"
    gone = f"projects/hipblaslt/library/{_LOGIC}gfx950/Equality/gone.yaml"
    _write(tmp_path / kept, _good())
    _write(tmp_path / other, _good())
    listed = tmp_path / "changed.txt"
    listed.write_text("\n".join([kept, other, gone, "README.md"]) + "\n", encoding="utf-8")
    assert [rel for rel, _ in change.changed_logic_paths(tmp_path, listed)] == [kept]


def test_check_changed_logic_prefixes_each_error_with_its_path(tmp_path: Path) -> None:
    """Errors come back as ``path: message`` lines.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the path is missing from the message.
    """
    data = _good()
    del data["Solutions"][0]["SolutionUID"]
    errors = _run(tmp_path, data, _good())
    assert errors and all(error.startswith("projects/hipblaslt/library/") for error in errors)


def _write_many(tmp_path: Path, count: int) -> tuple[Path, dict[str, str]]:
    """Write ``count`` changed files and their base text; odd ones lose a key.

    Args:
        tmp_path: Temporary repository root.
        count: Number of files.

    Returns:
        The path list file and a map from each repository path to its base text.

    Raises:
        OSError: If a file cannot be written.
    """
    bases: dict[str, str] = {}
    for number in range(count):
        rel = f"projects/hipblaslt/library/{_LOGIC}gfx950/Equality/f{number}.yaml"
        data = _good()
        if number % 2:
            del data["Solutions"][0]["SolutionUID"]
        _write(tmp_path / rel, data)
        bases[rel] = _write(tmp_path / "base" / f"f{number}.yaml", _good())
    listed = tmp_path / "changed.txt"
    listed.write_text("\n".join(bases) + "\n", encoding="utf-8")
    return listed, bases


@pytest.mark.parametrize("workers", [1, 2, None])
def test_files_are_reported_in_listed_order_for_any_worker_count(
    tmp_path: Path, workers: Optional[int]
) -> None:
    """Parsing in worker processes does not change what is reported or its order.

    Args:
        tmp_path: Pytest temporary directory.
        workers: Number of parser processes.

    Returns:
        None.

    Raises:
        AssertionError: If the errors or their order differ.
    """
    listed, bases = _write_many(tmp_path, 7)
    errors = change.check_changed_logic(tmp_path, listed, bases.get, workers)
    failing = [rel for number, rel in enumerate(bases) if number % 2]
    assert [line.split(": ")[0] for line in errors if "SolutionUID" in line] == failing


def test_a_file_that_is_not_yaml_raises_the_parse_error(tmp_path: Path) -> None:
    """A parse failure in a worker reaches the caller as ``yaml.YAMLError``.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If no error is raised.
    """
    rel = f"projects/hipblaslt/library/{_LOGIC}gfx950/Equality/bad.yaml"
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_text("a: [\n", encoding="utf-8")
    listed = tmp_path / "changed.txt"
    listed.write_text(rel + "\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        change.check_changed_logic(tmp_path, listed, lambda path: None)


def test_no_changed_logic_file_means_no_errors(tmp_path: Path) -> None:
    """A list without logic files starts no worker and reports nothing.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If an error is reported.
    """
    listed = tmp_path / "changed.txt"
    listed.write_text("README.md\n", encoding="utf-8")
    assert change.check_changed_logic(tmp_path, listed, lambda path: None) == []


def test_messages_per_file_are_capped_and_the_rest_counted(tmp_path: Path) -> None:
    """A file with many errors prints the cap, then one line counting the rest.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the cap or the count line is wrong.
    """
    count = change.MAX_MESSAGES_PER_FILE + 5
    solutions = [_solution(i, f"{i}u") for i in range(count)]
    for solution in solutions:
        del solution["KernelNameMin"]
    errors = _run(tmp_path, _library(solutions))
    assert len(errors) == change.MAX_MESSAGES_PER_FILE + 1
    assert errors[-1].endswith("5 more errors not shown.")


def test_a_file_at_the_cap_prints_every_message(tmp_path: Path) -> None:
    """A file with exactly the cap prints all of them and no count line.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If a count line is added.
    """
    solutions = [_solution(i, f"{i}u") for i in range(change.MAX_MESSAGES_PER_FILE)]
    for solution in solutions:
        del solution["KernelNameMin"]
    errors = _run(tmp_path, _library(solutions))
    assert len(errors) == change.MAX_MESSAGES_PER_FILE
    assert not any("more errors not shown" in error for error in errors)


def test_odd_documents_are_tolerated() -> None:
    """Documents that are neither a mapping nor a list contribute nothing.

    Returns:
        None.

    Raises:
        AssertionError: If an odd document raises or reports an error.
    """
    assert change.root_format("text") == "other"
    assert change.solutions_of("text") == []
    assert change.solutions_of({"Solutions": "text"}) == []
    assert change.layout_difference("text") is None
    assert change.format_errors(_good(), None, True) == []
    assert change.performance_errors("text", None) == []
    assert change._default_solution(_good()) == {"Param": 1}
    assert change._default_solution({"DefaultSolution": None}) == {}
    assert change._uid("not a mapping") is None


def test_solution_that_is_not_a_mapping_or_has_an_empty_uid_fails() -> None:
    """A malformed solution is reported instead of crashing the check.

    Returns:
        None.

    Raises:
        AssertionError: If the malformed solution passes.
    """
    data = _library([_solution(0, "  ")])
    data["Solutions"].append("not a mapping")
    errors = change.solution_key_errors(data)
    assert "SolutionIndex 0: missing SolutionUID (empty)." in errors
    assert "Solution at position 1 is not a mapping." in errors


def test_base_solution_without_uid_and_malformed_rows_are_skipped() -> None:
    """Solutions with no base UID and rows of the wrong shape are not compared.

    Returns:
        None.

    Raises:
        AssertionError: If either is reported.
    """
    base = _library([{k: v for k, v in _solution(0, "0uA").items() if k != "SolutionUID"}])
    new = _library([_solution(0, "0uZ")], rows=[["malformed"], [[16, 16, 1, 16], [0, 0.0]]])
    assert change.solution_uid_errors(new, base) == []
    assert change.performance_errors(new, base) == []


def test_problem_type_must_not_change_in_an_edited_file() -> None:
    """A new file and an unchanged ProblemType pass; an edited one fails.

    Returns:
        None.

    Raises:
        AssertionError: If an edit of the ProblemType passes or a valid file fails.
    """
    base = _library([_solution(0, "0uA")])
    moved = copy.deepcopy(base)
    moved["ProblemType"] = {"OperationType": "GEMM", "UseBias": 1}
    assert change.problem_type_errors(base, copy.deepcopy(base)) == []
    assert change.problem_type_errors(moved, None) == []
    assert change.problem_type_errors(moved, base) == ["ProblemType differs from the base revision."]
    assert change.problem_type_errors({}, base) == []
    listed = _list_library([_solution(0, "0uA")])
    other = copy.deepcopy(listed)
    other[4] = {"OperationType": "Other"}
    assert change.problem_type_errors(other, listed)
    assert "ProblemType differs from the base revision." in change.logic_change_errors(f"{_LOGIC}a/b.yaml", moved, base, False)


def test_missing_solution_keys_already_in_the_base_are_not_reported() -> None:
    """An edit fails for a key gap it adds, not for one the base revision had.

    Returns:
        None.

    Raises:
        AssertionError: If an old gap fails the edit or a new one passes.
    """
    legacy = _library([_solution(0, "0uA"), _solution(1, "0uB")])
    del legacy["Solutions"][0]["KernelNameMin"]
    assert change.solution_key_errors(legacy) == ["SolutionIndex 0: missing KernelNameMin."]
    assert change.solution_key_errors(legacy, copy.deepcopy(legacy)) == []
    assert change.solution_key_errors(legacy, None) == ["SolutionIndex 0: missing KernelNameMin."]
    worse = copy.deepcopy(legacy)
    del worse["Solutions"][1]["KernelNameMin"]
    assert change.solution_key_errors(worse, legacy) == ["SolutionIndex 1: missing KernelNameMin."]
    assert change.logic_change_errors(f"{_LOGIC}a/b.yaml", legacy, copy.deepcopy(legacy), False) == []


def test_list_to_dict_conversion_still_catches_changed_uid() -> None:
    """``fillSolutionDefaults`` keeps effective solutions equal across list-to-dict.

    Returns:
        None.

    Raises:
        AssertionError: If a changed UID on an unchanged solution is missed.
    """
    from tensilelite.Common.GlobalParameters import defaultSolution

    base = _list_library([_solution(0, "0uA")])[:-1]
    converted = _library([_solution(0, "0uNEW")])
    converted["DefaultSolution"] = dict(defaultSolution)
    errors = change.solution_uid_errors(converted, base)
    assert len(errors) == 1
    assert "0uA" in errors[0] and "0uNEW" in errors[0]


def test_problem_type_normalization_accepts_split_data_types() -> None:
    """``normalizeLogicProblemType`` treats implicit and explicit A/B types as equal.

    Returns:
        None.

    Raises:
        AssertionError: If normalized equivalent ProblemTypes are flagged.
    """
    base = _good()
    base["ProblemType"] = {"OperationType": "GEMM", "DataType": "H"}
    new = copy.deepcopy(base)
    new["ProblemType"].update(
        {"DataTypeA": "H", "DataTypeB": "H", "MacDataTypeA": "H", "MacDataTypeB": "H"}
    )
    assert change.problem_type_errors(new, base) == []


def test_identical_text_skips_parsing_and_real_fixture_passes(tmp_path: Path) -> None:
    """Identical base and new text skips YAML parsing without error.

    Args:
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If an unchanged file fails or parses unnecessarily.
    """
    fixture = Path(__file__).parent / "test_data" / "merge_logic_dict.yaml"
    rel = f"projects/hipblaslt/library/{_LOGIC}gfx950/Equality/real.yaml"
    target = tmp_path / rel
    target.parent.mkdir(parents=True)
    text = fixture.read_text(encoding="utf-8")
    target.write_text(text, encoding="utf-8")
    listed = tmp_path / "changed.txt"
    listed.write_text(rel + "\n", encoding="utf-8")
    assert change.check_changed_logic(tmp_path, listed, lambda path: text) == []
