# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for :mod:`tensilelite.TensileGenerateUID`."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from tensilelite import LibraryIO, TensileGenerateUID
from tensilelite.SolutionIdGen import (
    RANDOM_MASK,
    RANDOM_SHIFT,
    decode_solution_id,
    decode_solution_uid,
    encode_solution_uid,
)
from tensilelite.TensileGenerateUID import (
    _block_key,
    fill_missing_solution_uids,
    find_missing_uid_slots,
    find_solution_by_index,
    main,
    regenerate_uid_for_solution,
    stored_solution_uids,
)

pytestmark = pytest.mark.unit


def _sample_logic_data() -> dict:
    """Build minimal dict-format logic YAML content for tests.

    Returns:
        Dict-format library logic data with two solutions.
    """
    return {
        "MinimumRequiredVersion": "0.0.0",
        "ProblemType": {"OperationType": "GEMM"},
        "Solutions": [
            {
                "SolutionIndex": 0,
                "SolutionUID": "0u1c",
                "SolutionNameMin": "sol0",
                "KernelNameMin": "kern0",
                "NumThreads": 256,
            },
            {
                "SolutionIndex": 1,
                "SolutionUID": "0u3E",
                "SolutionNameMin": "sol1",
                "KernelNameMin": "kern1",
                "NumThreads": 128,
            },
        ],
    }


def test_find_solution_by_index_returns_matching_solution() -> None:
    """``find_solution_by_index`` locates the requested solution."""
    data = _sample_logic_data()
    solution = find_solution_by_index(data, 1)
    assert solution["SolutionUID"] == "0u3E"


def test_find_solution_by_index_raises_when_missing() -> None:
    """Missing ``SolutionIndex`` values raise ``ValueError``."""
    with pytest.raises(ValueError, match="SolutionIndex=99"):
        find_solution_by_index(_sample_logic_data(), 99)


def test_find_solution_by_index_raises_when_solutions_missing() -> None:
    """Logic without a ``Solutions`` list raises ``ValueError``.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a non-list ``Solutions`` value is accepted.
    """
    with pytest.raises(ValueError, match="Solutions list"):
        find_solution_by_index({"ProblemType": {}}, 0)
    with pytest.raises(ValueError, match="Solutions list"):
        find_solution_by_index({"Solutions": {"0": {}}}, 0)


def test_find_solution_by_index_skips_non_dict_and_missing_index() -> None:
    """Non-dict entries and missing ``SolutionIndex`` keys are skipped.

    Args:
        None.

    Returns:
        None.

    Raises:
        AssertionError: If a later matching dict entry is not returned.
    """
    data = {
        "Solutions": [
            "not-a-solution",
            {"SolutionNameMin": "no-index"},
            {"SolutionIndex": 3, "SolutionUID": "0u4q"},
        ]
    }
    solution = find_solution_by_index(data, 3)
    assert solution["SolutionUID"] == "0u4q"


def test_regenerate_uid_for_solution_replaces_uid(tmp_path: Path) -> None:
    """Regeneration updates only the targeted solution UID."""
    yaml_path = tmp_path / "logic.yaml"
    data = _sample_logic_data()
    LibraryIO.writeYAML(str(yaml_path), data)

    new_uid = regenerate_uid_for_solution(yaml_path, 1, inplace=True)
    assert new_uid != 200

    updated = LibraryIO.readYAML(str(yaml_path))
    assert updated["Solutions"][0]["SolutionUID"] == "0u1c"
    assert updated["Solutions"][1]["SolutionUID"] == encode_solution_uid(new_uid)


def test_regenerate_uid_for_solution_inplace_writes_library_logic_layout(tmp_path: Path) -> None:
    """``--inplace`` writes the file in the LibraryLogic layout.

    The input root keys and solution are deliberately out of order. After
    rewrite, root keys follow ``LOGIC_ROOT_KEY_ORDER``; ``SolutionIndex``,
    ``SolutionUID``, ``KernelNameMin``, and ``SolutionNameMin`` lead the
    solution, and its other keys are sorted. The file has no document markers.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the file is not in the LibraryLogic layout.
    """
    yaml_path = tmp_path / "logic.yaml"
    data = {
        "ProblemType": {"OperationType": "GEMM"},
        "ScheduleName": "test",
        "MinimumRequiredVersion": "0.0.0",
        "Solutions": [
            {
                "NumThreads": 256,
                "SolutionNameMin": "sol0",
                "MacroTile0": 32,
                "KernelNameMin": "kern0",
                "SolutionUID": "0u1c",
                "SolutionIndex": 0,
            }
        ],
    }
    LibraryIO.writeYAML(str(yaml_path), data, sort_keys=False)

    new_uid = regenerate_uid_for_solution(yaml_path, 0, inplace=True)

    assert yaml_path.read_text().startswith("MinimumRequiredVersion:")
    updated = LibraryIO.readYAML(str(yaml_path))
    assert list(updated) == ["MinimumRequiredVersion", "ScheduleName", "ProblemType", "Solutions"]
    solution = updated["Solutions"][0]
    assert list(solution) == [
        "SolutionIndex",
        "SolutionUID",
        "KernelNameMin",
        "SolutionNameMin",
        "MacroTile0",
        "NumThreads",
    ]
    assert solution["SolutionUID"] == encode_solution_uid(new_uid)


def test_regenerate_uid_for_solution_inplace_changes_only_the_uid_line(
    tmp_path: Path,
) -> None:
    """``--inplace`` on a file already in the LibraryLogic layout changes one line.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If document markers are added or another line changes.
    """
    yaml_path = tmp_path / "logic.yaml"
    data = {
        "MinimumRequiredVersion": "0.0.0",
        "ProblemType": {"OperationType": "GEMM"},
        "Solutions": [
            {
                "SolutionIndex": index,
                "SolutionUID": uid,
                "KernelNameMin": f"kern{index}",
                "SolutionNameMin": f"sol{index}",
                "InternalSupportParams": {"SupportUserGSU": True},
                "NumThreads": 256,
            }
            for index, uid in enumerate(["0u1c", "0u3E"])
        ],
    }
    LibraryIO.writeLogicYAML(str(yaml_path), data)
    before = yaml_path.read_text(encoding="utf-8").splitlines()

    new_uid = regenerate_uid_for_solution(yaml_path, 1, inplace=True)

    after = yaml_path.read_text(encoding="utf-8").splitlines()
    assert "---" not in after
    assert "..." not in after
    assert len(after) == len(before)
    changed = [(old, new) for old, new in zip(before, after) if old != new]
    assert changed == [("  SolutionUID: 0u3E", f"  SolutionUID: {encode_solution_uid(new_uid)}")]


def test_regenerate_uid_for_solution_without_inplace_does_not_write(
    tmp_path: Path,
) -> None:
    """Without ``--inplace`` the YAML file on disk is unchanged."""
    yaml_path = tmp_path / "logic.yaml"
    data = _sample_logic_data()
    LibraryIO.writeYAML(str(yaml_path), data)

    new_uid = regenerate_uid_for_solution(yaml_path, 0, inplace=False)
    assert new_uid != 100

    unchanged = LibraryIO.readYAML(str(yaml_path))
    assert unchanged["Solutions"][0]["SolutionUID"] == "0u1c"


def test_regenerate_uid_uses_40_plus_24_layout(tmp_path: Path) -> None:
    """New UIDs follow the 40+24 bit layout."""
    yaml_path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(str(yaml_path), _sample_logic_data())

    new_uid = regenerate_uid_for_solution(yaml_path, 0, inplace=False)
    ms_part, random_part = decode_solution_id(new_uid)
    assert ms_part >= 0
    assert 0 <= random_part <= RANDOM_MASK
    assert new_uid == (ms_part << RANDOM_SHIFT) | random_part


def test_main_prints_uid_and_returns_zero(capsys, tmp_path: Path) -> None:
    """CLI main prints the new UID and exits successfully."""
    yaml_path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(str(yaml_path), _sample_logic_data())

    rc = main([str(yaml_path), "--index", "0"])
    captured = capsys.readouterr()

    assert rc == 0
    assert captured.out.strip().startswith("0u")
    assert decode_solution_uid(captured.out.strip()) != 100


def test_main_inplace_updates_file(tmp_path: Path) -> None:
    """CLI ``--inplace`` persists the regenerated UID."""
    yaml_path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(str(yaml_path), _sample_logic_data())

    rc = main([str(yaml_path), "--index", "1", "--inplace"])
    assert rc == 0

    updated = LibraryIO.readYAML(str(yaml_path))
    assert updated["Solutions"][1]["SolutionUID"] != "0u3E"


def test_main_returns_error_for_missing_index(tmp_path: Path) -> None:
    """CLI returns exit code 1 when the solution index is not found."""
    yaml_path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(str(yaml_path), _sample_logic_data())

    rc = main([str(yaml_path), "--index", "42"])
    assert rc == 1


def test_regenerate_uid_for_solution_raises_for_missing_file(tmp_path: Path) -> None:
    """A missing YAML path raises ``FileNotFoundError``.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a missing file is treated as success.
    """
    missing = tmp_path / "does-not-exist.yaml"
    with pytest.raises(FileNotFoundError, match="Logic YAML not found"):
        regenerate_uid_for_solution(missing, 0)


def test_regenerate_uid_for_solution_rejects_non_dict_yaml(tmp_path: Path) -> None:
    """List-format YAML is rejected as not dict-format logic.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If non-dict YAML is accepted.
    """
    yaml_path = tmp_path / "list.yaml"
    yaml_path.write_text("- not\n- a\n- dict\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dict-format logic YAML"):
        regenerate_uid_for_solution(yaml_path, 0)


def test_main_returns_error_for_missing_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI reports ``FileNotFoundError`` on stderr and returns 1.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        capsys: Pytest stdout/stderr capture fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the CLI does not fail for a missing path.
    """
    missing = tmp_path / "missing.yaml"
    rc = main([str(missing), "--index", "0"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "Error:" in captured.err
    assert "Logic YAML not found" in captured.err


def test_module_main_guard_exits_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``python -m tensilelite.TensileGenerateUID`` runs ``main`` via ``__main__``.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the module entry point does not exit 0.
    """
    yaml_path = tmp_path / "logic.yaml"
    LibraryIO.writeYAML(str(yaml_path), _sample_logic_data())
    monkeypatch.setattr(
        sys,
        "argv",
        ["TensileGenerateUID.py", str(yaml_path), "--index", "0"],
    )
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("tensilelite.TensileGenerateUID", run_name="__main__")
    assert excinfo.value.code == 0


def _solution_without_uid(index: int, **extra: Any) -> dict[str, Any]:
    """Build one solution with no ``SolutionUID`` and a nested value.

    Args:
        index: Local ``SolutionIndex``.
        **extra: Further keys for the solution.

    Returns:
        Solution dictionary.

    Raises:
        None.
    """
    solution: dict[str, Any] = {
        "SolutionIndex": index,
        "KernelNameMin": f"kern{index}",
        "SolutionNameMin": f"sol{index}",
        "ProblemType": {"OperationType": "GEMM"},
        "NumThreads": 256,
    }
    solution.update(extra)
    return solution


def _write_list_format_logic(path: Path, solutions: list[dict[str, Any]]) -> None:
    """Write a list-format logic file the way ``LibraryIO.writeLogicYAML`` does.

    Args:
        path: Output path.
        solutions: Solutions for the file.

    Returns:
        None.

    Raises:
        OSError: If ``path`` cannot be written.
    """
    data = [{"MinimumRequiredVersion": "4.33.0"}, "gfx942", {"OperationType": "GEMM"}, solutions]
    LibraryIO.writeLogicYAML(str(path), data + [[[1, 1, 1, 1], [0, 0.5]]])


def _assert_fill_only_inserted_uids(before: list[str], after: list[str]) -> None:
    """Assert that ``after`` is ``before`` plus well-formed ``SolutionUID`` lines.

    Args:
        before: Lines before the fill.
        after: Lines after the fill.

    Returns:
        None.

    Raises:
        AssertionError: If any other line changed or a new UID is malformed.
    """
    added = [line for line in after if line not in before]
    assert all(line.strip().startswith("SolutionUID: 0u") for line in added)
    for line in added:
        assert decode_solution_uid(line.split(":", 1)[1].strip()) != 0
    assert [line for line in after if line not in added] == before


@pytest.mark.parametrize("list_format", [False, True], ids=["dict", "list"])
def test_fill_missing_places_uid_where_logic_writer_puts_it(
    tmp_path: Path,
    list_format: bool,
) -> None:
    """A filled file is unchanged when ``writeLogicYAML`` rewrites it.

    Dict-format solutions get the UID right after ``SolutionIndex``. A
    list-format solution gets it before the first key that sorts after
    ``SolutionUID`` (``SourceSwap``), or at the end of the item when there is
    none.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        list_format: Whether to write the file in list format.

    Returns:
        None.

    Raises:
        AssertionError: If the fill changes another line or a rewrite moves a UID.
    """
    yaml_path = tmp_path / "logic.yaml"
    solutions = [_solution_without_uid(0, SourceSwap=True), _solution_without_uid(1)]
    if list_format:
        _write_list_format_logic(yaml_path, solutions)
    else:
        data = {"MinimumRequiredVersion": "4.33.0", "Solutions": solutions}
        LibraryIO.writeLogicYAML(str(yaml_path), data)
    before = yaml_path.read_text(encoding="utf-8").splitlines()

    assert fill_missing_solution_uids([yaml_path]) == {yaml_path: 2}

    filled = yaml_path.read_text(encoding="utf-8")
    _assert_fill_only_inserted_uids(before, filled.splitlines())
    rewritten = tmp_path / "rewritten.yaml"
    LibraryIO.writeLogicYAML(str(rewritten), LibraryIO.readYAML(str(yaml_path)))
    assert rewritten.read_text(encoding="utf-8") == filled
    if list_format:
        uid_lines = [i for i, line in enumerate(filled.splitlines()) if "SolutionUID" in line]
        assert [filled.splitlines()[i - 1].strip()[:15] for i in uid_lines] == [
            "SolutionNameMin"
        ] * 2


def test_find_missing_uid_slots_skips_solutions_that_have_a_uid() -> None:
    """Only items with a ``SolutionIndex`` and no ``SolutionUID`` get a slot.

    The lines cover a UID before ``SolutionIndex``, a UID on the line that
    opens the item, a UID after it, a ``SolutionUID`` nested deeper in the
    item, blank and comment lines, a ``SolutionIndex`` that is not in a
    sequence item, and a nested sequence item.

    Returns:
        None.

    Raises:
        AssertionError: If a slot is missing, extra, or misplaced.
    """
    lines = [
        "# header",
        "SolutionIndex: 7",
        "Solutions:",
        "- KernelNameMin: k0",
        "",
        "  SolutionUID: 0u1c",
        "  # note",
        "  SolutionIndex: 0",
        "- SolutionUID: 0u3E",
        "  SolutionIndex: 1",
        "- SolutionIndex: 2",
        "  Nested:",
        "    SolutionUID: 0u4q",
        "  SolutionUID: 0u5",
        "- KernelNameMin: k3",
        "  Nested:",
        "    a: 1",
        "  SolutionIndex: 3",
        "",
        "  NumThreads: 256",
        "ProblemType:",
        "  SolutionIndex: 9",
        "- - SolutionIndex: 4",
        "    NumThreads: 64",
    ]
    assert find_missing_uid_slots(lines) == [(17, 18, 2), (22, 23, 4)]


def test_find_missing_uid_slots_skips_external_uid_stubs() -> None:
    """An ExternalUID stub never gets a SolutionUID, whichever key comes first.

    Returns:
        None.

    Raises:
        AssertionError: If a stub is given a slot or a real solution loses one.
    """
    lines = [
        "Solutions:",
        "- SolutionIndex: 0",
        "  ExternalUID: 0u3E",
        "- ExternalUID: 0u3F",
        "  SolutionIndex: 1",
        "- SolutionIndex: 2",
    ]
    assert find_missing_uid_slots(lines) == [(5, 6, 2)]


def test_find_missing_uid_slots_reads_quoted_keys_as_yaml_does(tmp_path: Path) -> None:
    """A quoted key is the key YAML reads, and the file keeps its text.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a quoted stub or UID is missed, or a quoted index is.
    """
    lines = [
        "Solutions:",
        "- SolutionIndex: 0",
        '  "ExternalUID": 0u3E',
        "- 'SolutionUID': 0u3F",
        "  SolutionIndex: 1",
        '- "Solution\\x49ndex": 2',
        "- SolutionIndex: 3",
        "  \"ExternalUID\" : 0u4q",
    ]
    assert find_missing_uid_slots(lines) == [(5, 6, 2)]

    path = tmp_path / "logic.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert fill_missing_solution_uids([path]) == {path: 1}
    written = path.read_text(encoding="utf-8").splitlines()
    assert written[:6] == lines[:6] and written[7:] == lines[6:]
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["Solutions"]
    assert ["SolutionUID" in entry for entry in entries] == [False, True, True, False]


def test_regenerate_uid_for_solution_rejects_an_external_uid_stub(tmp_path: Path) -> None:
    """Regenerating a stub's UID would give it both fields, so it is refused.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the stub is given a SolutionUID or the file changes.
    """
    path = tmp_path / "logic.yaml"
    text = "Solutions:\n- SolutionIndex: 0\n  ExternalUID: 0u3E\n"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="is an ExternalUID stub"):
        regenerate_uid_for_solution(path, 0, inplace=True)
    assert path.read_text(encoding="utf-8") == text


def test_find_missing_uid_slots_list_format_follows_solution_name_min() -> None:
    """Every list-format item gets its UID right after ``SolutionNameMin``.

    That holds for a sorted item and for a hand-ordered item that
    ``SolutionIndex`` opens, as in the gfx1250 Equality files. An item without
    ``SolutionNameMin`` gets it at its sorted position, or at the item's end.

    Returns:
        None.

    Raises:
        AssertionError: If a UID slot is not where the list-format rule puts it.
    """
    lines = [
        "- {MinimumRequiredVersion: 5.0.0}",
        "- - SolutionIndex: 0",
        "    KernelNameMin: kern0",
        "    SolutionNameMin: sol0",
        "    ActivationFuncCall: false",
        "    SourceSwap: true",
        "  - KernelNameMin: kern1",
        "    SolutionIndex: 1",
        "    SolutionNameMin: sol1",
        "    SourceSwap: true",
        "  - NumThreads: 64",
        "    SolutionIndex: 2",
        "    StaggerU: 0",
        "  - KernelNameMin: kern3",
        "    SolutionIndex: 3",
        "- [1, 2]",
    ]
    assert find_missing_uid_slots(lines) == [(1, 4, 4), (7, 9, 4), (11, 12, 4), (14, 15, 4)]
    assert find_missing_uid_slots([]) == []


def test_block_key_splits_indent_column_and_key() -> None:
    """``_block_key`` reports indentation, key column, item start, and key.

    Returns:
        None.

    Raises:
        AssertionError: If a line is split incorrectly.
    """
    assert _block_key("  - -  Key: value") == (2, 7, True, "Key")
    assert _block_key("    Key : value") == (4, 4, False, "Key")
    assert _block_key("- plain") == (0, 2, True, "")
    assert _block_key("   ") is None
    assert _block_key("  # comment") is None


def test_stored_solution_uids_keeps_canonical_nonzero_values(tmp_path: Path) -> None:
    """Quoted UIDs and quoted keys are read; zero and malformed UIDs are left out.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the collected UID set is wrong.
    """
    yaml_path = tmp_path / "logic.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "SolutionUID: 0u1c",
                "  SolutionUID: '0u3E'",
                '- SolutionUID: "0U4q"',
                "- - SolutionUID: 0u5",
                "  SolutionUID: 0u0",
                "  SolutionUID: bogus",
                "  SolutionIndex: 0",
                '  "SolutionUID": 0u6',
                "- 'SolutionUID' : 0u7",
                "  \"SolutionUID': 0u8",
            ]
        ),
        encoding="utf-8",
    )
    assert stored_solution_uids([yaml_path]) == {"0u1c", "0u3E", "0u4q", "0u5", "0u6", "0u7"}


def test_fill_missing_avoids_uids_in_files_and_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New UIDs are drawn against the files' and the corpus's UIDs.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a known UID is not reserved before drawing.
    """
    corpus = tmp_path / "corpus"
    (corpus / "arch").mkdir(parents=True)
    (corpus / "arch" / "shipped.yaml").write_text("- SolutionUID: 0u3E\n", encoding="utf-8")
    yaml_path = tmp_path / "logic.yaml"
    yaml_path.write_text(
        "Solutions:\n- SolutionIndex: 0\n  SolutionUID: 0u1c\n- SolutionIndex: 1\n",
        encoding="utf-8",
    )
    reserved: list[set[str]] = []

    def fake_claim(solution: dict[str, Any], seen: set[str]) -> str:
        """Record ``seen`` and return a fixed UID.

        Args:
            solution: Unused solution dictionary.
            seen: UIDs reserved so far.

        Returns:
            A fixed canonical UID.

        Raises:
            None.
        """
        reserved.append(set(seen))
        return "0u4q"

    monkeypatch.setattr(TensileGenerateUID, "claim_solution_uid", fake_claim)

    assert fill_missing_solution_uids([yaml_path], corpus=corpus) == {yaml_path: 1}
    assert reserved == [{"0u1c", "0u3E"}]
    assert yaml_path.read_text(encoding="utf-8").splitlines()[-1] == "  SolutionUID: 0u4q"


def test_fill_missing_draws_distinct_uids_across_files(tmp_path: Path) -> None:
    """Every UID one call adds is distinct, across all files.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If two added UIDs are equal.
    """
    paths = []
    for name in ("a.yaml", "b.yaml"):
        path = tmp_path / name
        path.write_text(
            "Solutions:\n" + "".join(f"- SolutionIndex: {i}\n" for i in range(50)),
            encoding="utf-8",
        )
        paths.append(path)

    assert fill_missing_solution_uids(paths) == {paths[0]: 50, paths[1]: 50}
    assert len(stored_solution_uids(paths)) == 100


def test_fill_missing_leaves_complete_files_and_line_endings_alone(tmp_path: Path) -> None:
    """A file with nothing to fill is not rewritten; a missing final newline stays missing.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a complete file is rewritten or the final newline changes.
    """
    complete = tmp_path / "complete.yaml"
    complete.write_text("Solutions:\n- SolutionIndex: 0\n  SolutionUID: 0u1c\n", encoding="utf-8")
    os.utime(complete, ns=(1, 1))
    no_newline = tmp_path / "no_newline.yaml"
    no_newline.write_text("Solutions:\n- SolutionIndex: 0", encoding="utf-8")

    assert fill_missing_solution_uids([complete, no_newline]) == {complete: 0, no_newline: 1}

    assert complete.stat().st_mtime_ns == 1
    text = no_newline.read_text(encoding="utf-8")
    assert not text.endswith("\n")
    assert text.splitlines()[:2] == ["Solutions:", "- SolutionIndex: 0"]


def test_fill_missing_raises_for_missing_file_or_corpus(tmp_path: Path) -> None:
    """A missing logic file or corpus directory raises ``FileNotFoundError``.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a missing path is accepted.
    """
    yaml_path = tmp_path / "logic.yaml"
    yaml_path.write_text("Solutions: []\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Logic YAML not found"):
        fill_missing_solution_uids([tmp_path / "missing.yaml"])
    with pytest.raises(FileNotFoundError, match="Corpus directory not found"):
        fill_missing_solution_uids([yaml_path], corpus=tmp_path / "no-corpus")


def test_main_fill_missing_reports_each_filled_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--fill-missing`` prints a line per filled file and a total.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        capsys: Pytest stdout/stderr capture fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the CLI fails or prints the wrong report.
    """
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    missing = tmp_path / "missing.yaml"
    missing.write_text("Solutions:\n- SolutionIndex: 0\n- SolutionIndex: 1\n", encoding="utf-8")
    complete = tmp_path / "complete.yaml"
    complete.write_text("Solutions:\n- SolutionIndex: 0\n  SolutionUID: 0u1c\n", encoding="utf-8")

    rc = main(["--fill-missing", "--corpus", str(corpus), str(missing), str(complete)])

    assert rc == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{missing}: added 2 SolutionUID line(s)",
        "Added 2 SolutionUID line(s) to 2 file(s)",
    ]
    assert len(stored_solution_uids([missing])) == 2


def test_main_fill_missing_returns_error_on_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``--fill-missing`` reports a missing file or a failed draw and returns 1.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        capsys: Pytest stdout/stderr capture fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If an error does not return 1 with a message.
    """
    assert main(["--fill-missing", str(tmp_path / "missing.yaml")]) == 1
    assert "Logic YAML not found" in capsys.readouterr().err

    def fail_fill(paths: list[Path], *, corpus: Path | None = None) -> dict[Path, int]:
        """Fail like an exhausted UID draw.

        Args:
            paths: Unused logic files.
            corpus: Unused corpus directory.

        Returns:
            Never returns.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("could not draw a unique SolutionUID")

    monkeypatch.setattr(TensileGenerateUID, "fill_missing_solution_uids", fail_fill)
    assert main(["--fill-missing", str(tmp_path / "any.yaml")]) == 1
    assert "could not draw" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--fill-missing", "--inplace", "a.yaml"], "--inplace applies to --index only"),
        (["--index", "0", "a.yaml", "b.yaml"], "--index takes exactly one yaml_file"),
        (["--index", "0", "--corpus", "c", "a.yaml"], "--corpus applies to --fill-missing only"),
        (["--index", "0", "--fill-missing", "a.yaml"], "not allowed with argument"),
        (["a.yaml"], "one of the arguments --index --fill-missing is required"),
    ],
)
def test_main_rejects_mixed_modes(
    argv: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Options from the other mode, or no mode at all, are usage errors.

    Args:
        argv: Command-line arguments.
        message: Expected part of the usage error.
        capsys: Pytest stdout/stderr capture fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the arguments are accepted.
    """
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err
