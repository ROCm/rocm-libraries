# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Verify SolutionUID uniqueness across shipped logic YAML files."""

from __future__ import annotations

import importlib.util
import multiprocessing as mp
import os
import warnings
from pathlib import Path
from types import ModuleType
from typing import Dict, List, Optional, Tuple

import pytest
import yaml


def _load_solution_id_gen() -> ModuleType:
    """Load SolutionIdGen by file path.

    This keeps the corpus test runnable on a Python with only pytest and
    PyYAML, without tensilelite or rocisa installed, as ``logic_corpus.py``
    requires.

    Args:
        None.

    Returns:
        The loaded ``SolutionIdGen`` module.

    Raises:
        FileNotFoundError: If ``SolutionIdGen.py`` is missing.
        ImportError: If the module spec or loader cannot be created.
    """
    module_path = Path(__file__).resolve().parents[2] / "SolutionIdGen.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"SolutionIdGen.py not found: {module_path}")
    spec = importlib.util.spec_from_file_location("tensile_solution_id_gen", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load SolutionIdGen from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_solution_id_gen = _load_solution_id_gen()
decode_solution_uid = _solution_id_gen.decode_solution_uid
encode_solution_uid = _solution_id_gen.encode_solution_uid

from logic_corpus import needs_logic_corpus, require_logic_root

pytestmark = pytest.mark.unit

# The enforcement point for the corpus check below is the logic-corpus
# component job (tox -e logic-corpus), which runs whenever the logic changes
# and sets HIPBLASLT_REQUIRE_LOGIC_CORPUS so a missing corpus fails there.
# Elsewhere it is a convenience signal that skips when the corpus is absent.
STRICT_ENV = "HIPBLASLT_REQUIRE_SOLUTION_UID"


def _collect_yaml_files(logic_root: Path) -> List[Path]:
    """Return logic YAML files that contain solution definitions.

    Args:
        logic_root: Root directory containing arch/datatype logic trees.

    Returns:
        Sorted list of YAML file paths.
    """
    asm_full = logic_root / "asm_full"
    if asm_full.is_dir():
        return sorted(asm_full.rglob("*.yaml"))
    return sorted(logic_root.rglob("*.yaml"))


def test_collect_yaml_files_includes_all_yaml_names(tmp_path: Path) -> None:
    """Verify discovery does not require the ``_UserArgs.yaml`` suffix.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If any YAML file under ``asm_full`` is omitted.
    """
    asm_full = tmp_path / "asm_full"
    asm_full.mkdir()
    user_args = asm_full / "logic_UserArgs.yaml"
    conventional = asm_full / "logic.yaml"
    ignored = asm_full / "README.txt"
    user_args.touch()
    conventional.touch()
    ignored.touch()

    assert _collect_yaml_files(tmp_path) == [conventional, user_args]


_SOLUTION_KEYS = ("SolutionIndex", "SolutionUID")


def _yaml_value(text: str) -> str:
    """Return the value PyYAML loads from the text after a key's colon.

    Text without a quote or ``#`` is returned stripped, which is what PyYAML
    loads for it. Other text is parsed by PyYAML.

    Args:
        text: Text after the colon on one line.

    Returns:
        The loaded value as text.

    Raises:
        ValueError: If PyYAML cannot parse the text.
    """
    if "#" not in text and '"' not in text and "'" not in text:
        return text.strip()
    try:
        return str(yaml.safe_load(text))
    except yaml.YAMLError as error:
        raise ValueError(f"unreadable YAML value {text.strip()!r}") from error


class _SolutionItem:
    """``SolutionIndex`` and ``SolutionUID`` text seen in one sequence item."""

    __slots__ = ("key_column", "index", "uid")

    def __init__(self, key_column: int) -> None:
        """Start an item whose mapping keys begin at ``key_column``.

        Args:
            key_column: Column of the item's first mapping key.

        Returns:
            None.
        """
        self.key_column = key_column
        self.index: Optional[str] = None
        self.uid: Optional[str] = None

    def record(self, key: str, value: str, yaml_path: Path) -> None:
        """Store one ``SolutionIndex`` or ``SolutionUID`` value.

        Args:
            key: ``SolutionIndex`` or ``SolutionUID``.
            value: The value text after the colon.
            yaml_path: File being scanned, for error messages.

        Returns:
            None.

        Raises:
            ValueError: If the item already has a value for ``key``.
        """
        if key == "SolutionIndex":
            if self.index is not None:
                raise ValueError(f"{yaml_path}: solution has two SolutionIndex keys")
            self.index = value
        else:
            if self.uid is not None:
                raise ValueError(
                    f"{yaml_path}: solution has two SolutionUID keys "
                    f"(SolutionIndex={self.index})"
                )
            self.uid = value


def _scan_yaml_file(yaml_path: Path) -> Tuple[List[Tuple[int, str, int]], int]:
    """Extract SolutionUID entries from one logic YAML.

    The file is read once, line by line. Comment lines are skipped, and a
    value is read as PyYAML loads it. ``SolutionIndex`` and ``SolutionUID``
    are collected per sequence item, in either order, from block keys at the
    item's key column. This covers dict-format files, where solutions are top-level items
    under ``Solutions:``, and list-format files, where solutions are nested one
    level deeper. Logic files do not write solutions as flow mappings.

    Args:
        yaml_path: Path to a logic YAML file.

    Returns:
        Tuple of (entries, missing_count) where each entry is
        ``(SolutionUID, yaml_path, SolutionIndex)`` and
        ``missing_count`` counts solutions without the field.

    Raises:
        ValueError: If a value is not valid YAML, a UID is malformed, zero, or
            out of range, an index is not an integer, a solution repeats either
            key, or a UID has no ``SolutionIndex`` in the same item.
    """
    entries: List[Tuple[int, str, int]] = []
    missing = 0
    stack: List[_SolutionItem] = []

    def close(item: _SolutionItem) -> None:
        """Record a finished item that names a solution.

        Args:
            item: Item whose last line has been read.

        Returns:
            None.

        Raises:
            ValueError: If the item's index or UID is invalid.
        """
        nonlocal missing
        if item.index is None and item.uid is None:
            return
        if item.index is None:
            raise ValueError(f"{yaml_path}: SolutionUID {item.uid} has no SolutionIndex")
        try:
            local_index = int(item.index)
        except ValueError as error:
            raise ValueError(f"{yaml_path}: bad SolutionIndex {item.index!r}") from error
        if item.uid is None:
            missing += 1
            return
        try:
            uid = decode_solution_uid(item.uid)
        except ValueError as error:
            raise ValueError(
                f"{yaml_path} (SolutionIndex={local_index}): {error}"
            ) from error
        if uid == 0:
            raise ValueError(
                f"Stored SolutionUID must not be zero: {yaml_path} "
                f"(SolutionIndex={local_index})"
            )
        entries.append((uid, str(yaml_path), local_index))

    top_column = -1
    with yaml_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            content = line.lstrip(" ")
            column = len(line) - len(content)
            if (
                column >= top_column
                and not content.startswith("- ")
                and not content.startswith("Solution")
            ):
                continue
            if not content or content.isspace() or content.startswith("#"):
                continue
            if column < top_column:
                while stack and stack[-1].key_column > column:
                    close(stack.pop())
                top_column = stack[-1].key_column if stack else -1

            if content.startswith("- "):
                if ":" not in content:
                    continue
                while content.startswith("- "):
                    content = content[2:]
                    stripped = content.lstrip(" ")
                    column += 2 + len(content) - len(stripped)
                    content = stripped
                content = content.rstrip()
                if ": " in content or content.endswith(":"):
                    stack.append(_SolutionItem(column))
                    top_column = column
            elif content.startswith("Solution"):
                content = content.rstrip()
            else:
                continue

            if column != top_column or not content.startswith("Solution"):
                continue
            key, _, value = content.partition(":")
            key = key.rstrip()
            if key in _SOLUTION_KEYS:
                stack[-1].record(key, _yaml_value(value), yaml_path)

    while stack:
        close(stack.pop())
    return entries, missing


def test_scan_handles_reordered_keys_and_comments(tmp_path: Path) -> None:
    """Verify the scan groups keys by item and ignores comments.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If any solution is attributed to the wrong UID or index.
    """
    logic = tmp_path / "dict.yaml"
    logic.write_text(
        "ProblemType:\n"
        "  SolutionIndex: 99\n"
        "Solutions:\n"
        "- SolutionUID: 0u3E  # written before the index\n"
        "  SolutionIndex: 0\n"
        "  Nested:\n"
        "    SolutionUID: 0u5\n"
        "# between items\n"
        "- SolutionIndex: 1  # index comment\n"
        "  # SolutionUID: 0u3E\n"
        "  SolutionUID: 0u3F\n"
        "- SolutionIndex: 2\n"
        "ExactLogic:\n"
        "- - [64, 64, 1, 64]\n"
        "  - [0, 1.0]\n",
        encoding="utf-8",
    )

    entries, missing = _scan_yaml_file(logic)

    path = str(logic)
    assert entries == [
        (decode_solution_uid("0u3E"), path, 0),
        (decode_solution_uid("0u3F"), path, 1),
    ]
    assert missing == 1


def test_scan_reads_list_format_solutions(tmp_path: Path) -> None:
    """Verify nested list-format solutions are read at their own key column.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a list-format solution is missed or misattributed.
    """
    logic = tmp_path / "list.yaml"
    logic.write_text(
        "- {MinimumRequiredVersion: 5.0.0}\n"
        "- gfx950\n"
        "- Activation: true\n"
        "  DataType: 0\n"
        "- - 1LDSBuffer: 0\n"
        "    SFCWGM:\n"
        "    - [1, 1]\n"
        "    SolutionIndex: 0\n"
        "    SolutionUID: 0u3E\n"
        "  - 1LDSBuffer: 1\n"
        "    SolutionUID: 0u3F\n"
        "    SolutionIndex: 1\n"
        "- [2, 3, 0, 1]\n"
        "- - - [64, 64, 1, 64]\n"
        "    - [0, 1.0]\n",
        encoding="utf-8",
    )

    entries, missing = _scan_yaml_file(logic)

    path = str(logic)
    assert entries == [
        (decode_solution_uid("0u3E"), path, 0),
        (decode_solution_uid("0u3F"), path, 1),
    ]
    assert missing == 0


@pytest.mark.parametrize(
    ("solutions", "message"),
    [
        ("- SolutionIndex: 0\n  SolutionUID: 0u0\n", "must not be zero"),
        (
            "- SolutionIndex: 0\n  SolutionUID: 0u3E # comment\n  SolutionUID: 0u3F\n",
            "two SolutionUID keys",
        ),
        ("- SolutionUID: 0u3E\n  KernelNameMin: k\n", "has no SolutionIndex"),
        ("- SolutionIndex: 0\n  SolutionUID: 0u03E\n", "leading zeros"),
    ],
    ids=["zero", "repeated-key", "no-index", "leading-zero"],
)
def test_scan_rejects_invalid_solutions(
    tmp_path: Path, solutions: str, message: str
) -> None:
    """Verify invalid UID entries still fail the scan.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        solutions: ``Solutions`` block containing one invalid entry.
        message: Text the ``ValueError`` must contain.

    Returns:
        None.

    Raises:
        AssertionError: If the scan accepts the invalid entry.
    """
    logic = tmp_path / "bad.yaml"
    logic.write_text("Solutions:\n" + solutions, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        _scan_yaml_file(logic)


@pytest.mark.parametrize(
    "uid_text",
    [
        "0u123",
        "0u123 # comment",
        "0u123# comment",
        '"0u123" # comment',
        '"0u123 # comment"',
        "0U123 # comment",
        '"0u123',
    ],
    ids=[
        "plain",
        "comment",
        "glued-comment",
        "quoted",
        "hash-in-quotes",
        "uppercase-prefix",
        "unterminated-quote",
    ],
)
def test_scan_reads_the_uid_pyyaml_loads(tmp_path: Path, uid_text: str) -> None:
    """Verify the scan accepts a UID exactly when a full PyYAML load does.

    TensileCreateLibrary loads logic with ``LibraryIO.readYAML``, a PyYAML
    safe loader, and decodes the value it gets.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        uid_text: Text written after ``SolutionUID:``.

    Returns:
        None.

    Raises:
        AssertionError: If the scan and the full load disagree.
    """
    logic = tmp_path / "logic.yaml"
    logic.write_text(
        "Solutions:\n- SolutionIndex: 0\n  SolutionUID: " + uid_text + "\n",
        encoding="utf-8",
    )
    try:
        loaded = yaml.safe_load(logic.read_text(encoding="utf-8"))
        expected = decode_solution_uid(str(loaded["Solutions"][0]["SolutionUID"]))
    except (yaml.YAMLError, ValueError):
        with pytest.raises(ValueError):
            _scan_yaml_file(logic)
        return

    assert _scan_yaml_file(logic) == ([(expected, str(logic), 0)], 0)


def collect_solution_uids(
    logic_root: Path,
    *,
    process_count: int,
) -> Tuple[List[Tuple[int, str, int]], int]:
    """Collect SolutionUID values using multiple processes.

    Args:
        logic_root: Root directory containing logic YAML files.
        process_count: Number of worker processes to use.

    Returns:
        Tuple of all ``(uid, yaml_path, local_index)`` entries and total missing count.
    """
    yaml_files = _collect_yaml_files(logic_root)
    if not yaml_files:
        return [], 0

    process_count = max(1, min(process_count, len(yaml_files)))
    ctx = mp.get_context("spawn")
    all_entries: List[Tuple[int, str, int]] = []
    total_missing = 0
    with ctx.Pool(process_count) as pool:
        for entries, missing in pool.imap(_scan_yaml_file, yaml_files):
            all_entries.extend(entries)
            total_missing += missing
    return all_entries, total_missing


def find_duplicate_uids(
    entries: List[Tuple[int, str, int]],
) -> Dict[int, List[Tuple[str, int]]]:
    """Find duplicate SolutionUID values.

    Args:
        entries: Output from :func:`collect_solution_uids`.

    Returns:
        Mapping from duplicate UID to list of ``(yaml_path, local SolutionIndex)``.
    """
    seen: Dict[int, List[Tuple[str, int]]] = {}
    for uid, yaml_path, local_index in entries:
        seen.setdefault(uid, []).append((yaml_path, local_index))
    return {uid: locations for uid, locations in seen.items() if len(locations) > 1}


@pytest.fixture(name="logic_root")
def fixture_logic_root() -> Path:
    """Resolve the logic YAML root, overridable via ``HIPBLASLT_LOGIC_ROOT``.

    Returns:
        Path to ``Logic/`` under the hipBLASLt library tree.
    """
    return require_logic_root()


@needs_logic_corpus
def test_solution_uid_unique_across_logic_files(logic_root: Path) -> None:
    """All present SolutionUID values must be unique repo-wide."""
    process_count = int(os.environ.get("HIPBLASLT_UID_TEST_PROCESSES", "8"))
    entries, missing = collect_solution_uids(logic_root, process_count=process_count)
    if not entries and missing == 0:
        pytest.fail(f"No solution definitions found under {logic_root}")

    duplicates = find_duplicate_uids(entries)
    if duplicates:
        lines = ["Duplicate SolutionUID values detected:"]
        for uid, locations in sorted(duplicates.items()):
            lines.append(f"  uid {encode_solution_uid(uid)}:")
            for yaml_path, local_index in locations:
                lines.append(f"    {yaml_path} (SolutionIndex={local_index})")
        pytest.fail("\n".join(lines))

    strict = os.environ.get(STRICT_ENV, "").lower() in {"1", "true", "yes"}
    if strict and missing > 0:
        pytest.fail(
            f"{missing} solution(s) under {logic_root} are missing SolutionUID. "
            "Add them, changing no other line, from projects/hipblaslt/tensilelite with "
            "`python3 -m tensilelite.TensileGenerateUID --fill-missing --corpus "
            f"{logic_root} <logic files>`"
        )
    if missing > 0:
        warnings.warn(
            f"{missing} solution(s) under {logic_root} have no SolutionUID "
            f"(set {STRICT_ENV}=1 to fail on them)",
            stacklevel=1,
        )


def test_corpus_check_warns_or_fails_on_missing_uids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Solutions with no UID warn by default and fail in strict mode.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the missing solution is not warned about, or does
            not fail when ``HIPBLASLT_REQUIRE_SOLUTION_UID`` is set.
    """
    (tmp_path / "logic.yaml").write_text(
        "Solutions:\n- SolutionIndex: 0\n  SolutionUID: 0u3E\n- SolutionIndex: 1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HIPBLASLT_UID_TEST_PROCESSES", "1")

    monkeypatch.delenv(STRICT_ENV, raising=False)
    with pytest.warns(UserWarning, match="1 solution"):
        test_solution_uid_unique_across_logic_files(tmp_path)

    monkeypatch.setenv(STRICT_ENV, "1")
    with pytest.raises(pytest.fail.Exception, match="missing SolutionUID") as failure:
        test_solution_uid_unique_across_logic_files(tmp_path)
    assert "TensileGenerateUID --fill-missing" in str(failure.value)
