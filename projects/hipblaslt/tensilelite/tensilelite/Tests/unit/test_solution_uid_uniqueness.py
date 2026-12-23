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


_SOLUTION_KEYS = ("SolutionIndex", "SolutionUID", "ExternalUID")
# A line that can hold one of _SOLUTION_KEYS starts with its plain or quoted text.
_KEY_STARTS = ("Solution", "ExternalUID", '"', "'")


def _block_key(content: str) -> Optional[Tuple[str, str]]:
    """Split a block mapping line into its key, as PyYAML loads it, and the rest.

    A plain key ends at the first colon. A single- or double-quoted key is
    loaded by PyYAML, so ``"SolutionUID": 0u3E`` and ``'ExternalUID': 0u3F``
    name the same keys as their plain spellings.

    Args:
        content: The line from its first non-space character.

    Returns:
        The key and the text after its colon, or None when the line is not a
        key and value.

    Raises:
        ValueError: If a quoted key is not valid YAML.
    """
    quote = content[:1]
    if quote not in ('"', "'"):
        key, colon, value = content.partition(":")
        return (key.rstrip(), value) if colon else None
    end = 1
    while True:
        end = content.find(quote, end)
        if end < 0:
            return None
        if quote == "'" and content[end + 1 : end + 2] == "'":
            end += 2
            continue
        backslashes = len(content[:end]) - len(content[:end].rstrip("\\"))
        if quote == '"' and backslashes % 2:
            end += 1
            continue
        break
    rest = content[end + 1 :].lstrip(" ")
    if not rest.startswith(":"):
        return None
    try:
        key = yaml.safe_load(content[: end + 1])
    except yaml.YAMLError as error:
        raise ValueError(f"unreadable YAML key {content[: end + 1]!r}") from error
    return str(key), rest[1:]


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
    """``SolutionIndex``, ``SolutionUID`` and ``ExternalUID`` text in one item."""

    __slots__ = ("key_column", "index", "uid", "external")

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
        self.external: Optional[str] = None

    def record(self, key: str, value: str, yaml_path: Path) -> None:
        """Store one ``SolutionIndex``, ``SolutionUID`` or ``ExternalUID`` value.

        Args:
            key: ``SolutionIndex``, ``SolutionUID`` or ``ExternalUID``.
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
        elif key == "ExternalUID":
            if self.external is not None:
                raise ValueError(
                    f"{yaml_path}: solution has two ExternalUID keys "
                    f"(SolutionIndex={self.index})"
                )
            self.external = value
        else:
            if self.uid is not None:
                raise ValueError(
                    f"{yaml_path}: solution has two SolutionUID keys "
                    f"(SolutionIndex={self.index})"
                )
            self.uid = value


def _flow_item(content: str, column: int, yaml_path: Path) -> _SolutionItem:
    """Read a sequence item written as a one-line flow mapping.

    Args:
        content: The item's text after its ``- ``, such as
            ``{SolutionIndex: 1, ExternalUID: 0u3F}``.
        column: Column of the item's text.
        yaml_path: File being scanned, for error messages.

    Returns:
        The item, holding the keys PyYAML loads from the mapping.

    Raises:
        ValueError: If the text is not one complete YAML flow mapping.
    """
    try:
        mapping = yaml.safe_load(content)
    except yaml.YAMLError as error:
        raise ValueError(
            f"{yaml_path}: unreadable flow mapping {content.strip()!r}; "
            "write a solution or stub that spans lines in block form"
        ) from error
    item = _SolutionItem(column)
    if isinstance(mapping, dict):
        for key in _SOLUTION_KEYS:
            if key in mapping:
                item.record(key, str(mapping[key]), yaml_path)
    return item


def _scan_yaml_file(
    yaml_path: Path,
) -> Tuple[List[Tuple[int, str, int]], int, List[Tuple[int, str, int]]]:
    """Extract SolutionUID entries and ExternalUID stubs from one logic YAML.

    The file is read once, line by line. Comment lines are skipped, and a key
    and its value are read as PyYAML loads them, so a quoted key counts. ``SolutionIndex`` and ``SolutionUID``
    are collected per sequence item, in either order, from block keys at the
    item's key column. This covers dict-format files, where solutions are top-level items
    under ``Solutions:``, and list-format files, where solutions are nested one
    level deeper. An item written as a one-line flow mapping, such as
    ``- {SolutionIndex: 1, ExternalUID: 0u3F}``, is parsed whole.

    An entry with an ``ExternalUID`` is a stub that names a solution in another
    file. It is not a solution, so it is neither a UID entry nor missing one.

    Args:
        yaml_path: Path to a logic YAML file.

    Returns:
        Tuple of (entries, missing_count, externals) where each entry is
        ``(SolutionUID, yaml_path, SolutionIndex)``, ``missing_count`` counts
        solutions without the field, and each external is
        ``(ExternalUID, yaml_path, SolutionIndex)``.

    Raises:
        ValueError: If a value is not valid YAML, a UID is malformed, zero, or
            out of range, an index is not an integer, a solution repeats a
            key, an entry has both a SolutionUID and an ExternalUID, or a UID
            has no ``SolutionIndex`` in the same item.
    """
    entries: List[Tuple[int, str, int]] = []
    externals: List[Tuple[int, str, int]] = []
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
        if item.index is None and item.uid is None and item.external is None:
            return
        if item.index is None:
            name = "SolutionUID" if item.uid is not None else "ExternalUID"
            raise ValueError(
                f"{yaml_path}: {name} {item.uid or item.external} has no SolutionIndex"
            )
        try:
            local_index = int(item.index)
        except ValueError as error:
            raise ValueError(f"{yaml_path}: bad SolutionIndex {item.index!r}") from error
        if item.external is not None and item.uid is not None:
            raise ValueError(
                f"{yaml_path} (SolutionIndex={local_index}): has both a SolutionUID "
                "and an ExternalUID"
            )
        if item.uid is None and item.external is None:
            missing += 1
            return
        try:
            uid = decode_solution_uid(item.uid or item.external)
        except ValueError as error:
            raise ValueError(
                f"{yaml_path} (SolutionIndex={local_index}): {error}"
            ) from error
        if uid == 0:
            name = "SolutionUID" if item.uid is not None else "ExternalUID"
            raise ValueError(
                f"Stored {name} must not be zero: {yaml_path} "
                f"(SolutionIndex={local_index})"
            )
        if item.external is not None:
            externals.append((uid, str(yaml_path), local_index))
        else:
            entries.append((uid, str(yaml_path), local_index))

    top_column = -1
    with yaml_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            content = line.lstrip(" ")
            column = len(line) - len(content)
            if (
                column >= top_column
                and not content.startswith("- ")
                and not content.startswith(_KEY_STARTS)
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
                if content.startswith("{"):
                    # A backslash may be an escape that spells a key.
                    if "\\" in content or any(key in content for key in _SOLUTION_KEYS):
                        close(_flow_item(content, column, yaml_path))
                    continue
                content = content.rstrip()
                if ": " in content or content.endswith(":"):
                    stack.append(_SolutionItem(column))
                    top_column = column
            elif content.startswith(_KEY_STARTS):
                content = content.rstrip()
            else:
                continue

            if column != top_column:
                continue
            parsed = _block_key(content)
            if parsed is None:
                continue
            key, value = parsed
            if key in _SOLUTION_KEYS:
                stack[-1].record(key, _yaml_value(value), yaml_path)

    while stack:
        close(stack.pop())
    return entries, missing, externals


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

    entries, missing, _ = _scan_yaml_file(logic)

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

    entries, missing, _ = _scan_yaml_file(logic)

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
        (
            "- SolutionIndex: 0\n  SolutionUID: 0u3E\n  ExternalUID: 0u3F\n",
            "both a SolutionUID and an ExternalUID",
        ),
        (
            "- ExternalUID: 0u3F\n  SolutionIndex: 0\n  SolutionUID: 0u3E\n",
            "both a SolutionUID and an ExternalUID",
        ),
        ("- SolutionIndex: 0\n  ExternalUID: 0u0\n", "ExternalUID must not be zero"),
        (
            "- SolutionIndex: 0\n  ExternalUID: 0u3E\n  ExternalUID: 0u3F\n",
            "two ExternalUID keys",
        ),
        ("- ExternalUID: 0u3E\n", "ExternalUID 0u3E has no SolutionIndex"),
    ],
    ids=[
        "zero",
        "repeated-key",
        "no-index",
        "leading-zero",
        "uid-and-external",
        "external-first",
        "zero-external",
        "repeated-external",
        "external-no-index",
    ],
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

    assert _scan_yaml_file(logic) == ([(expected, str(logic), 0)], 0, [])


def test_scan_keeps_stubs_out_of_the_solutions(tmp_path: Path) -> None:
    """Verify an ExternalUID stub is reported apart from the solutions.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the stub is counted as a solution or as missing.
    """
    logic = tmp_path / "stub.yaml"
    logic.write_text(
        "Solutions:\n"
        "- SolutionIndex: 0\n"
        "  SolutionUID: 0u3E\n"
        "- ExternalUID: 0u3F  # served by another file\n"
        "  SolutionIndex: 1\n",
        encoding="utf-8",
    )

    path = str(logic)
    assert _scan_yaml_file(logic) == (
        [(decode_solution_uid("0u3E"), path, 0)],
        0,
        [(decode_solution_uid("0u3F"), path, 1)],
    )


@pytest.mark.parametrize(
    "solutions",
    [
        '- "SolutionIndex": 0\n  "SolutionUID": 0u3E\n- \'SolutionIndex\': 1\n  \'ExternalUID\': 0u3F\n',
        '- SolutionIndex: 0\n  "SolutionUID" : 0u3E\n- "ExternalUID": 0u3F\n  SolutionIndex: 1\n',
        '- {"SolutionIndex": 0, "SolutionUID": 0u3E}\n- {SolutionIndex: 1, "Ext\\x65rnalUID": 0u3F}\n',
    ],
    ids=["quoted-keys", "mixed-and-spaced", "flow-with-escape"],
)
def test_scan_reads_quoted_keys_as_pyyaml_does(tmp_path: Path, solutions: str) -> None:
    """Verify a quoted key names the same field as its plain spelling.

    TensileCreateLibrary loads logic with PyYAML, which reads ``"SolutionUID"``
    as ``SolutionUID``.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        solutions: The ``Solutions`` items, with quoted keys.

    Returns:
        None.

    Raises:
        AssertionError: If the scan reads other keys than PyYAML.
    """
    logic = tmp_path / "quoted.yaml"
    logic.write_text("Solutions:\n" + solutions, encoding="utf-8")
    loaded = yaml.safe_load(logic.read_text(encoding="utf-8"))["Solutions"]
    assert loaded[0]["SolutionUID"] == "0u3E" and loaded[1]["ExternalUID"] == "0u3F"

    path = str(logic)
    assert _scan_yaml_file(logic) == (
        [(decode_solution_uid("0u3E"), path, 0)],
        0,
        [(decode_solution_uid("0u3F"), path, 1)],
    )


def test_scan_rejects_an_unreadable_quoted_key(tmp_path: Path) -> None:
    """Verify a quoted key PyYAML cannot load is an error, not a skipped line.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the scan accepts the key.
    """
    logic = tmp_path / "bad.yaml"
    logic.write_text('Solutions:\n- SolutionIndex: 0\n  "Solution\\qUID": 0u3E\n', encoding="utf-8")

    with pytest.raises(ValueError, match="unreadable YAML key"):
        _scan_yaml_file(logic)


def test_scan_reads_flow_mapping_items(tmp_path: Path) -> None:
    """Verify one-line flow-mapping items are read like block ones.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a flow-mapping solution or stub is missed.
    """
    logic = tmp_path / "flow.yaml"
    logic.write_text(
        "- {MinimumRequiredVersion: 5.0.0}\n"
        "- gfx950\n"
        "- - {SolutionIndex: 0, SolutionUID: 0u3E}\n"
        "  - {SolutionIndex: 1, ExternalUID: 0u3F}  # inline stub\n"
        "  - SolutionIndex: 2\n"
        "    ExternalUID: 0u40\n",
        encoding="utf-8",
    )

    path = str(logic)
    assert _scan_yaml_file(logic) == (
        [(decode_solution_uid("0u3E"), path, 0)],
        0,
        [(decode_solution_uid("0u3F"), path, 1), (decode_solution_uid("0u40"), path, 2)],
    )

    logic.write_text(
        "Solutions:\n- {SolutionIndex: 0, ExternalUID: 0u3F,\n  KernelNameMin: k}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unreadable flow mapping"):
        _scan_yaml_file(logic)


def collect_solution_uids(
    logic_root: Path,
    *,
    process_count: int,
) -> Tuple[List[Tuple[int, str, int]], int, List[Tuple[int, str, int]]]:
    """Collect SolutionUID values and ExternalUID stubs using multiple processes.

    Args:
        logic_root: Root directory containing logic YAML files.
        process_count: Number of worker processes to use.

    Returns:
        Tuple of all ``(uid, yaml_path, local_index)`` entries, the total
        missing count, and all ``(uid, yaml_path, local_index)`` stubs.
    """
    yaml_files = _collect_yaml_files(logic_root)
    if not yaml_files:
        return [], 0, []

    process_count = max(1, min(process_count, len(yaml_files)))
    ctx = mp.get_context("spawn")
    all_entries: List[Tuple[int, str, int]] = []
    all_externals: List[Tuple[int, str, int]] = []
    total_missing = 0
    with ctx.Pool(process_count) as pool:
        for entries, missing, externals in pool.imap(_scan_yaml_file, yaml_files):
            all_entries.extend(entries)
            all_externals.extend(externals)
            total_missing += missing
    return all_entries, total_missing, all_externals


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


def logic_architecture(yaml_path: str) -> Optional[str]:
    """Read the architecture a logic YAML is for from the head of the file.

    A dict-format file has a top-level ``ArchitectureName``; a list-format file
    has the architecture as its third top-level item, either the bare name or a
    mapping with an ``Architecture`` key, such as
    ``{Architecture: gfx942, CUCount: 304}``. Keys and values are read as
    PyYAML loads them, quoted or not.

    Args:
        yaml_path: Path to a logic YAML.

    Returns:
        The architecture name, or None when the head of the file has none.

    Raises:
        OSError: If the file cannot be read.
    """
    items = 0
    dict_format = False
    with open(yaml_path, encoding="utf-8") as stream:
        for _, line in zip(range(256), stream):
            parsed = _block_key(line) if line[:1] not in ("-", " ", "#") else None
            if parsed is not None:
                key, value = parsed
                if key == "ArchitectureName":
                    try:
                        name = _yaml_value(value)
                    except ValueError:
                        return None
                    return name if name and name != "None" else None
                if key == "ProblemType":
                    return None
            if line.strip() and not line.startswith(("-", " ", "#")):
                dict_format = True
            if not dict_format and line.startswith("- "):
                items += 1
                if items == 3:
                    try:
                        value = yaml.safe_load(line[2:])
                    except yaml.YAMLError:
                        return None
                    if isinstance(value, dict):
                        value = value.get("Architecture")
                    return value if isinstance(value, str) and value else None
    return None


def find_stubs_without_a_target(
    entries: List[Tuple[int, str, int]],
    externals: List[Tuple[int, str, int]],
) -> List[Tuple[int, str, int, str]]:
    """Find the stubs whose ExternalUID no solution of their architecture stores.

    TensileCreateLibrary resolves a stub within its own architecture, so a UID
    that only another architecture's logic stores fails that build.

    Args:
        entries: SolutionUID entries from :func:`collect_solution_uids`.
        externals: ExternalUID stubs from :func:`collect_solution_uids`.

    Returns:
        ``(ExternalUID, yaml_path, SolutionIndex, reason)`` for each such stub.

    Raises:
        OSError: If a logic file cannot be read.
    """
    stub_uids = {uid for uid, _, _ in externals}
    architectures: Dict[str, Optional[str]] = {}

    def architecture(yaml_path: str) -> Optional[str]:
        """Read a file's architecture once.

        Args:
            yaml_path: Path to a logic YAML.

        Returns:
            Its architecture, as :func:`logic_architecture` reads it.

        Raises:
            OSError: If the file cannot be read.
        """
        if yaml_path not in architectures:
            architectures[yaml_path] = logic_architecture(yaml_path)
        return architectures[yaml_path]

    holders: Dict[int, set] = {}
    for uid, yaml_path, _ in entries:
        if uid in stub_uids:
            holders.setdefault(uid, set()).add(architecture(yaml_path))

    found = []
    for uid, yaml_path, local_index in externals:
        if uid not in holders:
            found.append((uid, yaml_path, local_index, "no logic file stores it"))
            continue
        own = architecture(yaml_path)
        if own not in holders[uid]:
            others = ", ".join(sorted(str(arch) for arch in holders[uid]))
            found.append(
                (uid, yaml_path, local_index, f"only {others} logic stores it, not {own}")
            )
    return found


@pytest.fixture(name="logic_root")
def fixture_logic_root() -> Path:
    """Resolve the logic YAML root, overridable via ``HIPBLASLT_LOGIC_ROOT``.

    Returns:
        Path to ``Logic/`` under the hipBLASLt library tree.
    """
    return require_logic_root()


@needs_logic_corpus
def test_solution_uid_unique_across_logic_files(logic_root: Path) -> None:
    """All present SolutionUID values must be unique repo-wide.

    Every ExternalUID must also name a SolutionUID that a logic file of the
    stub's architecture stores. TensileCreateLibrary checks the rest of the
    rule (ProblemType, chip IDs) when it builds.

    Args:
        logic_root: Root directory containing logic YAML files.

    Returns:
        None.

    Raises:
        pytest.fail.Exception: If a UID repeats, a stub names no solution, or
            strict mode is on and a solution has no UID.
    """
    process_count = int(os.environ.get("HIPBLASLT_UID_TEST_PROCESSES", "8"))
    entries, missing, externals = collect_solution_uids(
        logic_root, process_count=process_count
    )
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

    unresolved = find_stubs_without_a_target(entries, externals)
    if unresolved:
        lines = ["ExternalUID names no SolutionUID of its architecture:"]
        for uid, yaml_path, local_index, reason in sorted(unresolved):
            lines.append(
                f"  {yaml_path} (SolutionIndex={local_index}): "
                f"{encode_solution_uid(uid)}: {reason}"
            )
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


def test_corpus_check_fails_on_a_stub_naming_no_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stub passes when another file holds its UID and fails otherwise.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a resolvable stub fails or a dangling one passes.
    """
    monkeypatch.setenv("HIPBLASLT_UID_TEST_PROCESSES", "1")
    monkeypatch.delenv(STRICT_ENV, raising=False)
    (tmp_path / "a.yaml").write_text(
        "Solutions:\n- SolutionIndex: 0\n  SolutionUID: 0u3E\n", encoding="utf-8"
    )
    stub = tmp_path / "b.yaml"
    stub.write_text(
        "Solutions:\n- SolutionIndex: 0\n  ExternalUID: 0u3E\n", encoding="utf-8"
    )
    test_solution_uid_unique_across_logic_files(tmp_path)

    stub.write_text(
        "Solutions:\n- SolutionIndex: 0\n  ExternalUID: 0u3F\n", encoding="utf-8"
    )
    with pytest.raises(pytest.fail.Exception, match="names no SolutionUID") as failure:
        test_solution_uid_unique_across_logic_files(tmp_path)
    assert f"{stub} (SolutionIndex=0): 0u3F: no logic file stores it" in str(failure.value)

    stub.write_text("Solutions:\n- {SolutionIndex: 0, ExternalUID: 0u3E}\n", encoding="utf-8")
    test_solution_uid_unique_across_logic_files(tmp_path)

    stub.write_text("Solutions:\n- {SolutionIndex: 0, ExternalUID: 0u3F}\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception, match="names no SolutionUID") as failure:
        test_solution_uid_unique_across_logic_files(tmp_path)
    assert f"{stub} (SolutionIndex=0): 0u3F: no logic file stores it" in str(failure.value)


@pytest.mark.parametrize("quote", ['"', "'"])
def test_corpus_check_resolves_a_stub_with_quoted_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quote: str
) -> None:
    """A stub with quoted keys passes with a target and fails without one.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.
        quote: The quote around every key.

    Returns:
        None.

    Raises:
        AssertionError: If the quoted stub is skipped, so a dangling one passes,
            or a resolvable one fails.
    """
    monkeypatch.setenv("HIPBLASLT_UID_TEST_PROCESSES", "1")
    monkeypatch.delenv(STRICT_ENV, raising=False)
    q = quote
    (tmp_path / "a.yaml").write_text(
        f"{q}ArchitectureName{q}: {q}gfx950{q}\n{q}Solutions{q}:\n"
        f"- {q}SolutionIndex{q}: 0\n  {q}SolutionUID{q}: 0u3E\n",
        encoding="utf-8",
    )
    stub = tmp_path / "b.yaml"

    def write_stub(uid: str) -> None:
        """Write the stub naming ``uid``.

        Args:
            uid: The ExternalUID text.

        Returns:
            None.

        Raises:
            OSError: If the file cannot be written.
        """
        stub.write_text(
            f"{q}ArchitectureName{q}: gfx950  # quoted keys\n{q}Solutions{q}:\n"
            f"- {q}SolutionIndex{q}: 0\n  {q}ExternalUID{q}: {uid}\n",
            encoding="utf-8",
        )

    write_stub("0u3E")
    test_solution_uid_unique_across_logic_files(tmp_path)

    write_stub("0u3F")
    with pytest.raises(pytest.fail.Exception, match="names no SolutionUID") as failure:
        test_solution_uid_unique_across_logic_files(tmp_path)
    assert f"{stub} (SolutionIndex=0): 0u3F: no logic file stores it" in str(failure.value)


def test_corpus_check_fails_on_a_stub_naming_another_architectures_solution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stub resolves only within its architecture, in either logic format.

    Args:
        tmp_path: Pytest temporary-directory fixture.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If a same-architecture stub fails or a cross-architecture
            one passes.
    """
    monkeypatch.setenv("HIPBLASLT_UID_TEST_PROCESSES", "1")
    monkeypatch.delenv(STRICT_ENV, raising=False)
    target = tmp_path / "a.yaml"
    target.write_text(
        "- {MinimumRequiredVersion: 4.33.0}\n- gfx950\n- gfx950\n- [Device 75a0]\n"
        "- {}\n- - SolutionIndex: 0\n    SolutionUID: 0u3E\n",
        encoding="utf-8",
    )
    stub = tmp_path / "b.yaml"
    stub.write_text(
        "ArchitectureName: gfx950\nSolutions:\n- SolutionIndex: 0\n  ExternalUID: 0u3E\n",
        encoding="utf-8",
    )
    test_solution_uid_unique_across_logic_files(tmp_path)

    stub.write_text(
        "ArchitectureName: gfx942\nSolutions:\n- SolutionIndex: 0\n  ExternalUID: 0u3E\n",
        encoding="utf-8",
    )
    with pytest.raises(pytest.fail.Exception, match="of its architecture") as failure:
        test_solution_uid_unique_across_logic_files(tmp_path)
    assert f"{stub} (SolutionIndex=0): 0u3E: only gfx950 logic stores it, not gfx942" in str(
        failure.value
    )


def test_logic_architecture_reads_both_formats(tmp_path: Path) -> None:
    """The architecture comes from ArchitectureName or the third list item.

    Args:
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If an architecture is misread.
    """
    dict_file = tmp_path / "dict.yaml"
    dict_file.write_text("MinimumRequiredVersion: 5.0.0\nArchitectureName: gfx950\n")
    list_file = tmp_path / "list.yaml"
    list_file.write_text("- {MinimumRequiredVersion: 4.33.0}\n- aldebaran\n- gfx90a\n- [Device 0050]\n")
    neither = tmp_path / "neither.yaml"
    neither.write_text("Solutions:\n- SolutionIndex: 0\n- SolutionIndex: 1\n- SolutionIndex: 2\n")
    mapping_file = tmp_path / "mapping.yaml"
    mapping_file.write_text(
        "- {MinimumRequiredVersion: 5.0.0}\n- aquavanjaram\n- {Architecture: gfx942, CUCount: 304}\n"
    )
    no_architecture = tmp_path / "no_architecture.yaml"
    no_architecture.write_text("- {MinimumRequiredVersion: 5.0.0}\n- aquavanjaram\n- {CUCount: 304}\n")
    assert logic_architecture(str(dict_file)) == "gfx950"
    assert logic_architecture(str(list_file)) == "gfx90a"
    assert logic_architecture(str(mapping_file)) == "gfx942"
    assert logic_architecture(str(no_architecture)) is None
    assert logic_architecture(str(neither)) is None

    for text in ('"ArchitectureName": gfx950\n', "ArchitectureName: 'gfx950'  # quoted\n"):
        dict_file.write_text("MinimumRequiredVersion: 5.0.0\n" + text)
        assert logic_architecture(str(dict_file)) == "gfx950", text
