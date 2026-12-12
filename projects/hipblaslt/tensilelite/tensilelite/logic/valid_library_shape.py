# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""File-level shape checks for one logic library.

``dict_structure_errors`` requires the keys ``LibraryIO.parseLibraryLogicData``
reads. ``library_type_folder_errors`` requires ``LibraryType`` to match the
folder: ``Equality`` under ``Equality``, ``GridBased`` under ``GridBased``,
``Prediction`` under ``Origami``. ``solution_index_errors`` requires each
``SolutionIndex`` to be unique and each ``ExactLogic`` row to name an existing
one.

The folder rule for ``Equality`` and ``GridBased`` is
``merge_library.compareDestFolderToYaml``, the check ``TensileMergeLibrary``
already makes, so a library that merges into a folder also passes here.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional

from .. import merge_library

# Folders that hold one library type and nothing else. ``Origami_nta4`` and
# ``Origami_ntb4`` are Origami variants. ``StreamK`` holds Prediction libraries
# that were tuned for stream-K kernels.
PREDICTION_FOLDERS = ("Origami", "StreamK")
_ORIGAMI_PREFIX = "Origami"

# Keys ``parseLibraryLogicData`` reads from every dict library, and the two it
# also reads when the library is a matching table.
REQUIRED_ROOT_KEYS = (
    "MinimumRequiredVersion",
    "ScheduleName",
    "ArchitectureName",
    "ProblemType",
    "Solutions",
    "LibraryType",
)
MATCHING_ROOT_KEYS = ("IndexOrder", "ExactLogic")
_MATCHING_TYPES = ("Equality", "GridBased", "Range")

# Every ``LibraryType`` that ``LibraryIO.prepareLibraryLogicDict`` and
# ``SolutionLibrary`` build a library for.
KNOWN_LIBRARY_TYPES = ("Equality", "FreeSize", "GridBased", "MeshBased", "MLPClassification", "Prediction", "Range")
_SIZE_TABLE_TYPES = ("Equality", "GridBased")

# Position of each section in a list-format document (see parseLibraryLogicList).
LIST_SOLUTIONS = 5
LIST_INDEX_ORDER = 6
LIST_EXACT_LOGIC = 7
LIST_LIBRARY_TYPE = 11


def root_format(data: Any) -> str:
    """Classify a logic document root.

    Args:
        data: Parsed YAML document.

    Returns:
        ``list``, ``dict``, or ``other``.

    Raises:
        None.
    """
    if isinstance(data, list):
        return "list"
    if isinstance(data, dict):
        return "dict"
    return "other"


def section(data: Any, key: str, position: int) -> Any:
    """Read one section of a logic document in either format.

    Args:
        data: Parsed logic document.
        key: Dict-format root key.
        position: List-format index of the same section.

    Returns:
        The section value, or None when the document does not have it.

    Raises:
        None.
    """
    if isinstance(data, dict):
        return data.get(key)
    if isinstance(data, list) and len(data) > position:
        return data[position]
    return None


def solutions_of(data: Any) -> list[Any]:
    """Return the solution list from either logic format.

    Args:
        data: Parsed logic document.

    Returns:
        The solutions. A document without a solution list contributes nothing.

    Raises:
        None.
    """
    solutions = section(data, "Solutions", LIST_SOLUTIONS)
    return list(solutions) if isinstance(solutions, list) else []


def library_type(data: Any) -> str:
    """Return the tuning mode of a library in either format.

    A dict library stores it as ``LibraryType``. A dict that still carries the
    in-memory form (``Matching`` plus ``Library.distance``) reports the
    distance, as ``LibraryIO.prepareLibraryLogicDict`` records it. A list
    library stores it at index 11.

    Args:
        data: Parsed logic document.

    Returns:
        The mode, or an empty string when the document has none.

    Raises:
        None.
    """
    value = section(data, "LibraryType", LIST_LIBRARY_TYPE)
    if isinstance(data, dict) and value == "Matching":
        library = data.get("Library")
        value = library.get("distance") if isinstance(library, dict) else None
    return value if isinstance(value, str) else ""


def _present(data: dict[str, Any], key: str) -> bool:
    """Tell whether a dict library has a usable value for a root key.

    Args:
        data: Dict-format library logic.
        key: Root key.

    Returns:
        True when the key is set. ``Solutions`` must be a list and the
        matching-table keys only have to exist, since a library may have no
        sizes yet. Every other key must be non-empty.

    Raises:
        None.
    """
    if key in MATCHING_ROOT_KEYS:
        return key in data
    if key == "Solutions":
        return isinstance(data.get(key), list)
    return bool(data.get(key))


def dict_structure_errors(data: Any) -> list[str]:
    """Require the dict keys that ``parseLibraryLogicData`` reads.

    Args:
        data: Parsed logic document. List documents are not checked.

    Returns:
        One message listing the missing keys, or an empty list. A matching
        library (Equality, GridBased, Range) also needs ``IndexOrder`` and
        ``ExactLogic``.

    Raises:
        None.
    """
    if not isinstance(data, dict):
        return []
    required = list(REQUIRED_ROOT_KEYS)
    if library_type(data) in _MATCHING_TYPES:
        required += MATCHING_ROOT_KEYS
    missing = [key for key in required if not _present(data, key)]
    if not missing:
        return []
    return ["Dict library is missing " + ", ".join(missing) + "."]


def _folder_of(rel: str) -> str:
    """Return the name of the folder that holds a logic file.

    Args:
        rel: Repository-relative path.

    Returns:
        The parent folder name.

    Raises:
        None.
    """
    return Path(rel).parent.name


def _merge_rule_error(data: Any, rel: str) -> Optional[str]:
    """Run ``compareDestFolderToYaml`` for one file and return its message.

    Args:
        data: Parsed logic document.
        rel: Repository-relative path.

    Returns:
        The tool's message when it rejects the file, otherwise None.

    Raises:
        None.
    """
    try:
        merge_library.compareDestFolderToYaml(str(Path(rel).parent), rel, {"LibraryType": library_type(data)})
    except SystemExit as stop:
        return " ".join(str(stop.code).replace("[Error] ", "", 1).split())
    return None


def library_type_folder_errors(data: Any, rel: str) -> list[str]:
    """Require ``LibraryType`` to match the folder.

    ``Equality`` and ``GridBased`` follow ``compareDestFolderToYaml``.
    ``Prediction`` belongs in an Origami folder (or ``StreamK``), and an
    Origami folder holds only ``Prediction``.

    Args:
        data: Parsed logic document.
        rel: Repository-relative path of the logic file.

    Returns:
        Error messages. A library with no ``LibraryType`` is left to
        ``dict_structure_errors``.

    Raises:
        None.
    """
    kind = library_type(data)
    if not kind:
        return []
    folder = _folder_of(rel)
    errors: list[str] = []
    merge_error = _merge_rule_error(data, rel)
    if merge_error:
        errors.append(merge_error)
    in_origami = folder.startswith(_ORIGAMI_PREFIX)
    if kind == "Prediction" and not (in_origami or folder in PREDICTION_FOLDERS):
        errors.append(f"Prediction belongs in an Origami folder (found it in {folder}).")
    if in_origami and kind != "Prediction":
        errors.append(f"An Origami folder holds only Prediction libraries (found {kind} in {folder}).")
    return errors


def solution_index_errors(data: Any) -> list[str]:
    """Require unique ``SolutionIndex`` values that ``ExactLogic`` can resolve.

    ``TensileCreateLibrary`` renumbers a repeated index without a message, so
    the size table reaches only the first solution with it, and it drops an
    ``ExactLogic`` row whose index no solution has. Only integer indices are
    read, and rows are compared with them only when every solution has one.

    Args:
        data: Parsed logic document.

    Returns:
        One message per repeated index and one per index that ``ExactLogic``
        names but no solution has.

    Raises:
        None.
    """
    solutions = [s for s in solutions_of(data) if isinstance(s, dict)]
    indices = [s["SolutionIndex"] for s in solutions if isinstance(s.get("SolutionIndex"), int)]
    errors = [
        f"SolutionIndex {index} is used by {count} solutions."
        for index, count in Counter(indices).items()
        if count > 1
    ]
    if not solutions or len(indices) != len(solutions):
        return errors
    known = set(indices)
    missing: list[Any] = []
    rows = section(data, "ExactLogic", LIST_EXACT_LOGIC)
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, list) and len(row) > 1 and isinstance(row[1], list) and row[1]:
            index = row[1][0]
            if isinstance(index, int) and index not in known and index not in missing:
                missing.append(index)
    return errors + [f"ExactLogic refers to SolutionIndex {index}, which no solution has." for index in missing]


def library_type_errors(data: Any) -> list[str]:
    """Require a ``LibraryType`` that the library builder knows.

    Args:
        data: Parsed logic document.

    Returns:
        One message for an unknown mode. A library with no mode is left to
        ``dict_structure_errors``.

    Raises:
        None.
    """
    kind = library_type(data)
    if not kind or kind in KNOWN_LIBRARY_TYPES:
        return []
    return [f"LibraryType {kind} is not one of {', '.join(KNOWN_LIBRARY_TYPES)}."]


def size_table_errors(data: Any) -> list[str]:
    """Require sizes in an Equality or GridBased library.

    Args:
        data: Parsed logic document.

    Returns:
        One message when ``ExactLogic`` is present and has no row. A missing
        ``ExactLogic`` is left to ``dict_structure_errors``.

    Raises:
        None.
    """
    if library_type(data) not in _SIZE_TABLE_TYPES:
        return []
    rows = section(data, "ExactLogic", LIST_EXACT_LOGIC)
    if isinstance(rows, list) and not rows:
        return [f"{library_type(data)} library has an empty ExactLogic."]
    return []


def library_shape_errors(data: Any, rel: str) -> list[str]:
    """Run every file-level shape check.

    Args:
        data: Parsed logic document.
        rel: Repository-relative path of the logic file.

    Returns:
        The messages from all checks.

    Raises:
        None.
    """
    return (
        dict_structure_errors(data)
        + library_type_errors(data)
        + library_type_folder_errors(data, rel)
        + size_table_errors(data)
        + solution_index_errors(data)
    )
