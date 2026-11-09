# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Checks that compare a changed logic file with its base revision.

These do not belong in ``TensileLogic --check-all``. That command sees one
tree. ``scripts/run_tensile_logic_check.py`` calls them for the paths in
``--changed-files``, using the base text the caller read (``git show HEAD^``
in the logic-corpus lane). Only added or modified logic files are read.

Files are read with ``LibraryIO.readYAML`` and laid out with
``LibraryIO.writeLogicYAML``, the same code the generator tools use, so the
checks cannot disagree with what those tools write.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, deque
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Deque, Optional, Tuple

import yaml

from .. import LibraryIO
from .valid_chip_id import logicDeviceNamesErrors
from .valid_library_shape import (
    LIST_EXACT_LOGIC,
    library_shape_errors,
    root_format,
    section as _section,
    solutions_of,
)

_LOGIC_MARK = "src/amd_detail/rocblaslt/src/Tensile/Logic/"

# A new file with thousands of solutions can fail the same check once per
# solution. Print this many messages per file and count the rest.
MAX_MESSAGES_PER_FILE = 20

# Parsing dominates the run time (about 1 s per MB, once for the changed file
# and once for its base text), so the parses run in worker processes. A large
# file needs a few GB while it is parsed; this cap bounds the total.
MAX_PARSE_WORKERS = 4

# Keys every solution must carry. SolutionIndex numbers it inside the file,
# SolutionUID names it across files, and the two names identify its kernel.
REQUIRED_SOLUTION_KEYS = ("SolutionIndex", "SolutionUID", "KernelNameMin", "SolutionNameMin")

# Position of ProblemType in a list-format document (see parseLibraryLogicList).
_LIST_PROBLEM_TYPE = 4
_LIST_DEFAULT_SOLUTION = 12


def _default_solution(data: Any) -> dict[str, Any]:
    """Return the file's ``DefaultSolution`` mapping.

    Args:
        data: Parsed logic document.

    Returns:
        The mapping, or an empty one when the file has none.

    Raises:
        None.
    """
    default = _section(data, "DefaultSolution", _LIST_DEFAULT_SOLUTION)
    return default if isinstance(default, dict) else {}


def _uid(solution: Any) -> Optional[str]:
    """Return a solution's non-empty ``SolutionUID``.

    Args:
        solution: One solution value.

    Returns:
        The stripped UID, or None when the solution has none.

    Raises:
        None.
    """
    if not isinstance(solution, dict):
        return None
    uid = solution.get("SolutionUID")
    if isinstance(uid, str) and uid.strip():
        return uid.strip()
    return None


def _label(solution: Any, position: int) -> str:
    """Name a solution in an error message.

    Args:
        solution: One solution value.
        position: Zero-based position in the solutions list.

    Returns:
        ``SolutionIndex N`` when the solution has an index, else its position.

    Raises:
        None.
    """
    if isinstance(solution, dict) and "SolutionIndex" in solution:
        return f"SolutionIndex {solution['SolutionIndex']}"
    return f"Solution at position {position}"


def format_errors(new_data: Any, base_data: Any, added: bool) -> list[str]:
    """Reject a new list-format library and a change from dict to list format.

    A new file must be dict format. An edited file keeps the format it had,
    and a list file may be converted to dict format. Dict format never goes
    back to list.

    Args:
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.
        added: True when the base revision has no such file.

    Returns:
        Error messages. Empty when the change is allowed.

    Raises:
        None.
    """
    new_format = root_format(new_data)
    if added:
        if new_format == "list":
            return ["List-format library logic was added; dict format is required for new libraries."]
        return []
    base_format = root_format(base_data)
    if new_format != base_format and not (base_format == "list" and new_format == "dict"):
        return [f"The file changed from {base_format} format to {new_format} format."]
    return []


def _first_order_difference(actual: Any, expected: Any, path: str = "") -> Optional[str]:
    """Find the first place where two documents list mapping keys differently.

    Args:
        actual: Parsed changed file.
        expected: The same data with its keys in the writer's order.
        path: Location of ``actual`` in the document, for the message.

    Returns:
        A description of the first difference, or None when every mapping
        lists its keys in the same order.

    Raises:
        None.
    """
    if isinstance(actual, dict) and isinstance(expected, dict):
        if list(actual) != list(expected):
            return path or "the root"
        for key in actual:
            found = _first_order_difference(actual[key], expected[key], f"{path}/{key}")
            if found is not None:
                return found
    elif isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        for position, (left, right) in enumerate(zip(actual, expected)):
            found = _first_order_difference(left, right, f"{path}[{position}]")
            if found is not None:
                return found
    return None


def _sorted_keys(value: Any) -> Any:
    """Copy a document with every mapping's keys sorted, as the list writer does.

    Args:
        value: Parsed list-format logic, or any part of it.

    Returns:
        A copy in which each mapping lists its keys with ``sorted()``.

    Raises:
        TypeError: If a mapping has keys that cannot be ordered together.
    """
    if isinstance(value, dict):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_keys(item) for item in value]
    return value


def layout_difference(data: Any) -> Optional[str]:
    """Find where a document leaves the layout ``LibraryIO.writeLogicYAML`` writes.

    Dict format follows ``LibraryIO.layoutLogicDict``: the root keys in
    ``LOGIC_ROOT_KEY_ORDER``, sorted ``ProblemType`` and ``DefaultSolution``,
    and each solution's naming keys first and the rest sorted. List format
    keeps its legacy layout with every mapping's keys sorted.

    Args:
        data: Parsed library logic.

    Returns:
        The location of the first mapping out of order, or None when the
        document is laid out as the writer would write it.

    Raises:
        TypeError: If a list-format mapping has keys that cannot be ordered.
    """
    kind = root_format(data)
    if kind == "dict":
        return _first_order_difference(data, LibraryIO.layoutLogicDict(data))
    if kind == "list":
        return _first_order_difference(data, _sorted_keys(data))
    return None


def layout_errors(new_data: Any, base_data: Any) -> list[str]:
    """Reject a file whose key order differs from the writer's layout.

    The writer's layout is the contract for both formats. A modified file that
    already left the layout in the base revision is not reported, so only the
    change that leaves it is. Line wrapping and scalar spelling are not part
    of the layout.

    Args:
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.

    Returns:
        At most one error message.

    Raises:
        TypeError: If a list-format mapping has keys that cannot be ordered.
    """
    where = layout_difference(new_data)
    if where is None:
        return []
    if base_data is not None and layout_difference(base_data) is not None:
        return []
    return [f"Keys are not in the order LibraryIO.writeLogicYAML writes, first at {where}."]


def _key_messages(data: Any) -> list[str]:
    """List the identifying-key problems of one revision of a file.

    Args:
        data: Parsed logic document.

    Returns:
        One message per solution with a missing key, plus one when
        ``DefaultSolution`` stores a ``SolutionUID``.

    Raises:
        None.
    """
    errors: list[str] = []
    if "SolutionUID" in _default_solution(data):
        errors.append("DefaultSolution must not contain SolutionUID.")
    for position, solution in enumerate(solutions_of(data)):
        if not isinstance(solution, dict):
            errors.append(f"Solution at position {position} is not a mapping.")
            continue
        missing = [key for key in REQUIRED_SOLUTION_KEYS if key not in solution]
        if "SolutionUID" in solution and _uid(solution) is None:
            missing.append("SolutionUID (empty)")
        if missing:
            errors.append(f"{_label(solution, position)}: missing {', '.join(missing)}.")
    return errors


def solution_key_errors(new_data: Any, base_data: Any = None) -> list[str]:
    """Require the identifying keys on every solution, and none on the defaults.

    Many shipped solutions have no ``KernelNameMin``, so an edit is not failed
    for a gap it left alone: a message that the base revision also has is
    dropped, counting repeats.

    Args:
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.

    Returns:
        Error messages for the problems the change adds. A new file reports
        every problem.

    Raises:
        None.
    """
    errors = _key_messages(new_data)
    if base_data is None:
        return errors
    remaining = Counter(_key_messages(base_data))
    introduced: list[str] = []
    for message in errors:
        if remaining[message]:
            remaining[message] -= 1
        else:
            introduced.append(message)
    return introduced


def _content_key(solution: dict[str, Any], default: dict[str, Any]) -> str:
    """Identify a solution by its effective parameters, not its numbering.

    Uses ``LibraryIO.fillSolutionDefaults`` so keys that move between a
    solution, ``DefaultSolution``, and ``defaultSolution`` (such as during a
    list-to-dict conversion) produce the same key.

    Args:
        solution: One solution mapping.
        default: The file's ``DefaultSolution``, which the writer omits from
            each solution when the values are equal.

    Returns:
        A string equal for two solutions that differ at most in
        ``SolutionIndex`` and ``SolutionUID``.

    Raises:
        None.
    """
    merged = dict(LibraryIO.fillSolutionDefaults(dict(solution), default))
    merged.pop("SolutionIndex", None)
    merged.pop("SolutionUID", None)
    return json.dumps(merged, sort_keys=True, default=str)


def solution_uid_errors(new_data: Any, base_data: Any) -> list[str]:
    """Reject a changed ``SolutionUID`` on a solution that was not modified.

    A solution is the same when everything but ``SolutionIndex`` and
    ``SolutionUID`` matches a solution in the base revision, with each file's
    ``DefaultSolution`` applied. Its UID must then be one the base revision
    had for that solution. A modified or new solution may carry any UID.

    Args:
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.

    Returns:
        Error messages.

    Raises:
        None.
    """
    if base_data is None:
        return []
    base_default = _default_solution(base_data)
    base_uids: dict[str, set[str]] = {}
    for solution in solutions_of(base_data):
        uid = _uid(solution)
        if uid is not None:
            base_uids.setdefault(_content_key(solution, base_default), set()).add(uid)
    errors: list[str] = []
    new_default = _default_solution(new_data)
    for position, solution in enumerate(solutions_of(new_data)):
        uid = _uid(solution)
        if uid is None:
            continue
        previous = base_uids.get(_content_key(solution, new_default))
        if previous and uid not in previous:
            errors.append(
                f"{_label(solution, position)}: SolutionUID changed from "
                f"{', '.join(sorted(previous))} to {uid}, but the solution is unchanged."
            )
    return errors


def _entries(data: Any) -> list[tuple[Any, Any, Any]]:
    """List the exact-logic rows of a document.

    Args:
        data: Parsed logic document.

    Returns:
        ``(size, solution reference, performance)`` for each ``ExactLogic``
        row of the form ``[size, [solution, performance]]``. Other rows are
        left out.

    Raises:
        None.
    """
    rows = _section(data, "ExactLogic", LIST_EXACT_LOGIC)
    out: list[tuple[Any, Any, Any]] = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, list) and len(row) == 2 and isinstance(row[1], list) and len(row[1]) == 2:
            out.append((row[0], row[1][0], row[1][1]))
    return out


def _row_key(size: Any, solution: Any, performance: Any) -> str:
    """Key an exact-logic row so it can be matched with the base revision.

    Args:
        size: The row's problem size.
        solution: The row's solution reference.
        performance: The row's performance number.

    Returns:
        A string equal for equal rows.

    Raises:
        None.
    """
    return json.dumps([size, solution, repr(performance)], default=str)


def performance_errors(new_data: Any, base_data: Any) -> list[str]:
    """Accept an added or modified exact-logic row only if its performance is 0.0 or inf.

    A row is added or modified when its size, solution and performance are not
    all the same as a base row. Every row of a new file is checked. Rows the
    base revision already had, unchanged, are not checked.

    Args:
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.

    Returns:
        At most one error message that counts the bad rows and shows the first.

    Raises:
        None.
    """
    seen = {_row_key(*row) for row in _entries(base_data)} if base_data is not None else set()
    bad: list[tuple[Any, Any, Any]] = []
    for row in _entries(new_data):
        performance = row[2]
        valid = (
            isinstance(performance, (int, float))
            and not isinstance(performance, bool)
            and (performance == 0.0 or performance == math.inf)
        )
        if not valid and _row_key(*row) not in seen:
            bad.append(row)
    if not bad:
        return []
    size, solution, performance = bad[0]
    return [
        f"{len(bad)} added or modified exact-logic row(s) have a performance other than "
        f"0.0 or inf, first: size {size} solution {solution} performance {performance}."
    ]


def changed_logic_paths(repo_root: Path, list_file: Path) -> list[tuple[str, Path]]:
    """Return the added or modified logic YAML files named in ``list_file``.

    Args:
        repo_root: Repository root. Paths in ``list_file`` are relative to it,
            or absolute.
        list_file: Newline-separated changed paths, as ``git diff --name-only``
            prints them.

    Returns:
        ``(repo-relative posix path, path)`` pairs. A deleted file is left out.

    Raises:
        OSError: If ``list_file`` cannot be read.
    """
    paths: list[tuple[str, Path]] = []
    for raw in list_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if _LOGIC_MARK not in line.replace("\\", "/") or not line.endswith((".yaml", ".yml")):
            continue
        path = Path(line) if Path(line).is_absolute() else repo_root / line
        if path.is_file():
            paths.append((path.resolve().relative_to(repo_root.resolve()).as_posix(), path))
    return paths


def _read_text(text: str) -> Any:
    """Parse logic YAML text with ``LibraryIO.StrictTypeLoader``.

    Args:
        text: File contents.

    Returns:
        The parsed document.

    Raises:
        yaml.YAMLError: If ``text`` is not valid YAML.
    """
    return yaml.load(text, LibraryIO.StrictTypeLoader)  # nosec B506


def _normalized_problem_type(data: Any) -> Any:
    """Return a document's ``ProblemType`` normalized via ``LibraryIO``.

    Args:
        data: Parsed logic document.

    Returns:
        The normalized ``ProblemType`` mapping, or the raw value when it is not
        a mapping with ``DataType``.

    Raises:
        None.
    """
    problem_type = _section(data, "ProblemType", _LIST_PROBLEM_TYPE)
    if isinstance(problem_type, dict) and "DataType" in problem_type:
        problem_type = dict(problem_type)
        LibraryIO.normalizeLogicProblemType(problem_type)
    return problem_type


def problem_type_errors(new_data: Any, base_data: Any) -> list[str]:
    """Reject a change to the ``ProblemType`` of an existing file.

    The ``ProblemType`` names the file and selects the library at run time, so
    an edit that moves it turns the file into a different library.

    Args:
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.

    Returns:
        One error message when both revisions have a ``ProblemType`` and they
        differ, otherwise an empty list.

    Raises:
        None.
    """
    if base_data is None:
        return []
    new = _normalized_problem_type(new_data)
    base = _normalized_problem_type(base_data)
    if new is None or base is None or new == base:
        return []
    return ["ProblemType differs from the base revision."]


def _introduced(new_errors: list[str], base_errors: list[str]) -> list[str]:
    """Drop each new error that the base revision already had.

    Args:
        new_errors: Messages for the changed file.
        base_errors: Messages for the same file at the base revision.

    Returns:
        The messages the change added. A repeated message counts once per copy.

    Raises:
        None.
    """
    remaining = Counter(base_errors)
    introduced = []
    for message in new_errors:
        if remaining[message]:
            remaining[message] -= 1
        else:
            introduced.append(message)
    return introduced


def file_errors(rel: str, data: Any) -> list[str]:
    """Run the checks that read one revision of one file.

    Args:
        rel: Repository-relative posix path.
        data: Parsed logic document.

    Returns:
        Error messages: the library shape.

    Raises:
        None.
    """
    return library_shape_errors(data, rel)


def logic_change_errors(rel: str, new_data: Any, base_data: Any, added: bool) -> list[str]:
    """Run every change check on one added or modified logic file.

    A modified file reports only the single-revision errors that its
    base revision did not have, so a problem the change did not touch never
    fails it.

    Args:
        rel: Repository-relative posix path.
        new_data: Parsed changed file.
        base_data: Parsed base revision, or None when the file is new.
        added: True when the base revision has no such file.

    Returns:
        Error messages.

    Raises:
        TypeError: If a list-format mapping has keys that cannot be ordered.
    """
    base_file = [] if added else file_errors(rel, base_data)
    return (
        format_errors(new_data, base_data, added)
        + problem_type_errors(new_data, base_data)
        + _introduced(file_errors(rel, new_data), base_file)
        + logicDeviceNamesErrors(new_data, base_data)
        + layout_errors(new_data, base_data)
        + solution_key_errors(new_data, base_data)
        + solution_uid_errors(new_data, base_data)
        + performance_errors(new_data, base_data)
    )


def _check_parsed(
    rel: str,
    base_text: Optional[str],
    new_parse: "Future[Any]",
    base_parse: "Optional[Future[Any]]",
) -> list[str]:
    """Wait for the parses of one file, then run every change check on it.

    Args:
        rel: Repository-relative posix path.
        base_text: Base revision text, or None when the file is new.
        new_parse: Pending parse of the changed file.
        base_parse: Pending parse of ``base_text``, or None when the file is new.

    Returns:
        ``path: message`` lines, at most ``MAX_MESSAGES_PER_FILE`` plus one line
        counting the rest.

    Raises:
        OSError: If a file or a scratch file cannot be read or written.
        yaml.YAMLError: If the changed file or its base text is not valid YAML.
        TypeError: If a list-format mapping has keys that cannot be ordered.
    """
    new_data = new_parse.result()
    base_data = base_parse.result() if base_parse is not None else None
    messages = logic_change_errors(rel, new_data, base_data, base_text is None)
    errors = [f"{rel}: {message}" for message in messages[:MAX_MESSAGES_PER_FILE]]
    if len(messages) > MAX_MESSAGES_PER_FILE:
        errors.append(f"{rel}: {len(messages) - MAX_MESSAGES_PER_FILE} more errors not shown.")
    return errors


def check_changed_logic(
    repo_root: Path,
    list_file: Path,
    show_text: Callable[[str], Optional[str]],
    workers: Optional[int] = None,
) -> list[str]:
    """Check each changed logic file in ``list_file`` against its base text.

    The changed file and its base text are parsed in worker processes while
    the checks of earlier files run here. Only as many files are in flight as
    there are workers, so memory stays bounded. ``show_text`` runs in this
    process, so it need not be picklable.

    Args:
        repo_root: Repository root. Paths in ``list_file`` are relative to it,
            or absolute.
        list_file: Newline-separated changed paths, as ``git diff --name-only``
            prints them.
        show_text: ``(repo-relative posix path) -> base text``. None means the
            path is not in the base revision.
        workers: Number of parser processes. None means the CPU count, at most
            ``MAX_PARSE_WORKERS``.

    Returns:
        ``path: message`` lines, at most ``MAX_MESSAGES_PER_FILE`` per file
        plus one line counting the rest. Empty when every changed logic file
        passes.

    Raises:
        OSError: If ``list_file``, a changed file, or a scratch file cannot be
            read or written.
        yaml.YAMLError: If a changed file or its base text is not valid YAML.
    """
    paths = changed_logic_paths(repo_root, list_file)
    if not paths:
        return []
    count = max(1, min(workers or os.cpu_count() or 1, MAX_PARSE_WORKERS, 2 * len(paths)))
    errors: list[str] = []
    in_flight: Deque[Tuple[str, Optional[str], "Future[Any]", "Optional[Future[Any]]"]] = deque()
    with ProcessPoolExecutor(max_workers=count) as pool:
        for rel, path in paths:
            base_text = show_text(rel)
            if base_text is not None and path.read_text(encoding="utf-8") == base_text:
                continue
            in_flight.append(
                (
                    rel,
                    base_text,
                    pool.submit(LibraryIO.readYAML, str(path)),
                    pool.submit(_read_text, base_text) if base_text is not None else None,
                )
            )
            if len(in_flight) > count:
                errors += _check_parsed(*in_flight.popleft())
        while in_flight:
            errors += _check_parsed(*in_flight.popleft())
    return errors
