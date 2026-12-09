# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CLI to regenerate one ``SolutionUID`` or fill in missing ones in logic YAML files."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from . import LibraryIO
from .ExternalSolution import EXTERNAL_UID_KEY
from .SolutionIdGen import (
    claim_solution_uid,
    decode_solution_uid,
    encode_solution_uid,
    regenerate_solution_uid,
)

# The key may be quoted, as PyYAML reads "SolutionUID" as SolutionUID.
_UID_VALUE = re.compile(r"""^\s*(?:-\s+)*(["']?)SolutionUID\1\s*:\s*(\S+)""")
# An item with an ExternalUID is a stub for a solution in another file and
# must never be given a SolutionUID of its own.
_UID_KEYS = ("SolutionUID", EXTERNAL_UID_KEY)


def find_solution_by_index(
    data: dict[str, Any],
    solution_index: int,
) -> dict[str, Any]:
    """Return the solution dict with the given local ``SolutionIndex``.

    Args:
        data: Parsed library logic YAML data.
        solution_index: Local ``SolutionIndex`` value to locate.

    Returns:
        Matching solution dictionary from ``data["Solutions"]``.

    Raises:
        ValueError: If ``Solutions`` is missing or no entry matches ``solution_index``.
    """
    solutions = data.get("Solutions")
    if not isinstance(solutions, list):
        raise ValueError("Logic YAML does not contain a Solutions list")

    for solution in solutions:
        if not isinstance(solution, dict):
            continue
        if int(solution.get("SolutionIndex", -1)) == solution_index:
            return solution

    raise ValueError(
        f"No solution with SolutionIndex={solution_index} found in logic YAML"
    )


def regenerate_uid_for_solution(
    yaml_path: Path,
    solution_index: int,
    *,
    inplace: bool = False,
) -> int:
    """Regenerate ``SolutionUID`` for one solution in a logic YAML file.

    Args:
        yaml_path: Path to the logic YAML file.
        solution_index: Local ``SolutionIndex`` of the target solution.
        inplace: When True, write the updated YAML back to ``yaml_path``.

    Returns:
        Newly generated 64-bit ``SolutionUID``.

    Raises:
        FileNotFoundError: If ``yaml_path`` does not exist.
        ValueError: If the target solution cannot be found or is an
            ExternalUID stub.
    """
    yaml_path = yaml_path.resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Logic YAML not found: {yaml_path}")

    data = LibraryIO.readYAML(str(yaml_path))
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict-format logic YAML: {yaml_path}")

    solution = find_solution_by_index(data, solution_index)
    if EXTERNAL_UID_KEY in solution:
        raise ValueError(
            f"{yaml_path}: SolutionIndex {solution_index} is an ExternalUID stub; "
            "its UID belongs to the solution it names"
        )
    new_uid = regenerate_solution_uid(solution)

    if inplace:
        LibraryIO.writeLogicYAML(str(yaml_path), data)

    return new_uid


def _block_key(line: str) -> tuple[int, int, bool, str] | None:
    """Split one YAML line into its indentation, key column, and key.

    Args:
        line: One line of a logic YAML file, without its line ending.

    Returns:
        ``(indent, column, starts_item, key)``, where ``indent`` is the column
        of the first character, ``column`` is the column of the first mapping
        key after any ``- `` item markers, ``starts_item`` says whether the line
        opens a sequence item, and ``key`` is the key as YAML reads the text
        before the first colon, so a quoted ``"ExternalUID"`` is
        ``ExternalUID`` (empty when the line has no colon). ``None`` for a
        blank or comment line.

    Raises:
        None.
    """
    content = line.lstrip(" ")
    if not content or content.startswith("#"):
        return None
    indent = len(line) - len(content)
    column = indent
    starts_item = False
    while content.startswith("- "):
        stripped = content[2:].lstrip(" ")
        column += len(content) - len(stripped)
        content = stripped
        starts_item = True
    key, colon, _ = content.partition(":")
    return indent, column, starts_item, _parsed_key(key.rstrip()) if colon else ""


def _parsed_key(text: str) -> str:
    """Read a mapping key's text as YAML does.

    Args:
        text: The text of a block mapping key.

    Returns:
        The key's string value: a quoted key without its quotes and escapes,
        and any other key as written, which is how YAML reads a plain key.

    Raises:
        None.
    """
    if text[:1] not in ("'", '"'):
        return text
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError:
        return text
    return value if isinstance(value, str) else text


def find_missing_uid_slots(lines: list[str]) -> list[tuple[int, int, int]]:
    """Find the solutions in one logic file that have no ``SolutionUID``.

    A solution is a sequence item with a ``SolutionIndex`` key and no
    ``ExternalUID``; an item with an ``ExternalUID`` is a stub. The UID goes
    where :func:`LibraryIO.writeLogicYAML` puts it. In a dict-format file that
    is right after ``SolutionIndex``. In a list-format file, whose keys the
    writer sorts, it is right after the item's ``SolutionNameMin``, even in a
    hand-ordered item that ``SolutionIndex`` opens. An item without
    ``SolutionNameMin`` gets it before the first later key that sorts after
    ``SolutionUID``, or at the end of the item.

    Args:
        lines: Lines of a logic YAML file, without line endings.

    Returns:
        ``(index_line, insert_at, column)`` for each solution without a UID:
        the line of its ``SolutionIndex``, the line the new UID line goes
        before, and the column of the item's keys, in file order.

    Raises:
        None.
    """
    slots: list[tuple[int, int, int]] = []
    first = next((parsed for parsed in map(_block_key, lines) if parsed is not None), None)
    list_format = first is not None and first[2] and first[0] == 0
    for index_line, line in enumerate(lines):
        parsed = _block_key(line)
        if parsed is None or parsed[3] != "SolutionIndex":
            continue
        _, column, starts_item, _ = parsed
        in_item = starts_item
        has_uid = False
        back = index_line - 1
        while not starts_item and back >= 0:
            other = _block_key(lines[back])
            back -= 1
            if other is None:
                continue
            indent, other_column, other_starts, key = other
            if indent < column:
                in_item = other_starts and other_column == column
                has_uid = has_uid or key in _UID_KEYS
                break
            if indent == column and not other_starts and key in _UID_KEYS:
                has_uid = True
        if not in_item:
            continue
        insert_at = index_line + 1
        name_line = None
        later_key_line = None
        for forward in range(index_line + 1, len(lines)):
            other = _block_key(lines[forward])
            if other is None:
                continue
            indent, _, other_starts, key = other
            if indent < column:
                break
            insert_at = forward + 1
            if indent == column and not other_starts:
                has_uid = has_uid or key in _UID_KEYS
                if name_line is None and key == "SolutionNameMin":
                    name_line = forward
                if later_key_line is None and key > "SolutionUID":
                    later_key_line = forward
        if has_uid:
            continue
        if not list_format:
            insert_at = index_line + 1
        elif name_line is not None:
            insert_at = name_line + 1
        elif later_key_line is not None:
            insert_at = later_key_line
        slots.append((index_line, insert_at, column))
    return slots


def stored_solution_uids(paths: list[Path]) -> set[str]:
    """Collect the canonical non-zero ``SolutionUID`` values in logic files.

    A quoted ``SolutionUID`` key counts, so a new UID never repeats one.

    Args:
        paths: Logic YAML files to read.

    Returns:
        Canonical ``0u`` UIDs found in the files. Malformed and zero values
        are left out.

    Raises:
        OSError: If a file cannot be read.
    """
    uids: set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = _UID_VALUE.match(line)
                if match is None:
                    continue
                try:
                    value = decode_solution_uid(match.group(2).strip("'\""))
                except ValueError:
                    continue
                if value != 0:
                    uids.add(encode_solution_uid(value))
    return uids


def fill_missing_solution_uids(
    paths: list[Path],
    *,
    corpus: Path | None = None,
) -> dict[Path, int]:
    """Add a ``SolutionUID`` line to every solution in the files that has none.

    Only the new lines are written: every existing line is kept as it is, and
    a file with no solution to fill is not rewritten. Each new UID is drawn
    against the UIDs already in ``paths`` and, when given, in every YAML file
    under ``corpus``, and against the UIDs drawn earlier in the same call.

    Args:
        paths: Logic YAML files to fill.
        corpus: Optional directory whose YAML files' UIDs must also be avoided,
            such as the shipped ``Tensile/Logic`` tree.

    Returns:
        Number of UID lines added to each file in ``paths``.

    Raises:
        FileNotFoundError: If a path or ``corpus`` does not exist.
        RuntimeError: If a unique UID cannot be drawn.
        OSError: If a file cannot be read or written.
    """
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Logic YAML not found: {path}")
    seen_paths = list(paths)
    if corpus is not None:
        if not corpus.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {corpus}")
        seen_paths.extend(sorted(corpus.rglob("*.yaml")))
    seen = stored_solution_uids(seen_paths)

    added: dict[Path, int] = {}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        slots = find_missing_uid_slots(lines)
        added[path] = len(slots)
        if not slots:
            continue
        uids = [claim_solution_uid({}, seen) for _ in slots]
        for (_, insert_at, column), uid in sorted(zip(slots, uids), reverse=True):
            lines.insert(insert_at, f"{' ' * column}SolutionUID: {uid}")
        body = "\n".join(lines)
        if text.endswith("\n"):
            body += "\n"
        path.write_text(body, encoding="utf-8")
    return added


def _build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        Configured :class:`argparse.ArgumentParser`.

    Raises:
        None.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate SolutionUID for one solution in a logic YAML file, or add a "
            "SolutionUID to every solution that has none."
        ),
    )
    parser.add_argument(
        "yaml_files",
        nargs="+",
        metavar="yaml_file",
        help="Logic YAML file; --fill-missing takes several",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--index",
        type=int,
        dest="solution_index",
        help="Local SolutionIndex of the solution to update",
    )
    mode.add_argument(
        "--fill-missing",
        action="store_true",
        help=(
            "Add a SolutionUID line to every solution without one, in place. "
            "No other line changes"
        ),
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="With --index, write the new SolutionUID back to the YAML file",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help=(
            "With --fill-missing, also avoid the UIDs of every YAML file under this "
            "directory, such as library/src/amd_detail/rocblaslt/src/Tensile/Logic"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``TensileGenerateUID.py``.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (0 on success, 1 on error).

    Raises:
        SystemExit: If the arguments are invalid.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    paths = [Path(name) for name in args.yaml_files]

    if args.fill_missing:
        if args.inplace:
            parser.error("--inplace applies to --index only; --fill-missing always writes")
        try:
            added = fill_missing_solution_uids(paths, corpus=args.corpus)
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        for path, count in added.items():
            if count:
                print(f"{path}: added {count} SolutionUID line(s)")
        print(f"Added {sum(added.values())} SolutionUID line(s) to {len(paths)} file(s)")
        return 0

    if len(paths) != 1:
        parser.error("--index takes exactly one yaml_file")
    if args.corpus is not None:
        parser.error("--corpus applies to --fill-missing only")
    try:
        new_uid = regenerate_uid_for_solution(
            paths[0],
            args.solution_index,
            inplace=args.inplace,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(encode_solution_uid(new_uid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
