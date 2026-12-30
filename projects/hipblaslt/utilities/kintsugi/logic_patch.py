# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Patch one stored solution of a logic file line by line.

A structural edit rewrites a few fields of one solution. Rewriting the whole file
would reflow every legacy logic file, so only the lines of those fields change, in
the layout the file already has. Every patch is parsed back and compared with the
edit it was asked to make before anything is written.
"""

from __future__ import annotations

import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache

from .schema import require

CONTEXT = 3
# Keys library creation writes first in each solution of a dict-format file.
LEADING = ("SolutionIndex", "SolutionUID", "KernelNameMin", "SolutionNameMin")
_KEY = re.compile(r"([A-Za-z0-9_]+):(?: |$)")
_TOP = re.compile(r"[^\s#-]")


def _yaml():
    try:
        import yaml
    except ImportError as error:
        raise ValueError(f"Reading a logic file requires PyYAML: {error}") from error
    return yaml


def canonical(value):
    """A hashable form of a parsed value that keeps every type, map keys included.

    ``True`` is not ``1``, ``1`` is not ``1.0`` and the map key ``1`` is not ``"1"`` or
    ``True``. A list and a tuple with the same items are one value, as a logic file
    stores them. Keys of mixed types are ordered by their typed text, so every value has
    one form.
    """
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(canonical(item) for item in value))
    if isinstance(value, dict):
        pairs = [(canonical(key), canonical(item)) for key, item in value.items()]
        return ("map", tuple(sorted(pairs, key=lambda pair: repr(pair[0]))))
    if value is None or type(value) in (bool, int, float, str):
        return (type(value).__name__, value)
    return (type(value).__qualname__, repr(value))


def _same(first, second):
    """Typed equality at every level, as ``canonical`` defines it."""
    return canonical(first) == canonical(second)


def parse(data):
    """Parse logic YAML with the safe loader TensileLite itself falls back to."""
    yaml = _yaml()
    try:
        if hasattr(yaml, "CSafeLoader"):
            return yaml.load(data, Loader=yaml.CSafeLoader)
        return yaml.safe_load(data)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML: {error}") from error


@lru_cache(maxsize=65536)
def _rendered(layout, key, frozen):
    """One field as TensileLite's writer lays it out, without its indentation.

    A solution always holds a nested value, which keeps it in block style. The
    last field here plays that part and is cut off again.
    """
    yaml = _yaml()
    solution = {key: deepcopy(frozen.value), "~": [[0]]}
    dumper = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
    if layout == "dict":
        text = yaml.dump(
            {"Solutions": [solution]}, Dumper=dumper, default_flow_style=None, sort_keys=False
        )
        lines, column = text.splitlines()[1:], 2
    else:
        text = yaml.dump([[solution]], Dumper=dumper, default_flow_style=None)
        lines, column = text.splitlines(), 4
    stop = next(place for place, line in enumerate(lines) if line[column:].startswith("'~':"))
    return tuple(line[column:] for line in lines[:stop])


class _Frozen:
    """A value that can key the render cache. Two values share a rendering only if they
    are one typed value, map keys included."""

    __slots__ = ("value", "key")

    def __init__(self, value):
        self.value = value
        self.key = canonical(value)

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return self.key == other.key


@dataclass(frozen=True)
class Block:
    """The lines of one solution, and where each field starts and how many lines it takes."""

    start: int
    end: int
    column: int
    fields: tuple

    def find(self, key):
        for name, first, count in self.fields:
            if name == key:
                return first, count
        return None


class LogicText:
    """A logic file as lines, indexed by solution, in either layout TensileLite writes."""

    def __init__(self, data):
        self.data = data
        text = data.decode("utf-8")
        self.newline = text.endswith("\n")
        self.lines = text.split("\n")
        if self.newline:
            self.lines.pop()
        self.document = parse(data)
        if isinstance(self.document, dict):
            self.layout, self.column = "dict", 2
            entries = self.document.get("Solutions")
            defaults = self.document.get("DefaultSolution")
        else:
            require(
                isinstance(self.document, list) and len(self.document) > 5,
                "expected TensileLite library logic",
            )
            self.layout, self.column = "list", 4
            entries = self.document[5]
            defaults = self.document[12] if len(self.document) > 12 else None
        require(
            isinstance(entries, list) and all(isinstance(entry, dict) for entry in entries),
            "expected a Solutions list of mappings",
        )
        self.entries = entries
        self.defaults = defaults if isinstance(defaults, dict) else {}
        self.blocks = self._index()
        require(len(self.blocks) == len(entries), "cannot locate every solution in the logic text")
        for block, entry in zip(self.blocks, entries):
            names = [name for name, _, _ in block.fields]
            require(names == list(entry), "the logic text does not list each solution's fields")

    # Index ---------------------------------------------------------------------------

    def _span(self):
        """First and one-past-last line of the solutions sequence, and its item marker."""
        lines = self.lines
        if self.layout == "dict":
            heads = [place for place, line in enumerate(lines) if line == "Solutions:"]
            require(len(heads) == 1, "expected one Solutions section")
            first = heads[0] + 1
            last = next(
                (place for place in range(first, len(lines)) if _TOP.match(lines[place])),
                len(lines),
            )
            return first, last, "- "
        items = [place for place, line in enumerate(lines) if line.startswith("- ")]
        require(len(items) > 5 and lines[items[5]].startswith("- - "), "expected listed solutions")
        last = items[6] if len(items) > 6 else len(lines)
        return items[5], last, "  - "

    def _index(self):
        first, last, marker = self._span()
        lines, column = self.lines, self.column
        starts = [
            place
            for place in range(first, last)
            if lines[place].startswith(marker) or (place == first and self.layout == "list")
        ]
        blocks = []
        for start, end in zip(starts, [*starts[1:], last]):
            fields = []
            for place in range(start, end):
                line = lines[place]
                head = line[:column]
                match = _KEY.match(line[column:])
                opens = place == start or (head.strip() == "" and len(head) == column)
                if match and opens and not line[column:].startswith(("-", " ")):
                    fields.append([match.group(1), place, 1])
                else:
                    require(fields, "unexpected line before a solution's first field")
                    fields[-1][2] += 1
            blocks.append(Block(start, end, column, tuple(tuple(field) for field in fields)))
        return blocks

    # Edits ---------------------------------------------------------------------------

    def edit(self, slot, changes, removed=()):
        """What a set of field changes writes, as values to set and fields to drop.

        Like TensileLite's writer, a value equal to the file's DefaultSolution is not
        stored in the solution itself. Equality is typed, so ``True`` is not ``1``.
        """
        require(type(slot) is int and 0 <= slot < len(self.entries), f"no solution {slot}")
        entry = self.entries[slot]
        assign, drop = {}, []
        for key, after in sorted(changes.items()):
            require(_KEY.fullmatch(key + ":"), f"cannot patch field {key!r}")
            if key in self.defaults and _same(self.defaults[key], after):
                if key in entry:
                    drop.append(key)
            elif key not in entry or not _same(entry[key], after):
                assign[key] = after
        drop += [key for key in sorted(removed) if key in entry and key not in drop]
        return assign, sorted(drop)

    def _position(self, block, key):
        """The line that an added field precedes, after the leading fields and in sorted order."""
        for name, first, _ in block.fields:
            if name not in LEADING and name > key:
                return first
        return block.end

    def operations(self, slot, changes, removed=()):
        """Line operations (line, deleted, added) that apply the edit, in file order."""
        block = self.blocks[slot]
        assign, drop = self.edit(slot, changes, removed)
        # A diff that adds or removes the last line of such a file needs more than one marker.
        require(
            self.newline or block.end < len(self.lines),
            "the solution ends a file that has no final newline; add the newline first",
        )
        indent = " " * block.column
        marker = self.lines[block.start][: block.column]
        operations = []
        for key in drop:
            first, count = block.find(key)
            require(first != block.start, f"cannot drop {key}: it opens the solution")
            operations.append((first, count, []))
        for key, value in assign.items():
            rendered = _rendered(self.layout, key, _Frozen(value))
            found = block.find(key)
            first, count = found if found else (self._position(block, key), 0)
            require(found or first != block.start, f"cannot insert {key} before the solution")
            head = marker if first == block.start and found else indent
            operations.append(
                (first, count, [head + rendered[0], *map(indent.__add__, rendered[1:])])
            )
        return sorted(operations)

    def apply(self, operations):
        """The patched lines. Operations must not overlap."""
        lines, cursor, result = self.lines, 0, []
        for first, count, added in sorted(operations):
            require(first >= cursor, "overlapping patch operations")
            result += lines[cursor:first] + list(added)
            cursor = first + count
        return result + lines[cursor:]

    def text(self, lines):
        return ("\n".join(lines) + ("\n" if self.newline else "")).encode("utf-8")

    def patched(self, slot, changes, removed=(), extra=()):
        """Patched bytes, proven to parse to exactly this edit of this solution.

        ``extra`` are further operations on the same solution, such as a new UID.
        """
        assign, drop = self.edit(slot, changes, removed)
        operations = sorted([*self.operations(slot, changes, removed), *extra])
        data = self.text(self.apply(operations))
        expected = deepcopy(self.document)
        entry = (expected["Solutions"] if self.layout == "dict" else expected[5])[slot]
        entry.update(assign)
        for key in drop:
            del entry[key]
        for _, count, added in extra:
            require(count == 1 and len(added) == 1, "unsupported extra patch operation")
            field = parse(added[0].encode("utf-8"))
            require(isinstance(field, dict) and len(field) == 1, "unsupported extra patch field")
            entry.update(field)
        require(
            _same(parse(data), expected), "the patched logic does not parse to the requested edit"
        )
        return data, operations

    def context(self, slot):
        """The solution's lines and their surroundings, for a viewer that writes the same diff.

        None when a hunk of this solution could reach the last line of a file without a
        final newline, because only ``unified_diff`` writes the marker such a hunk needs.
        """
        block = self.blocks[slot]
        if not self.newline and block.end + CONTEXT >= len(self.lines):
            return None
        return {
            "line": block.start + 1,
            "before": self.lines[max(0, block.start - CONTEXT) : block.start],
            "text": self.lines[block.start : block.end],
            "after": self.lines[block.end : block.end + CONTEXT],
        }

    def relative(self, slot, operations):
        """Operations counted from the solution's first line, as the graph stores them."""
        start = self.blocks[slot].start
        return [[first - start, count, list(added)] for first, count, added in operations]


def unified_diff(path, lines, operations, *, newline=True, context=CONTEXT):
    """A unified diff of line operations that git apply and patch accept.

    ``lines`` are the old lines; each operation is (line, deleted, added) with a
    zero-based line. Neighbouring operations share one hunk.
    """
    operations = sorted(operations)
    if not operations:
        return ""
    groups = [[operations[0]]]
    for operation in operations[1:]:
        previous = groups[-1][-1]
        if operation[0] - (previous[0] + previous[1]) <= 2 * context:
            groups[-1].append(operation)
        else:
            groups.append([operation])
    output = [f"--- a/{path}", f"+++ b/{path}"]
    shift = 0
    for group in groups:
        first = max(0, group[0][0] - context)
        last = min(len(lines), group[-1][0] + group[-1][1] + context)
        body, cursor, added_total, deleted_total = [], first, 0, 0
        for place, count, added in group:
            body += [" " + line for line in lines[cursor:place]]
            body += ["-" + line for line in lines[place : place + count]]
            body += ["+" + line for line in added]
            cursor = place + count
            added_total += len(added)
            deleted_total += count
        body += [" " + line for line in lines[cursor:last]]
        old = last - first
        new = old - deleted_total + added_total
        output.append(f"@@ -{first + 1},{old} +{first + 1 + shift},{new} @@")
        output += body
        if not newline and last == len(lines):
            output.append("\\ No newline at end of file")
        shift += added_total - deleted_total
    return "\n".join(output) + "\n"


def uid_operation(logic, slot, uid):
    """The operation that replaces the SolutionUID line of one solution."""
    block = logic.blocks[slot]
    rendered = _rendered(logic.layout, "SolutionUID", _Frozen(uid))
    found = block.find("SolutionUID")
    require(found is not None, "the solution stores no SolutionUID to replace")
    first, count = found
    head = logic.lines[block.start][: block.column] if first == block.start else " " * block.column
    return (first, count, [head + rendered[0]])


def new_uid(logic):
    """A SolutionUID no solution of this logic file uses, in TensileLite's own encoding."""
    from tensilelite.SolutionIdGen import (
        decode_solution_uid,
        draw_unused_solution_id,
        encode_solution_uid,
    )

    taken = set()
    for entry in logic.entries:
        try:
            taken.add(decode_solution_uid(entry.get("SolutionUID")))
        except (TypeError, ValueError):
            continue
    return encode_solution_uid(draw_unused_solution_id(taken))
