#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Warn about new memory-token writes in TensileLite, and inventory the existing ones.

Memory tokens are being replaced by the GIR frame contract: every token write moves behind the
GIR frame recorder and is then deleted. A write added elsewhere in the meantime is one more to
move, so this hook names each one a change adds. It only warns and always exits 0; pre-commit
shows its output because the hook is verbose.

A token write is a call of a method named ``setMemToken``, a construction of ``MemTokenData``, a
token passed as a ``memToken``/``memoryToken``/``mem_token`` keyword argument, or a write to token
state: an attribute named ``memToken*``, ``mem_token``, ``*TokenIdx*``, ``dcpTokenGate`` or
``lockLdsReadTokenSwap``, assigned directly, through a subscript, or by ``setattr`` with a name
that mentions one.

Only lines that the change adds or modifies are checked, with the diff chosen like
``check_no_absolute_imports.py`` does: ``PRE_COMMIT_FROM_REF...PRE_COMMIT_TO_REF`` when both are
set, with file contents read from ``TO``; otherwise ``HEAD`` against the working tree. Test code
(``<package root>/Tests``) is never checked.

``--inventory`` instead counts, per file of the package, the token writes, the reads of token
state, and the calls that move the LDS token cursor; ``--detail`` lists every one.
"""

from __future__ import annotations

import argparse
import ast
import collections
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

PACKAGE_ROOTS = ("projects/hipblaslt/tensilelite/tensilelite",)
EXCLUDED_SUBDIRECTORIES = ("Tests",)
PACKAGE_DIR = Path(__file__).resolve().parent.parent / "tensilelite"

TOKEN_STATE = re.compile(r"^(memToken\w*|mem_token|\w*TokenIdx\w*|dcpTokenGate|lockLdsReadTokenSwap)$")
TOKEN_STATE_TEXT = re.compile(r"memToken|mem_token|TokenIdx|dcpTokenGate|lockLdsReadTokenSwap")
TOKEN_ARGUMENTS = frozenset({"memToken", "memoryToken", "mem_token"})
CURSOR_CALLS = frozenset({"_nextLdsToken", "_ldsTokenBackEdgeMap", "resetLdsTokensForTailLoop",
                          "_dcpAdvanceTokens"})

SET_MEM_TOKEN = "setMemToken"
MEM_TOKEN_DATA = "MemTokenData"
TOKEN_ARGUMENT = "token argument"
STATE_WRITE = "state write"
STATE_READ = "state read"
CURSOR = "cursor"
WRITE_KINDS = (SET_MEM_TOKEN, MEM_TOKEN_DATA, TOKEN_ARGUMENT, STATE_WRITE)
KINDS = WRITE_KINDS + (STATE_READ, CURSOR)

Event = collections.namedtuple("Event", "line col kind name")

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _in_scope(path: str) -> bool:
    if not path.endswith(".py"):
        return False
    for root in PACKAGE_ROOTS:
        if not path.startswith(root + "/"):
            continue
        relative = path[len(root) + 1 :]
        return relative.split("/", 1)[0] not in EXCLUDED_SUBDIRECTORIES
    return False


def parse_added_lines(diff_text: str) -> dict[str, set[int]]:
    """Map each changed path to the new-side line numbers a ``-U0`` diff adds."""
    added: dict[str, set[int]] = {}
    current: set[int] | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:]
            if target == "/dev/null":
                current = None
            else:
                path = target[2:] if target.startswith("b/") else target
                current = added.setdefault(path, set())
            continue
        match = HUNK_RE.match(line)
        if match and current is not None:
            start = int(match.group(1))
            count = 1 if match.group(2) is None else int(match.group(2))
            current.update(range(start, start + count))
    return added


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _string_text(node: ast.AST) -> str:
    return "".join(n.value for n in ast.walk(node)
                   if isinstance(n, ast.Constant) and isinstance(n.value, str))


def _subscripted_attribute(node: ast.expr) -> ast.Attribute | None:
    while isinstance(node, ast.Subscript):
        node = node.value
    return node if isinstance(node, ast.Attribute) else None


def token_events(source: str, path: str) -> list[Event]:
    """Every token write, token-state read and cursor call in ``source``, in line order."""
    events = []
    written = set()
    tree = ast.parse(source, filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            attribute = _subscripted_attribute(node)
            if attribute is not None and TOKEN_STATE.match(attribute.attr):
                written.add(id(attribute))
                events.append(Event(node.lineno, node.col_offset, STATE_WRITE, attribute.attr))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and TOKEN_STATE.match(node.attr) and id(node) not in written:
            if isinstance(node.ctx, ast.Store):
                events.append(Event(node.lineno, node.col_offset, STATE_WRITE, node.attr))
            elif isinstance(node.ctx, ast.Load):
                events.append(Event(node.lineno, node.col_offset, STATE_READ, node.attr))
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name == SET_MEM_TOKEN:
                events.append(Event(node.lineno, node.col_offset, SET_MEM_TOKEN, name))
            elif name == MEM_TOKEN_DATA:
                events.append(Event(node.lineno, node.col_offset, MEM_TOKEN_DATA, name))
            elif name in CURSOR_CALLS:
                events.append(Event(node.lineno, node.col_offset, CURSOR, name))
            elif name in ("setattr", "getattr") and len(node.args) >= 2 \
                    and TOKEN_STATE_TEXT.search(_string_text(node.args[1])):
                kind = STATE_WRITE if name == "setattr" else STATE_READ
                events.append(Event(node.lineno, node.col_offset, kind, _string_text(node.args[1])))
            for keyword in node.keywords:
                if keyword.arg in TOKEN_ARGUMENTS and not (
                        isinstance(keyword.value, ast.Constant) and keyword.value.value is None):
                    events.append(Event(keyword.value.lineno, keyword.value.col_offset,
                                        TOKEN_ARGUMENT, keyword.arg))
    return sorted(set(events))


def _git(args: list[str]) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotepath=off", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout


def diff_added_lines(from_ref: str | None, to_ref: str | None) -> dict[str, set[int]]:
    # The whole package roots, not just the files pre-commit passes in: rename detection needs
    # the deleted old path in the diff.
    diff_args = ["diff", "-U0", "--no-color", "--no-ext-diff", "--find-renames"]
    if from_ref and to_ref:
        diff_args.append(f"{from_ref}...{to_ref}")
    else:
        diff_args.append("HEAD")
    return parse_added_lines(_git([*diff_args, "--", *PACKAGE_ROOTS]))


def read_source(path: str, to_ref: str | None) -> str:
    if to_ref:
        return _git(["show", f"{to_ref}:{path}"])
    return Path(path).read_text(encoding="utf-8")


def check_diff(filenames: list[str]) -> int:
    candidates = {PurePosixPath(f).as_posix() for f in filenames}
    candidates = {f for f in candidates if _in_scope(f)}
    if not candidates:
        return 0

    from_ref = os.environ.get("PRE_COMMIT_FROM_REF")
    to_ref = os.environ.get("PRE_COMMIT_TO_REF")
    if not (from_ref and to_ref):
        from_ref = to_ref = None
    added = diff_added_lines(from_ref, to_ref)

    found = 0
    for path in sorted(candidates & added.keys()):
        if not added[path]:
            continue
        source = read_source(path, to_ref)
        try:
            events = token_events(source, path)
        except SyntaxError as exc:
            print(f"{path}:{exc.lineno or 0}: cannot parse, so its token writes were not checked: "
                  f"{exc.msg}")
            continue
        lines = source.splitlines()
        for event in events:
            if event.kind in WRITE_KINDS and event.line in added[path]:
                found += 1
                print(f"{path}:{event.line}:{event.col + 1}: adds a memory-token write "
                      f"({event.kind}: {event.name})")
                print(f"    {lines[event.line - 1].strip()}")
    if found:
        print(f"\nwarning: {found} new memory-token write(s). Memory tokens are being replaced by "
              "the GIR frame contract,\nand every token write has to move behind the GIR frame "
              "recorder before it is deleted.\nThis check does not fail the commit.")
    return 0


def inventory(package_dir: Path = PACKAGE_DIR) -> dict[str, list[Event]]:
    """``{path relative to the package: events}`` for every Python file outside Tests."""
    out = {}
    for path in sorted(package_dir.rglob("*.py")):
        relative = path.relative_to(package_dir).as_posix()
        if relative.split("/", 1)[0] in EXCLUDED_SUBDIRECTORIES:
            continue
        events = token_events(path.read_text(encoding="utf-8"), str(path))
        if events:
            out[relative] = events
    return out


def render_inventory(files: dict[str, list[Event]], detail: bool = False) -> str:
    lines = ["| file | %s |" % " | ".join(KINDS), "| --- |%s" % (" ---: |" * len(KINDS))]
    totals = collections.Counter()
    rows = []
    for path, events in files.items():
        counts = collections.Counter(event.kind for event in events)
        totals.update(counts)
        rows.append((-sum(counts[k] for k in WRITE_KINDS), path, counts))
    for _order, path, counts in sorted(rows):
        lines.append("| %s | %s |" % (path, " | ".join(str(counts[k]) for k in KINDS)))
    lines.append("| total | %s |" % " | ".join(str(totals[k]) for k in KINDS))
    if detail:
        lines.append("")
        for path, events in files.items():
            lines += ["%s:%d: %s %s" % (path, e.line, e.kind, e.name) for e in events]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("filenames", nargs="*", help="files pre-commit selected")
    parser.add_argument("--inventory", action="store_true",
                        help="count the token writes, reads and cursor calls of the whole package")
    parser.add_argument("--detail", action="store_true", help="with --inventory, list every one")
    args = parser.parse_args(argv)
    if args.inventory:
        print(render_inventory(inventory(), args.detail), end="")
        return 0
    return check_diff(args.filenames)


if __name__ == "__main__":
    sys.exit(main())
