#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Fail on a memory-token write outside the GIR frame recorder, and inventory the token code.

Memory tokens are being replaced by the GIR frame contract. Every token write goes through the
GIR frame recorder (``Components/GirFrame/Recorder.py``), so that one file is where the tokens are
replaced; this hook fails (exit 1) on a write in any other file of the package it is given.

A token write is a call of a method named ``setMemToken``, a construction of ``MemTokenData``, a
token passed as a ``memToken``/``memoryToken``/``mem_token`` keyword argument, or a write to token
state: an attribute named ``memToken*``, ``mem_token``, ``*TokenIdx*``, ``dcpTokenGate`` or
``lockLdsReadTokenSwap``, assigned directly, through a subscript, or by ``setattr`` with a name
that mentions one.

Each file is checked whole. When ``PRE_COMMIT_FROM_REF`` and ``PRE_COMMIT_TO_REF`` are both set
its contents are read from ``TO``, otherwise from the working tree. Test code
(``<package root>/Tests``) is never checked.

``--inventory`` instead counts, per file of the package, the token writes, the reads of token
state, and the calls into the recorder's LDS token cursor; ``--detail`` lists every one.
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
#: The files, relative to a package root, that may write tokens.
ALLOWED = frozenset({"Components/GirFrame/Recorder.py"})

TOKEN_STATE = re.compile(r"^(memToken\w*|mem_token|\w*TokenIdx\w*|dcpTokenGate|lockLdsReadTokenSwap)$")
TOKEN_STATE_TEXT = re.compile(r"memToken|mem_token|TokenIdx|dcpTokenGate|lockLdsReadTokenSwap")
TOKEN_ARGUMENTS = frozenset({"memToken", "memoryToken", "mem_token"})
#: The `LdsCursor` methods, called through a recorder's `cursor`.
CURSOR_METHODS = frozenset({"next", "swap", "toggleWrite", "lockRead", "resetForTailLoop",
                            "backEdgeMap", "tailBarrierTokens"})

SET_MEM_TOKEN = "setMemToken"
MEM_TOKEN_DATA = "MemTokenData"
TOKEN_ARGUMENT = "token argument"
STATE_WRITE = "state write"
STATE_READ = "state read"
CURSOR = "cursor"
WRITE_KINDS = (SET_MEM_TOKEN, MEM_TOKEN_DATA, TOKEN_ARGUMENT, STATE_WRITE)
KINDS = WRITE_KINDS + (STATE_READ, CURSOR)

Event = collections.namedtuple("Event", "line col kind name")


def package_relative(path: str) -> str | None:
    """`path` relative to its package root, or None when the hook does not check it."""
    if not path.endswith(".py"):
        return None
    for root in PACKAGE_ROOTS:
        if not path.startswith(root + "/"):
            continue
        relative = path[len(root) + 1 :]
        if relative.split("/", 1)[0] in EXCLUDED_SUBDIRECTORIES:
            return None
        return relative
    return None


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _is_cursor_call(func: ast.expr) -> bool:
    return isinstance(func, ast.Attribute) and func.attr in CURSOR_METHODS \
        and isinstance(func.value, ast.Attribute) and func.value.attr == "cursor"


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
            elif _is_cursor_call(node.func):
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


def read_source(path: str, to_ref: str | None) -> str | None:
    """The contents of `path`, or None when it does not exist there."""
    if to_ref:
        result = subprocess.run(["git", "-c", "core.quotepath=off", "show", f"{to_ref}:{path}"],
                                capture_output=True, text=True, encoding="utf-8")
        return result.stdout if result.returncode == 0 else None
    file = Path(path)
    return file.read_text(encoding="utf-8") if file.is_file() else None


def check_files(filenames: list[str]) -> int:
    from_ref = os.environ.get("PRE_COMMIT_FROM_REF")
    to_ref = os.environ.get("PRE_COMMIT_TO_REF")
    if not (from_ref and to_ref):
        to_ref = None

    found = 0
    for path in sorted({PurePosixPath(f).as_posix() for f in filenames}):
        relative = package_relative(path)
        if relative is None or relative in ALLOWED:
            continue
        source = read_source(path, to_ref)
        if source is None:
            continue
        try:
            events = token_events(source, path)
        except SyntaxError as exc:
            found += 1
            print(f"{path}:{exc.lineno or 0}: cannot parse, so its token writes cannot be checked: "
                  f"{exc.msg}")
            continue
        lines = source.splitlines()
        for event in events:
            if event.kind in WRITE_KINDS:
                found += 1
                print(f"{path}:{event.line}:{event.col + 1}: writes a memory token outside the GIR "
                      f"frame recorder ({event.kind}: {event.name})")
                print(f"    {lines[event.line - 1].strip()}")
    if found:
        print(f"\nerror: {found} memory-token write(s) outside {', '.join(sorted(ALLOWED))}.\n"
              "Tag the access through the GIR frame recorder (recorderOf(writer)) instead, which "
              "names the LDS storage it touches.")
        return 1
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
    return check_files(args.filenames)


if __name__ == "__main__":
    sys.exit(main())
