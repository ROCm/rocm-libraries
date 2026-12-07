#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Fail on a memory-token write outside the GIR frame recorder, and inventory the token code.

Memory tokens are being replaced by the GIR frame contract. Every token write goes through the
GIR frame recorder (``Components/GirFrame/Recorder.py``), so that one file is where the tokens are
replaced; this hook fails (exit 1) on a write in any other file of the package it is given.

A token write is a use of a method named ``setMemToken``, called or not, a construction of
``MemTokenData``, under any name it is imported as, a token passed as a
``memToken``/``memoryToken``/``mem_token`` keyword argument, or a write to token state: an
attribute named ``memToken*``, ``mem_token``, ``*TokenIdx*``, ``dcpTokenGate`` or
``lockLdsReadTokenSwap``, assigned or deleted directly, through a subscript, through a local name
bound to it, by a method that changes it in place, or by ``setattr`` with a name that mentions
one. A call of the recorder helpers that put a token on an instruction or take it off without
naming the storage (``HELPER_CALLERS``) is one too, except from the files listed for it.

A ``setattr`` whose name is a variable is not seen. That is how AdaptiveGemmNTAB and RAP put back
every field of ``writer.states`` after emitting code twice from one snapshot, which restores the
values the recorder wrote rather than writing new ones.

Each file is checked whole. When ``PRE_COMMIT_FROM_REF`` and ``PRE_COMMIT_TO_REF`` are both set
its contents are read from ``TO``, otherwise from the working tree, and a git error other than a
missing file fails the hook. Test code (``<package root>/Tests``) is never checked.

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
#: The recorder helpers that put tokens on an instruction or take them off without naming the
#: storage they belong to, and the files, relative to a package root, that may call them: the TDM
#: components issue the tokens the recorder named (`tdmIssue`, `tdmStore`), and the GIR paths strip
#: the tokens of what GIR orders instead: the hand-over of a legacy kernel GIR owns, develop's
#: GirContract.py and the loop model's lowering.
HELPER_CALLERS = {
    "attachTokens": frozenset({"Components/TensorDataMover.py"}),
    "stamp": frozenset(),
    "dropTokens": frozenset({"Components/GirFrame/Finalize.py", "GirContract.py",
                             "Lowering/gir_to_rocisa.py"}),
}
#: The methods that change a list, dict or set in place.
MUTATORS = frozenset({"append", "extend", "insert", "pop", "remove", "clear", "update",
                      "setdefault", "popitem", "add", "discard", "sort", "reverse"})

SET_MEM_TOKEN = "setMemToken"
MEM_TOKEN_DATA = "MemTokenData"
TOKEN_ARGUMENT = "token argument"
STATE_WRITE = "state write"
HELPER = "recorder helper"
STATE_READ = "state read"
CURSOR = "cursor"
WRITE_KINDS = (SET_MEM_TOKEN, MEM_TOKEN_DATA, TOKEN_ARGUMENT, STATE_WRITE, HELPER)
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


def _subscript_base(node: ast.expr) -> ast.expr:
    while isinstance(node, ast.Subscript):
        node = node.value
    return node


def _token_state(node: ast.expr) -> tuple[ast.expr, str] | None:
    """`(the node naming it, its name)` when `node`, past any subscripts, is token state: an
    attribute named like it, or a `getattr` whose name mentions it."""
    base = _subscript_base(node)
    if isinstance(base, ast.Attribute) and TOKEN_STATE.match(base.attr):
        return base, base.attr
    if isinstance(base, ast.Call) and _call_name(base.func) == "getattr" and len(base.args) >= 2:
        text = _string_text(base.args[1])
        if TOKEN_STATE_TEXT.search(text):
            return base, text
    return None


def _written_through(node: ast.AST) -> ast.expr | None:
    """What `node` writes when it changes an object without rebinding a name: the target of a
    subscript store or delete, or the object a method that changes it in place is called on."""
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
        return node
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr in MUTATORS:
        return node.func.value
    return None


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """`{local name: imported name}` for `MemTokenData` and the recorder helpers imported under
    another name."""
    watched = {MEM_TOKEN_DATA, *HELPER_CALLERS}
    return {alias.asname: alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
            for alias in node.names if alias.name in watched and alias.asname}


def _scope_nodes(scope: ast.AST):
    """The nodes of `scope`, a module or a function, outside the functions and classes in it."""
    work = list(ast.iter_child_nodes(scope))
    while work:
        node = work.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            work.extend(ast.iter_child_nodes(node))


def _alias_writes(tree: ast.AST) -> list[Event]:
    """The writes through a local name bound to token state, such as `split =
    s.memTokenLdsSplit` followed by `split[0][1] = 3`. Each function is a scope of its own, and
    the module one more."""
    events = []
    scopes = [tree] + [node for node in ast.walk(tree)
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for scope in scopes:
        nodes = list(_scope_nodes(scope))
        aliases = {}
        for node in nodes:
            state = _token_state(node.value) if isinstance(node, ast.Assign) else None
            if state is not None:
                aliases.update((target.id, state[1]) for target in node.targets
                               if isinstance(target, ast.Name))
        for node in nodes:
            target = _written_through(node)
            base = _subscript_base(target) if target is not None else None
            if isinstance(base, ast.Name) and base.id in aliases:
                events.append(Event(node.lineno, node.col_offset, STATE_WRITE, aliases[base.id]))
    return events


def token_events(source: str, path: str) -> list[Event]:
    """Every token write, token-state read and cursor call in ``source``, in line order."""
    events = []
    written = set()
    tree = ast.parse(source, filename=path)
    aliases = _import_aliases(tree)
    for node in ast.walk(tree):
        target = _written_through(node)
        state = _token_state(target) if target is not None else None
        if state is not None:
            written.add(id(state[0]))
            events.append(Event(node.lineno, node.col_offset, STATE_WRITE, state[1]))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr == SET_MEM_TOKEN:
                events.append(Event(node.lineno, node.col_offset, SET_MEM_TOKEN, node.attr))
            elif TOKEN_STATE.match(node.attr) and id(node) not in written:
                kind = STATE_READ if isinstance(node.ctx, ast.Load) else STATE_WRITE
                events.append(Event(node.lineno, node.col_offset, kind, node.attr))
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if isinstance(node.func, ast.Name):
                name = aliases.get(name, name)
            if name == SET_MEM_TOKEN and isinstance(node.func, ast.Name):
                events.append(Event(node.lineno, node.col_offset, SET_MEM_TOKEN, name))
            elif name == MEM_TOKEN_DATA:
                events.append(Event(node.lineno, node.col_offset, MEM_TOKEN_DATA, name))
            elif name in HELPER_CALLERS:
                events.append(Event(node.lineno, node.col_offset, HELPER, name))
            elif _is_cursor_call(node.func):
                events.append(Event(node.lineno, node.col_offset, CURSOR, name))
            elif name in ("setattr", "getattr") and len(node.args) >= 2 and id(node) not in written:
                text = _string_text(node.args[1])
                if name == "getattr" and text == SET_MEM_TOKEN:
                    events.append(Event(node.lineno, node.col_offset, SET_MEM_TOKEN, text))
                elif TOKEN_STATE_TEXT.search(text):
                    kind = STATE_WRITE if name == "setattr" else STATE_READ
                    events.append(Event(node.lineno, node.col_offset, kind, text))
            for keyword in node.keywords:
                if keyword.arg in TOKEN_ARGUMENTS and not (
                        isinstance(keyword.value, ast.Constant) and keyword.value.value is None):
                    events.append(Event(keyword.value.lineno, keyword.value.col_offset,
                                        TOKEN_ARGUMENT, keyword.arg))
    events += _alias_writes(tree)
    return sorted(set(events))


def writes(events: list[Event], relative: str) -> list[Event]:
    """The token writes among the `events` of the file at `relative`: every one of WRITE_KINDS
    but a call of a recorder helper that `HELPER_CALLERS` allows that file."""
    return [event for event in events if event.kind in WRITE_KINDS
            and not (event.kind == HELPER and relative in HELPER_CALLERS.get(event.name, ()))]


def _git(*args: str) -> str:
    return subprocess.run(["git", "-c", "core.quotepath=off", *args], check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout


def read_source(path: str, to_ref: str | None) -> str | None:
    """The contents of `path`, or None when it does not exist there. Any other git failure raises
    `subprocess.CalledProcessError`."""
    if to_ref:
        if not _git("ls-tree", "--name-only", to_ref, "--", path).strip():
            return None
        return _git("show", f"{to_ref}:{path}")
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
        try:
            source = read_source(path, to_ref)
        except subprocess.CalledProcessError as exc:
            found += 1
            print(f"{path}: cannot read it at {to_ref}, so its token writes cannot be checked: "
                  f"{(exc.stderr or '').strip()}")
            continue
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
        for event in writes(events, relative):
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
