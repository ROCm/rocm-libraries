# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The CTest entries CMake sources register, read without running CMake: what the test registration check
(rkmon_lib/ctest_entries.py) reads.

`tree(files)` reads each CMake file (path -> text) and returns every test the files register: an `Entry` holds its
add_test() arguments, the properties set_tests_properties() and set_property(TEST) give it (from any of the files),
the conditions it is registered under and where it is registered. `scan(files)` returns them with the files' install()
rules: an `Install` holds the folders an install(DIRECTORY) copies and the names it leaves out, or the files an
install(FILES) or install(PROGRAMS) copies, so a reader can tell which test files an installed test tree holds.

How a file is read:
- Each file is read on its own, from an empty scope; include() is not followed. A variable the file does not set (one
  another file, the cache or the command line sets) stays a reference: `${_X}` is what a convention names, and the
  variables the file sets itself (the file list a foreach builds) are expanded. A cache entry or option() the file
  declares stays a reference too, since a user may set it.
- A function or macro any of the files defines runs where it is called, with its arguments, cmake_parse_arguments()
  included.
- An if() whose condition the file decides (its own variables, a function's arguments) takes its branch; one it cannot
  (WIN32, a cache option) runs every branch, and each entry keeps the undecided conditions it sits under
  (`conditions`). A variable an undecided branch sets keeps that branch's conditions: an if() its value decides, that
  its value before the branch would decide the other way, is undecided, and holds where those conditions hold (or
  where they do not). `scan(files, forced)` reads the files as one configuration would: an undecided condition
  FORCED names (by its text, or by the text of its negation) holds or fails as FORCED says. A while() runs while its
  condition holds, at most WHILE_CAP times; an undecided one runs once.
- Test code that CMake writes as text (a set(), string() or list() value that holds add_test(), as an install's
  CTestTestfile is written) is read again as CMake in a scope of its own once the file is read: `generated` entries.
- An entry's `line` is the line of the file's own statement that registered it or wrote its text: the call of a
  helper function, never a line inside the helper.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import posixpath
import re
from typing import NamedTuple

LOOP_CAP = (
    2000  # foreach items run, at most (a RANGE or a list that size is no file list)
)
WHILE_CAP = 100  # while() bodies run, at most, while the condition holds
CALL_DEPTH = 8  # nested function and macro calls followed, at most
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BRACKET_OPEN = re.compile(r"\[(=*)\[")
_FALSE = {"", "0", "OFF", "NO", "FALSE", "N", "IGNORE", "NOTFOUND"}
_TRUE = {"1", "ON", "YES", "TRUE", "Y"}
# An unquoted name in a condition that the file never sets reads as a configure-time variable (WIN32,
# CMAKE_SYSTEM_NAME, MY_OPTION, a_flag), so the condition is undecided; any other word is a string.
_CONFIG_NAME = re.compile(r"[A-Z][A-Z0-9_]+|[A-Za-z0-9]*_[A-Za-z0-9_]*")
_TEXT_COMMANDS = ("add_test(", "set_tests_properties(", "set_property(")
# install()'s words that end its list of folders or files
_INSTALL_WORDS = {
    "PERMISSIONS",
    "RENAME",
    "DESTINATION",
    "TYPE",
    "FILE_PERMISSIONS",
    "DIRECTORY_PERMISSIONS",
    "USE_SOURCE_PERMISSIONS",
    "OPTIONAL",
    "MESSAGE_NEVER",
    "CONFIGURATIONS",
    "COMPONENT",
    "EXCLUDE_FROM_ALL",
    "FILES_MATCHING",
    "PATTERN",
    "REGEX",
}
_SOURCE_DIR = re.compile(r"\$\{CMAKE_CURRENT_(?:SOURCE|LIST)_DIR\}")


class Arg(NamedTuple):
    """One argument as written: a quoted one's text between its quotes, escapes kept; a bracket one's text; an unquoted
    one's text, a legacy quoted part (`-Dx="a b"`) and its quotes included."""

    text: str
    kind: str  # "quoted", "bracket" or "unquoted"


class Command(NamedTuple):
    name: str  # lower case
    args: tuple[Arg, ...]
    line: int  # 1-based, of the command's name
    offset: int  # the name's character offset in the text


@dataclasses.dataclass
class Entry:
    """One registered test."""

    name: str
    path: str  # the CMake file
    line: int  # the file's statement that registered it, or wrote its text
    command: list[
        str
    ]  # the arguments after the name (NAME and COMMAND taken off), as the file expands them
    properties: dict[str, str] = dataclasses.field(default_factory=dict)
    conditions: tuple[
        str, ...
    ] = ()  # the undecided if() conditions it sits under, outermost first
    generated: bool = (
        False  # written as text (an install's CTestTestfile), not registered directly
    )

    @property
    def labels(self) -> list[str]:
        return [x for x in re.split(r"\\?;", self.properties.get("LABELS", "")) if x]


class Install(NamedTuple):
    """One install() rule. An install(DIRECTORY) rule: the folders it copies, as tree paths (one that holds a variable
    the file does not set stays as written), and what it leaves out: the names its `PATTERN <glob> EXCLUDE` globs match
    (a file's or a folder's name) and the paths its `REGEX <expression> EXCLUDE` expressions find; with FILES_MATCHING,
    it copies only the files its other globs and expressions match. An install(FILES) or install(PROGRAMS) rule: the
    files it copies under their own names (`files`, tree paths as `dirs` are; none when it renames its file).
    """

    path: str  # the CMake file
    line: int
    dirs: tuple[str, ...]
    excluded: tuple[str, ...]  # globs
    excluded_rx: tuple[str, ...]
    only: tuple[str, ...] = ()  # FILES_MATCHING globs
    only_rx: tuple[str, ...] = ()
    files: tuple[str, ...] = ()

    def copies(self, rel: str, full: str = "") -> bool:
        """Whether the rule copies the file at REL, its path under one of the rule's folders; its REGEX expressions
        search FULL, the file's whole path (REL when not given)."""
        parts = [p for p in rel.split("/") if p]
        whole = full or rel
        if any(fnmatch.fnmatchcase(p, g) for p in parts for g in self.excluded):
            return False
        if any(_finds(x, whole) for x in self.excluded_rx):
            return False
        if not (self.only or self.only_rx):
            return True
        return any(fnmatch.fnmatchcase(parts[-1], g) for g in self.only) or any(
            _finds(x, whole) for x in self.only_rx
        )


def _finds(expression: str, text: str) -> bool:
    try:
        return re.search(expression, text) is not None
    except re.error:
        return False


def split_list(value: str) -> list[str]:
    """A CMake list's elements: split on `;` but not on `\\;`, empty elements dropped."""
    return [p.replace("\\;", ";") for p in re.split(r"(?<!\\);", value or "") if p]


# --- the lexer ---------------------------------------------------------------------------------------------------------


def _bracket_end(text: str, i: int) -> tuple[str, int] | None:
    """A bracket argument or comment opening at i: (its content, the index after it), or None."""
    m = _BRACKET_OPEN.match(text, i)
    if not m:
        return None
    close = "]" + m.group(1) + "]"
    j = text.find(close, m.end())
    if j < 0:
        return text[m.end() :], len(text)
    return text[m.end() : j], j + len(close)


def _skip_comment(text: str, i: int) -> int:
    """The index after the comment that starts at i (text[i] == '#')."""
    b = _bracket_end(text, i + 1)
    if b is not None:
        return b[1]
    j = text.find("\n", i)
    return len(text) if j < 0 else j


def _quoted_end(text: str, i: int) -> int:
    """The index of the quote that closes the quoted text opening at i (text[i] == '"'), or len(text)."""
    j = i + 1
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == '"':
            return j
        j += 1
    return len(text)


def commands(text: str) -> list[Command]:
    """Every command invocation in the text, in order (control-flow commands included)."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "#":
            i = _skip_comment(text, i)
            continue
        if c == '"':  # stray text outside a command: skip it whole
            i = _quoted_end(text, i) + 1
            continue
        m = _IDENT.match(text, i) if (c.isalpha() or c == "_") else None
        if not m or (i and (text[i - 1].isalnum() or text[i - 1] in "_${")):
            i += 1
            continue
        j = m.end()
        while j < n and text[j] in " \t":
            j += 1
        if j >= n or text[j] != "(":
            i = m.end()
            continue
        args, end = _args(text, j + 1)
        out.append(
            Command(m.group(0).lower(), tuple(args), text.count("\n", 0, i) + 1, i)
        )
        i = end
    return out


def _args(text: str, i: int) -> tuple[list[Arg], int]:
    """The arguments of a command whose '(' ends just before i, and the index after its ')'."""
    args: list[Arg] = []
    depth, n = 1, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#":
            i = _skip_comment(text, i)
        elif c == "(":
            depth += 1
            args.append(Arg("(", "unquoted"))
            i += 1
        elif c == ")":
            depth -= 1
            i += 1
            if depth == 0:
                return args, i
            args.append(Arg(")", "unquoted"))
        elif c == '"':
            j = _quoted_end(text, i)
            args.append(Arg(text[i + 1 : j], "quoted"))
            i = j + 1
        elif c == "[" and _BRACKET_OPEN.match(text, i):
            content, i = _bracket_end(text, i)
            args.append(Arg(content, "bracket"))
        else:
            j = i
            while j < n and text[j] not in " \t\r\n()#":
                if text[j] == "\\":
                    j += 2
                elif (
                    text[j] == '"'
                ):  # a legacy quoted part: it and its quotes stay in the argument
                    j = _quoted_end(text, j) + 1
                else:
                    j += 1
            args.append(Arg(text[i:j], "unquoted"))
            i = j
    return args, n


# --- values ------------------------------------------------------------------------------------------------------------

_ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}


def _value(text: str, variables: dict) -> str:
    """TEXT with its escapes taken (`\\;` kept, as CMake keeps it) and each `${NAME}` it holds replaced by the value
    VARIABLES holds for it (`_Var`); a name VARIABLES does not hold stays `${NAME}`. `$ENV{...}` and generator
    expressions stay as written."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            d = text[i + 1]
            if d == "\n":
                pass
            elif d == ";":
                out.append("\\;")
            else:
                out.append(_ESCAPES.get(d, d))
            i += 2
        elif c == "$" and text.startswith("${", i):
            ref, i = _reference(text, i, variables)
            out.append(ref)
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _reference(text: str, i: int, variables: dict) -> tuple[str, int]:
    """The value of the `${...}` at i (nested references expanded first), and the index after it."""
    j, name = i + 2, []
    while j < len(text):
        if text.startswith("${", j):
            inner, j = _reference(text, j, variables)
            name.append(inner)
            continue
        if text[j] == "}":
            break
        name.append(text[j])
        j += 1
    key = "".join(name)
    if key in variables:
        return variables[key].value, j + 1
    return "${" + key + "}", j + 1


def _expand(args, variables: dict) -> list[str]:
    """Arguments as the command gets them: a quoted or bracket one whole (an empty one too), an unquoted one split into
    its list's elements (an empty one dropped)."""
    out = []
    for a in args:
        if a.kind == "bracket":
            out.append(a.text)
        elif a.kind == "quoted":
            out.append(_value(a.text, variables))
        elif a.text:
            out += split_list(_value(a.text, variables))
    return out


def _unresolved(value: str) -> bool:
    """VALUE holds a reference the file could not expand."""
    return "${" in value


# --- conditions --------------------------------------------------------------------------------------------------------

_UNARY = {
    "EXISTS",
    "COMMAND",
    "DEFINED",
    "TARGET",
    "POLICY",
    "TEST",
    "IS_DIRECTORY",
    "IS_SYMLINK",
    "IS_ABSOLUTE",
    "IS_READABLE",
    "IS_WRITABLE",
    "IS_EXECUTABLE",
}
_BINARY = {
    "EQUAL",
    "LESS",
    "GREATER",
    "LESS_EQUAL",
    "GREATER_EQUAL",
    "STREQUAL",
    "STRLESS",
    "STRGREATER",
    "STRLESS_EQUAL",
    "STRGREATER_EQUAL",
    "VERSION_EQUAL",
    "VERSION_LESS",
    "VERSION_GREATER",
    "VERSION_LESS_EQUAL",
    "VERSION_GREATER_EQUAL",
    "MATCHES",
    "IN_LIST",
    "PATH_EQUAL",
    "IS_NEWER_THAN",
}


def _constant(text: str) -> bool | None:
    """CMake's truth value of a constant, or None when TEXT is no constant."""
    u = text.upper()
    if u in _TRUE:
        return True
    if u in _FALSE or u.endswith("-NOTFOUND"):
        return False
    if re.fullmatch(r"[+-]?\d+(\.\d+)?", text):
        return float(text) != 0
    return None


def _truth(value: str) -> bool | None:
    """A variable's value as a condition: None when it rests on a reference the file could not expand."""
    if _unresolved(value):
        stripped = re.sub(r"\$\{[^}]*\}", "", value).strip()
        return True if stripped and _constant(stripped) is not False else None
    c = _constant(value)
    return True if c is None else c


class _Condition:
    """One if() or while() condition, decided where the file's variables decide it: True, False or None (undecided).
    The arguments are expanded first; an unquoted argument that names a variable stands for its value, as in CMake.
    """

    def __init__(self, run: "_Run", args):
        self.run = run
        self.tokens = [
            (_value(a.text, run.vars) if a.kind != "bracket" else a.text, a.kind)
            for a in args
        ]
        self.i = 0

    def decide(self) -> bool | None:
        try:
            got = self._or()
        except (IndexError, ValueError, KeyError, re.error):
            return None
        return got if self.i >= len(self.tokens) else None

    def _peek(self) -> str | None:
        if self.i < len(self.tokens) and self.tokens[self.i][1] == "unquoted":
            return self.tokens[self.i][0]
        return None

    def _or(self):
        left = self._and()
        while self._peek() == "OR":
            self.i += 1
            right = self._and()
            left = (
                True
                if left is True or right is True
                else (False if left is False and right is False else None)
            )
        return left

    def _and(self):
        left = self._not()
        while self._peek() == "AND":
            self.i += 1
            right = self._not()
            left = (
                False
                if left is False or right is False
                else (True if left is True and right is True else None)
            )
        return left

    def _not(self):
        if self._peek() == "NOT":
            self.i += 1
            got = self._not()
            return None if got is None else not got
        return self._test()

    def _test(self):
        word = self._peek()
        if word == "(":
            self.i += 1
            got = self._or()
            if self._peek() != ")":
                raise ValueError("unbalanced")
            self.i += 1
            return got
        if word in _UNARY:
            self.i += 1
            text, _kind = self.tokens[self.i]
            self.i += 1
            if word == "DEFINED":
                return self.run.defined(text)
            if word == "COMMAND":
                return True if text.lower() in self.run.functions else None
            return None
        left = self.tokens[self.i]
        self.i += 1
        op = self._peek()
        if op in _BINARY:
            self.i += 1
            right = self.tokens[self.i]
            self.i += 1
            return self._binary(left, op, right)
        return self._single(left)

    def _operand(self, token, left: bool) -> str | None:
        """A comparison operand's value: a variable's value, the text itself, or None when it rests on what the file
        does not set."""
        text, kind = token
        if kind == "unquoted":
            var = self.run.vars.get(text)
            if var is not None:
                return None if _unresolved(var.value) else var.value
            if left and _CONFIG_NAME.fullmatch(text) and _constant(text) is None:
                return None
        return None if _unresolved(text) else text

    def _binary(self, left, op: str, right):
        if op == "IN_LIST":
            item = self._operand(left, True)
            var = self.run.vars.get(right[0])
            if item is None or var is None or _unresolved(var.value):
                return None
            return item in split_list(var.value)
        a, b = self._operand(left, True), self._operand(right, False)
        if a is None or b is None:
            return None
        if op == "MATCHES":
            return re.search(b, a) is not None
        if op in ("STREQUAL", "PATH_EQUAL"):
            return a == b
        if op.startswith("STR"):
            return {
                "STRLESS": a < b,
                "STRGREATER": a > b,
                "STRLESS_EQUAL": a <= b,
                "STRGREATER_EQUAL": a >= b,
            }[op]
        if op.startswith("VERSION_"):
            va, vb = _version(a), _version(b)
            if va is None or vb is None:
                return None
            return {
                "VERSION_EQUAL": va == vb,
                "VERSION_LESS": va < vb,
                "VERSION_GREATER": va > vb,
                "VERSION_LESS_EQUAL": va <= vb,
                "VERSION_GREATER_EQUAL": va >= vb,
            }[op]
        if op == "IS_NEWER_THAN":
            return None
        try:
            x, y = float(a), float(b)
        except ValueError:
            return False
        return {
            "EQUAL": x == y,
            "LESS": x < y,
            "GREATER": x > y,
            "LESS_EQUAL": x <= y,
            "GREATER_EQUAL": x >= y,
        }[op]

    def _single(self, token) -> bool | None:
        text, kind = token
        c = _constant(text)
        if c is not None:
            return c
        if kind != "unquoted":
            return None if _unresolved(text) else False
        var = self.run.vars.get(text)
        if var is not None:
            return _truth(var.value)
        if _unresolved(text):
            return None
        return None if _CONFIG_NAME.fullmatch(text) else False


def _version(text: str) -> tuple[int, ...] | None:
    if not re.fullmatch(r"\d+(\.\d+)*", text):
        return None
    return tuple(int(x) for x in text.split("."))


def _condition_text(args) -> str:
    return " ".join(
        (f'"{a.text}"' if a.kind == "quoted" else a.text) for a in args
    ).strip()


# --- blocks ------------------------------------------------------------------------------------------------------------


def _blocks(cmds: list[Command], i: int = 0, stop=()) -> tuple[list, int]:
    """Commands as nested blocks, from i up to the first command named in STOP: ("cmd", c), ("loop", c, body),
    ("if", [(condition command or None, body), ...]), ("def", c, body). The index of that stop command.
    """
    out: list = []
    while i < len(cmds):
        c = cmds[i]
        if c.name in stop:
            return out, i
        if c.name in ("foreach", "while"):
            body, i = _blocks(cmds, i + 1, ("end" + c.name,))
            out.append(("loop", c, body))
        elif c.name in ("function", "macro"):
            body, i = _blocks(cmds, i + 1, ("end" + c.name,))
            out.append(("def", c, body))
        elif c.name == "block":
            body, i = _blocks(cmds, i + 1, ("endblock",))
            out.append(("if", [(None, body)]))
        elif c.name == "if":
            branches, cond = [], c
            while True:
                body, i = _blocks(cmds, i + 1, ("elseif", "else", "endif"))
                branches.append((cond, body))
                if i >= len(cmds) or cmds[i].name == "endif":
                    break
                cond = cmds[i] if cmds[i].name == "elseif" else None
            out.append(("if", branches))
        else:
            out.append(("cmd", c))
        i += 1
    return out, i


class Definition(NamedTuple):
    kind: str  # "function" or "macro"
    params: tuple[str, ...]
    body: list
    path: str


def definitions(files: dict[str, str]) -> dict[str, Definition]:
    """Every function and macro the files define, by lower-case name; a name defined in more than one file keeps the
    first file's (by path)."""
    out: dict[str, Definition] = {}

    def walk(nodes, path):
        for node in nodes:
            if node[0] == "def":
                words = [a.text for a in node[1].args]
                if words and words[0].lower() not in out:
                    out[words[0].lower()] = Definition(
                        node[1].name, tuple(words[1:]), node[2], path
                    )
            elif node[0] == "loop":
                walk(node[2], path)
            elif node[0] == "if":
                for _cond, body in node[1]:
                    walk(body, path)

    for path in sorted(files):
        walk(_blocks(commands(files[path]))[0], path)
    return out


# --- running -----------------------------------------------------------------------------------------------------------


class _Return(Exception):
    """return() inside a function or macro body."""


class _Break(Exception):
    """break() inside a loop."""


class _Continue(Exception):
    """continue() inside a loop."""


class _Var(NamedTuple):
    value: str
    spans: (
        tuple
    ) = ()  # where its text came from: (start, end, line, conditions), over value
    # the undecided conditions the set() that gave it this value ran under
    under: tuple = ()
    # its value before the branch that set it under them (None: not set)
    prior: str | None = None


class _Run:
    """One file's run: its variables, the entries and test properties it registers, and the statement line every
    write is attributed to."""

    def __init__(
        self,
        path: str,
        functions: dict[str, Definition],
        forced: dict[str, bool] | None = None,
    ):
        self.path = path
        self.functions = dict(functions)
        # condition text -> whether it holds, in the configuration read
        self.forced = dict(forced or {})
        self.vars: dict[str, _Var] = {}  # a name known not to be set holds "" (`drop`)
        self.unset: set[str] = (
            set()
        )  # names known not to be set (unset(), cmake_parse_arguments)
        self.entries: list[Entry] = []
        self.props: list[tuple[list[str], dict[str, str]]] = []
        self.installs: list[Install] = []
        self.depth = 0
        self.line = 0  # the line of the file's own statement running now
        self.parent_writes: dict[str, _Var | None] | None = (
            None  # the running function's PARENT_SCOPE sets
        )
        self.loop_conds = -1  # the condition depth the innermost loop runs at

    def defined(self, name: str) -> bool | None:
        if name in self.unset:
            return False
        return True if name in self.vars else None

    def _spans(self, name: str, value: str, conds: tuple) -> tuple:
        """Where each part of a new value of NAME came from: a value that extends the old one keeps the old parts and
        adds the new one."""
        old = self.vars.get(name)
        if old is not None and old.value and value.startswith(old.value):
            return old.spans + ((len(old.value), len(value), self.line, conds),)
        return ((0, len(value), self.line, conds),)

    def assign(self, name: str, value: str, conds: tuple) -> None:
        old = self.vars.get(name)
        if old is None or name in self.unset:
            prior = None
        elif old.under == conds:
            # another set() under the same conditions: the value before them stays
            prior = old.prior
        else:
            prior = old.value
        self.vars[name] = _Var(value, self._spans(name, value, conds), conds, prior)
        self.unset.discard(name)

    def drop(self, name: str) -> None:
        """NAME is known not to be set: it expands to nothing, as CMake expands it."""
        self.vars[name] = _Var("")
        self.unset.add(name)

    def run(self, nodes: list, conds: tuple = ()) -> None:
        for node in nodes:
            if node[0] == "cmd":
                self.command(node[1], conds)
            elif node[0] == "loop":
                self.loop(node[1], node[2], conds)
            elif node[0] == "if":
                self.branch(node[1], conds)
            elif node[0] == "def":
                words = _expand(node[1].args, self.vars)
                if words:
                    self.functions[words[0].lower()] = Definition(
                        node[1].name, tuple(words[1:]), node[2], self.path
                    )

    def branch(self, branches: list, conds: tuple) -> None:
        """An if() chain: the first branch whose condition holds runs; an undecided condition runs its branch with the
        condition kept, and the chain goes on to the next branches, which keep its negation.
        """
        undecided: list[str] = []
        for cond, body in branches:
            if cond is None:  # else(), or a block()
                got, text = True, None
            else:
                got, text = (
                    _Condition(self, cond.args).decide(),
                    _condition_text(cond.args),
                )
                if got is not None:
                    got, text = self._set_under(cond.args, conds, got, text)
                if got is None:
                    got = self._forced(text)
            if got is False:
                continue
            negated = tuple(f"NOT ({t})" for t in undecided)
            if got is True:
                self.run(body, conds + negated)
                return
            self.run(body, conds + negated + (text,))
            undecided.append(text)

    def _forced(self, text: str) -> bool | None:
        """Whether the undecided condition TEXT holds in the configuration read (`forced`, which may name it or its
        negation); None if that does not say."""
        if text in self.forced:
            return self.forced[text]
        if f"NOT ({text})" in self.forced:
            return not self.forced[f"NOT ({text})"]
        if (
            text.startswith("NOT (")
            and text.endswith(")")
            and text[5:-1] in self.forced
        ):
            return not self.forced[text[5:-1]]
        return None

    def _set_under(
        self, args, conds: tuple, got: bool, text: str
    ) -> tuple[bool | None, str]:
        """A condition (ARGS, TEXT) decided GOT that reads a variable an undecided branch set, under conditions that
        CONDS (the ones the if() sits under) do not hold, where its value before that branch decides it the other way:
        undecided, holding where those conditions hold (GOT True) or where they do not. Else (GOT, TEXT).
        """
        names = {a.text for a in args if a.kind == "unquoted"} | {
            n for a in args for n in re.findall(r"\$\{([A-Za-z0-9_.+-]+)\}", a.text)
        }
        for name in sorted(names):
            var = self.vars.get(name)
            extra = tuple(t for t in var.under if t not in conds) if var else ()
            if not extra:
                continue
            saved = self.vars
            self.vars = dict(saved)
            if var.prior is None:
                self.vars.pop(name)
            else:
                self.vars[name] = _Var(var.prior)
            try:
                before = _Condition(self, args).decide()
            finally:
                self.vars = saved
            if before != got:
                where = (
                    extra[0]
                    if len(extra) == 1
                    else " AND ".join(f"({t})" for t in extra)
                )
                return None, where if got else f"NOT ({where})"
        return got, text

    def loop(self, c: Command, body: list, conds: tuple) -> None:
        outer, self.loop_conds = self.loop_conds, len(conds)
        try:
            if c.name == "while":
                for _ in range(WHILE_CAP):
                    got = _Condition(self, c.args).decide()
                    if got is False:
                        break
                    inner = conds + (() if got else (_condition_text(c.args),))
                    self.loop_conds = len(inner)
                    if not self._iterate(body, inner) or got is None:
                        break
                return
            words = _expand(c.args, self.vars)
            if not words:
                return
            var, items = words[0], self._items(words[1:])
            saved = self.vars.get(var)
            for item in items[:LOOP_CAP]:
                self.vars[var] = _Var(item)
                if not self._iterate(body, conds):
                    break
            if saved is None:
                self.vars.pop(var, None)
            else:
                self.vars[var] = saved
        finally:
            self.loop_conds = outer

    def _iterate(self, body: list, conds: tuple) -> bool:
        """One loop body; False on break()."""
        try:
            self.run(body, conds)
        except _Break:
            return False
        except _Continue:
            pass
        return True

    def _items(self, rest: list[str]) -> list[str]:
        if rest[:1] == ["RANGE"]:
            nums = [int(x) for x in rest[1:] if re.fullmatch(r"-?\d+", x)]
            if len(nums) == 1:
                return [str(k) for k in range(0, nums[0] + 1)]
            if len(nums) >= 2:
                step = nums[2] if len(nums) > 2 and nums[2] > 0 else 1
                return [str(k) for k in range(nums[0], nums[1] + 1, step)]
            return []
        if rest[:2] == ["IN", "ZIP_LISTS"]:
            return []
        if rest[:1] != ["IN"]:
            return rest
        items, mode = [], None
        for a in rest[1:]:
            if a in ("LISTS", "ITEMS"):
                mode = a
            elif mode == "LISTS":
                var = self.vars.get(a)
                items += split_list(var.value) if var else []
            elif mode == "ITEMS":
                items.append(a)
        return items

    def command(self, c: Command, conds: tuple) -> None:
        if self.depth == 0:
            self.line = c.line
        if c.name in self.functions:
            self.call(c, conds)
            return
        handler = getattr(self, "_c_" + c.name, None)
        if handler is not None:
            handler(c, conds)

    def call(self, c: Command, conds: tuple) -> None:
        if self.depth >= CALL_DEPTH:
            return
        definition = self.functions[c.name]
        args = _expand(c.args, self.vars)
        bound = {
            "ARGC": str(len(args)),
            "ARGV": ";".join(args),
            "ARGN": ";".join(args[len(definition.params) :]),
            **{f"ARGV{k}": a for k, a in enumerate(args)},
            **{
                p: (args[k] if k < len(args) else "")
                for k, p in enumerate(definition.params)
            },
        }
        saved_vars, saved_unset = dict(self.vars), set(self.unset)
        outer_writes, outer_loop = self.parent_writes, self.loop_conds
        if definition.kind == "function":
            self.parent_writes = {}
        self.loop_conds = -1
        for k, v in bound.items():
            self.vars[k] = _Var(v)
        self.depth += 1
        try:
            self.run(definition.body, conds)
        except (_Return, _Break, _Continue):
            pass
        finally:
            self.depth -= 1
            self.loop_conds = outer_loop
        if (
            definition.kind == "function"
        ):  # its own scope: only what it sets with PARENT_SCOPE leaves it
            writes, self.parent_writes = self.parent_writes, outer_writes
            self.vars, self.unset = saved_vars, saved_unset
            for k, v in writes.items():
                if v is None:
                    self.drop(k)
                else:
                    self.vars[k] = v
                    self.unset.discard(k)
        else:
            for k in bound:
                if k in saved_vars:
                    self.vars[k] = saved_vars[k]
                else:
                    self.vars.pop(k, None)

    # --- the commands read ---------------------------------------------------------------------------------------------

    def _c_return(self, c: Command, conds: tuple) -> None:
        if self.depth:
            raise _Return()

    def _c_break(self, c: Command, conds: tuple) -> None:
        if (
            self.loop_conds >= 0 and len(conds) == self.loop_conds
        ):  # never under an undecided condition
            raise _Break()

    def _c_continue(self, c: Command, conds: tuple) -> None:
        if self.loop_conds >= 0 and len(conds) == self.loop_conds:
            raise _Continue()

    def _c_set(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if not words:
            return
        name, rest = words[0], words[1:]
        if "CACHE" in rest:  # a cache entry: a user may set it, so it stays a reference
            return
        parent = bool(rest) and rest[-1] == "PARENT_SCOPE"
        if parent:
            rest = rest[:-1]
        if parent and self.parent_writes is not None:
            value = ";".join(rest)
            self.parent_writes[name] = (
                _Var(value, self._spans(name, value, conds)) if rest else None
            )
            return
        if not rest:
            self.drop(name)
            return
        self.assign(name, ";".join(rest), conds)

    def _c_unset(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if not words or "CACHE" in words[1:]:
            return
        if words[1:2] == ["PARENT_SCOPE"] and self.parent_writes is not None:
            self.parent_writes[words[0]] = None
        else:
            self.drop(words[0])

    def _c_cmake_parse_arguments(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if words[:1] == ["PARSE_ARGV"]:
            if len(words) < 6 or not words[1].isdigit():
                return
            start, (prefix, options, ones, multis) = int(words[1]), words[2:6]
            argc = self.vars.get("ARGC")
            count = int(argc.value) if argc and argc.value.isdigit() else 0
            given = [
                self.vars[f"ARGV{k}"].value
                for k in range(start, count)
                if f"ARGV{k}" in self.vars
            ]
        else:
            if len(words) < 4:
                return
            prefix, options, ones, multis = words[:4]
            given = words[4:]
        options, ones, multis = (
            split_list(options),
            split_list(ones),
            split_list(multis),
        )
        keywords = set(options) | set(ones) | set(multis)
        found: dict[str, list[str]] = {}
        unparsed: list[str] = []
        current = None
        for w in given:
            if w in keywords:
                found.setdefault(w, [])
                current = None if w in options else w
                continue
            if current in ones:
                found[current].append(w)
                current = None
            elif current in multis:
                found[current].append(w)
            else:
                unparsed.append(w)
        for o in options:
            self.assign(f"{prefix}_{o}", "TRUE" if o in found else "FALSE", conds)
        for k in list(ones) + list(multis):
            if found.get(k):
                self.assign(f"{prefix}_{k}", ";".join(found[k]), conds)
            else:
                self.drop(f"{prefix}_{k}")
        if unparsed:
            self.assign(f"{prefix}_UNPARSED_ARGUMENTS", ";".join(unparsed), conds)
        else:
            self.drop(f"{prefix}_UNPARSED_ARGUMENTS")

    def _c_list(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if len(words) < 2:
            return
        op, name, rest = words[0], words[1], words[2:]
        var = self.vars.get(name)
        cur = split_list(var.value) if var else []
        new: list[str] | None = None
        if op == "APPEND":
            new = cur + rest if rest else None
        elif op == "PREPEND":
            new = rest + cur if rest else None
        elif op == "INSERT" and rest and rest[0].lstrip("-").isdigit():
            k = int(rest[0])
            new = cur[:k] + rest[1:] + cur[k:]
        elif op == "REMOVE_ITEM":
            new = [x for x in cur if x not in set(rest)]
        elif op == "REMOVE_AT":
            drop = {int(x) % max(len(cur), 1) for x in rest if x.lstrip("-").isdigit()}
            new = [x for k, x in enumerate(cur) if k not in drop]
        elif op == "REMOVE_DUPLICATES":
            new = list(dict.fromkeys(cur))
        elif op in ("REVERSE", "SORT"):
            new = cur[::-1] if op == "REVERSE" else sorted(cur)
        elif op == "FILTER" and len(rest) >= 3 and rest[1] == "REGEX":
            try:
                rx = re.compile(rest[2])
            except re.error:
                return
            new = [x for x in cur if bool(rx.search(x)) == (rest[0] == "INCLUDE")]
        elif op == "TRANSFORM" and rest:
            if "OUTPUT_VARIABLE" in rest[:-1]:
                k = rest.index("OUTPUT_VARIABLE")
                self.assign(rest[k + 1], ";".join(_transform(cur, rest[:k])), conds)
            else:
                new = _transform(cur, rest)
        elif op == "LENGTH" and rest:
            self.assign(rest[0], str(len(cur)), conds)
        elif op == "GET" and len(rest) >= 2:
            picked = [
                cur[int(x)]
                for x in rest[:-1]
                if x.lstrip("-").isdigit() and -len(cur) <= int(x) < len(cur)
            ]
            self.assign(rest[-1], ";".join(picked), conds)
        elif op == "FIND" and len(rest) >= 2:
            self.assign(
                rest[1], str(cur.index(rest[0]) if rest[0] in cur else -1), conds
            )
        elif op == "JOIN" and len(rest) >= 2:
            self.assign(rest[1], rest[0].join(cur), conds)
        if new is not None:
            self.assign(name, ";".join(new), conds)

    def _c_string(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if len(words) < 2:
            return
        op = words[0]
        if op in ("APPEND", "PREPEND"):
            name, text = words[1], "".join(words[2:])
            old = self.vars.get(name)
            old_value = old.value if old else ""
            self.assign(
                name, old_value + text if op == "APPEND" else text + old_value, conds
            )
        elif op == "CONCAT":
            self.assign(words[1], "".join(words[2:]), conds)
        elif op == "JOIN" and len(words) > 2:
            self.assign(words[2], words[1].join(words[3:]), conds)
        elif op == "REPLACE" and len(words) > 3:
            self.assign(words[3], "".join(words[4:]).replace(words[1], words[2]), conds)
        elif op == "REGEX" and len(words) > 4 and words[1] == "REPLACE":
            try:
                rx = re.compile(words[2])
            except re.error:
                return
            repl = re.sub(r"\\(\d)", r"\\g<\1>", words[3])
            self.assign(words[4], rx.sub(repl, "".join(words[5:])), conds)
        elif op in ("TOLOWER", "TOUPPER", "STRIP") and len(words) > 2:
            text = words[1]
            self.assign(
                words[2],
                (
                    text.lower()
                    if op == "TOLOWER"
                    else text.upper() if op == "TOUPPER" else text.strip()
                ),
                conds,
            )

    def _c_add_test(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if not words:
            return
        if words[0] == "NAME" and len(words) > 1:
            name, command = words[1], _after(words, "COMMAND")
        else:
            name, command = words[0], words[1:]
        self.entries.append(
            Entry(name, self.path, self.line, command, conditions=conds)
        )

    def _c_set_tests_properties(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if "PROPERTIES" not in words:
            return
        k = words.index("PROPERTIES")
        self.props.append((words[:k], _pairs(words[k + 1 :])))

    def _c_set_property(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if not words or words[0] != "TEST" or "PROPERTY" not in words:
            return
        k = words.index("PROPERTY")
        names = [w for w in words[1:k] if w not in ("APPEND", "APPEND_STRING")]
        if "DIRECTORY" in names:
            names = names[: names.index("DIRECTORY")]
        rest = words[k + 1 :]
        if rest:
            self.props.append((names, {rest[0]: ";".join(rest[1:])}))

    def _c_install(self, c: Command, conds: tuple) -> None:
        words = _expand(c.args, self.vars)
        if words[:1] not in (["DIRECTORY"], ["FILES"], ["PROGRAMS"]):
            return
        k = 1
        while k < len(words) and words[k] not in _INSTALL_WORDS:
            k += 1
        if words[0] != "DIRECTORY":
            named = () if "RENAME" in words[k:] else words[1:k]
            self.installs.append(
                Install(
                    self.path,
                    self.line,
                    (),
                    (),
                    (),
                    files=tuple(self._tree_path(f) for f in named),
                )
            )
            return
        dirs = tuple(self._tree_path(d) for d in words[1:k])
        picked: dict[bool, tuple[list, list]] = {True: ([], []), False: ([], [])}
        i = k
        while i < len(words):
            if words[i] in ("PATTERN", "REGEX") and i + 1 < len(words):
                j = i + 2
                while j < len(words) and words[j] not in ("PATTERN", "REGEX"):
                    j += 1
                globs, rxs = picked["EXCLUDE" in words[i + 2 : j]]
                (globs if words[i] == "PATTERN" else rxs).append(words[i + 1])
                i = j
            else:
                i += 1
        matching = "FILES_MATCHING" in words[k:]
        self.installs.append(
            Install(
                self.path,
                self.line,
                dirs,
                tuple(picked[True][0]),
                tuple(picked[True][1]),
                tuple(picked[False][0]) if matching else (),
                tuple(picked[False][1]) if matching else (),
            )
        )

    def _tree_path(self, d: str) -> str:
        """A folder or file an install() names, as a tree path: one under the current source folder (relative, or after
        ${CMAKE_CURRENT_SOURCE_DIR}), else as written."""
        folder = posixpath.dirname(self.path)
        m = _SOURCE_DIR.match(d)
        if m:
            d = d[m.end() :].lstrip("/")
        elif "${" in d or d.startswith("/"):
            return d.rstrip("/")
        return posixpath.normpath(posixpath.join(folder, d)) if d else folder


# list(TRANSFORM)'s actions and how many arguments each takes before its selector
_TRANSFORM_ARGS = {"APPEND": 1, "PREPEND": 1, "REPLACE": 2}


def _selected(items: list[str], selector: list[str]) -> set[int]:
    """The indices of ITEMS a list(TRANSFORM) selector picks: AT <index>..., FOR <start> <stop> [<step>], REGEX
    <regex>, or every item when there is none."""
    if not selector:
        return set(range(len(items)))
    word, args = selector[0], selector[1:]
    if word == "AT":
        return {
            int(x) % len(items)
            for x in args
            if items and x.lstrip("-").isdigit() and -len(items) <= int(x) < len(items)
        }
    if word == "FOR" and len(args) >= 2 and all(x.isdigit() for x in args[:3]):
        step = int(args[2]) if len(args) > 2 and int(args[2]) else 1
        return set(range(int(args[0]), min(int(args[1]), len(items) - 1) + 1, step))
    if word == "REGEX" and args:
        try:
            rx = re.compile(args[0])
        except re.error:
            return set()
        return {k for k, x in enumerate(items) if rx.search(x)}
    return set()


def _transform(items: list[str], rest: list[str]) -> list[str]:
    """list(TRANSFORM)'s result: REST is its action, the action's arguments and an optional selector."""
    action = rest[0]
    n = _TRANSFORM_ARGS.get(action, 0)
    args, picked = rest[1 : 1 + n], _selected(items, rest[1 + n :])
    if len(args) < n:
        return items
    if action == "REPLACE":
        try:
            rx = re.compile(args[0])
        except re.error:
            return items
        repl = re.sub(r"\\(\d)", r"\\g<\1>", args[1])
    one = {
        "APPEND": lambda x: x + args[0],
        "PREPEND": lambda x: args[0] + x,
        "TOLOWER": str.lower,
        "TOUPPER": str.upper,
        "STRIP": str.strip,
        "REPLACE": lambda x: rx.sub(repl, x),
    }.get(action)
    if one is None:
        return items
    return [one(x) if k in picked else x for k, x in enumerate(items)]


def _after(args: list[str], word: str) -> list[str]:
    """The arguments after WORD, up to the next add_test() keyword."""
    if word not in args:
        return []
    out = []
    for a in args[args.index(word) + 1 :]:
        if a in ("CONFIGURATIONS", "WORKING_DIRECTORY", "COMMAND_EXPAND_LISTS"):
            break
        out.append(a)
    return out


def _pairs(args: list[str]) -> dict[str, str]:
    return {args[k]: args[k + 1] for k in range(0, len(args) - 1, 2)}


def _origin(var: _Var):
    """For text a variable holds: offset -> (the line of the statement that wrote it, its conditions)."""

    def at(offset: int) -> tuple[int, tuple]:
        for start, end, line, conds in var.spans:
            if start <= offset < end:
                return line, conds
        last = var.spans[-1] if var.spans else (0, 0, 0, ())
        return last[2], last[3]

    return at


class Reading(NamedTuple):
    entries: list[Entry]
    foreign: dict[
        str, list[dict[str, str]]
    ]  # properties the file sets on tests it does not register
    installs: tuple[Install, ...] = ()  # its install() rules


def read(
    text: str,
    path: str,
    functions: dict[str, Definition] | None = None,
    forced: dict[str, bool] | None = None,
) -> Reading:
    """The tests one CMake file registers, and the properties it sets on others' tests. FUNCTIONS: the functions and
    macros other files define (`definitions`); FORCED: the undecided conditions one configuration decides (`scan`).
    """
    run = _Run(path, functions or {}, forced)
    run.run(_blocks(commands(text))[0])
    entries, props = list(run.entries), list(run.props)
    seen: set[str] = set()
    for var in list(run.vars.values()):
        if var.value in seen or not any(t in var.value for t in _TEXT_COMMANDS):
            continue
        seen.add(var.value)
        inner, at = _Run(path, {}), _origin(var)
        for c in commands(var.value):
            inner.line, conds = at(c.offset)
            handler = getattr(inner, "_c_" + c.name, None)
            if handler is not None:
                handler(c, conds)
        for e in inner.entries:
            e.generated = True
        entries += inner.entries
        props += inner.props
    # A text several variables hold (one appended into another) is one test: the copy that sits under the most
    # conditions is the one written where it is registered.
    unique: dict[tuple, Entry] = {}
    for e in entries:
        key = (e.name, tuple(e.command), True if e.generated else e.conditions)
        if key not in unique or len(e.conditions) > len(unique[key].conditions):
            unique[key] = e
    entries = list(unique.values())
    by_name: dict[str, list[Entry]] = {}
    for e in entries:
        by_name.setdefault(e.name, []).append(e)
    foreign: dict[str, list] = {}
    for names, p in props:
        for name in names:
            if name in by_name:
                for e in by_name[name]:
                    e.properties.update(p)
            else:
                foreign.setdefault(name, []).append(p)
    return Reading(entries, foreign, tuple(run.installs))


class Scan(NamedTuple):
    entries: list[Entry]
    installs: list[Install]


def scan(files: dict[str, str], forced: dict[str, bool] | None = None) -> Scan:
    """Every entry the files (path -> text) register, with the properties any of them sets on another's tests, and
    their install() rules; with FORCED (condition text -> whether it holds), as the configuration where those
    conditions hold or fail as it says would register them."""
    functions = definitions(files)
    readings = {
        path: read(text, path, functions, forced)
        for path, text in sorted(files.items())
    }
    entries = [e for r in readings.values() for e in r.entries]
    by_name: dict[str, list[Entry]] = {}
    for e in entries:
        by_name.setdefault(e.name, []).append(e)
    for r in readings.values():
        for name, sets in r.foreign.items():
            for e in by_name.get(name, []):
                for p in sets:
                    for k, v in p.items():
                        e.properties.setdefault(k, v)
    return Scan(entries, [i for r in readings.values() for i in r.installs])


def tree(files: dict[str, str]) -> list[Entry]:
    """Every entry the files (path -> text) register (scan's entries)."""
    return scan(files).entries
