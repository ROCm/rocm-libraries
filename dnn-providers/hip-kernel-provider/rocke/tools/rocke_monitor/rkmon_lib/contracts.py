# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Command-line contracts (tree check `contracts`, rkmon_lib/tree_checks.py): what a program's command line accepts,
against what its callers pass. Two forms, each a rule for any repository:

- an option the program does not accept (a flag): a call the PR adds or changes passes an option that its program
  does not accept, or a call anywhere passes an option its program accepted before the PR and does not now; argparse
  refuses such a call ("unrecognized arguments"). An option the file's calls of the program passed before the PR, to
  a program that did not accept it then either, is a lead;
- a new opt-out switch that a stripped-down caller does not pass (a lead): the PR adds an opt-out switch (`--no-*`,
  `--skip-*`, `--without-*`, `--disable-*`) to a program, and a call passes OPT_OUTS or more of the program's other
  opt-out switches but not the new one: a caller that turns the program's stages off one by one now runs the new one.

A program (`program`) is a Python file under the project roots that builds an argparse command line. It accepts each
option it defines (with its `--no-` twin for a BooleanOptionalAction), each option name its code holds as a string
literal of its own (one it may read itself), a prefix of a long option (argparse's abbreviations, unless it sets
allow_abbrev=False), --help, and anything after an option that takes the rest of the line (REMAINDER). A program
whose text does not hold every option it accepts (an option name built at run time, a parent parser, its parser
handed to a function it does not define, `parse_known_args`, other prefix characters) accepts any option.
A call (`calls`) is a command in a Python, shell, YAML or CMake file under the project roots that runs a program's
file, given by its path or, in Python, by a name a line assigns the path to (anywhere when the module assigns it, else
in its function), with the long options (`--name`, a `--name=value`'s name) it passes after the path, up to a lone
`--`: in a command line (shell, YAML, a Python string with blanks), the rest of the command (its continued lines, up to
`&&`, `||`, `;`, `|`, `)`, a backtick, a comment); in CMake, the rest of the command's arguments up to its next
COMMAND; in a Python list or call, the elements after the program's (a path join such as `ROOT / "tools" / "run.py"`
or `os.path.join(...)` is part of the program's element). A path that is another command's argument is no call: a
Python file before it in its command, a long option right before it or glued to it (`--x=path`), or `-m` (a module
runs). Nor is a comment or a docstring that names the file, a command line in a string of a test (sample text for the
code it tests: a test runs a program through a list or a call's elements), a call in a test function that expects a
refusal (SystemExit, "unrecognized arguments"), or a call in the program's own file.
A call runs (`resolve`) the programs whose path ends with the path the call gives (`tests/run.py`; one relative to
the caller's folder first; none when the call gives a folder no program's path ends with), any program of its file
name when it gives the name alone; of several, those nearest the caller (the longest shared folder). A call that may
run several accepts what any of them accepts.
The texts are the head's, against the merge base's for what the PR changes. Data (tree_checks.*): project_roots.
"""

from __future__ import annotations

import bisect
import posixpath
import re
from typing import NamedTuple

from .hybrid.common import is_test_path
from .prtree import project_roots
from .source_text import code_spans, elements, functions, literals, prose_lines

OPT_OUTS = 2  # a stripped-down caller passes this many of the program's other opt-out switches, at least
OPT_OUT = re.compile(r"^--(?:no|skip|without|disable)[-_][A-Za-z]")
OPTION = re.compile(r"--[A-Za-z][\w-]*")
LONG = re.compile(r"(?<![\w-])(--[A-Za-z][\w-]*)")
LONE = re.compile(r"(?<!\S)--(?!\S)")  # the end of a command line's options
PROGRAM_FILE = re.compile(r"(?<![\w-])([\w-]+\.py)(?![\w-])")
LITERAL = re.compile(r"""[rRuUfF]{0,2}("[^"\n]*"|'[^'\n]*')""")
# A path's variable parts: shell variables, placeholders, f-string fields and %-formats.
VARIABLE = re.compile(
    r"\$\{[^}]*\}/?|\$\w+/?|<[^>]*>/?|\{[^{}]*\}/?|%(?:\(\w+\))?[sd]/?"
)
WORD_START = " \t\n\"'=(,["  # the characters a path's word starts after
WORD_END = " \t\n\"'),]"
COMMAND_START = re.compile(r"&&|\|\||;|\||\$\(|\(|`")
COMMAND_END = re.compile(r"&&|\|\||;|\||\)|`|(?:^|\s)#")
# The functions whose call is part of the program's element: they build its path.
PATH_CALLS = {
    "Path",
    "PosixPath",
    "PurePath",
    "abspath",
    "expanduser",
    "fspath",
    "join",
    "joinpath",
    "normpath",
    "realpath",
    "resolve",
    "str",
}
ASSIGNED = re.compile(r"^([ \t]*)([A-Za-z_]\w*)[ \t]*(?::[^=\n]*)?=(?!=)")
PARSER = re.compile(
    r"^[ \t]*(\w+)[ \t]*=[ \t]*[\w.]*\b(?:ArgumentParser|add_parser|add_argument_group|"
    r"add_mutually_exclusive_group|add_subparsers)\(",
    re.M,
)
DEF = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)", re.M)
FLAT_CALL = re.compile(r"([\w.]+)\(([^()]*)\)")
# The functions a parser may be handed to without gaining options.
PARSER_SAFE = {
    "format_help",
    "format_usage",
    "getattr",
    "hasattr",
    "id",
    "isinstance",
    "len",
    "parse_args",
    "parse_intermixed_args",
    "print",
    "print_help",
    "print_usage",
    "repr",
    "setattr",
    "str",
    "type",
    "vars",
}
OPEN_ENDED = ("parse_known_args", "parents=", "prefix_chars")
REFUSED = re.compile(r"SystemExit|unrecognized arguments")


class Program(NamedTuple):
    path: str
    options: frozenset  # the option strings it defines
    mentioned: (
        frozenset  # the option names its code holds as string literals of their own
    )
    known: bool  # its text holds every option it accepts
    abbrev: bool  # it accepts a prefix of a long option
    rest: frozenset  # its options that take the rest of the line


class Call(NamedTuple):
    path: str
    line: int  # where it names the program (1-based)
    lines: frozenset  # the lines it spans
    name: str  # the program's file name
    hint: str  # the program's path, as far as the call gives it
    options: tuple  # (option, line) of each long option it passes, in order


def caller(path: str) -> str:
    """ "py", "shell" (shell scripts, and YAML, whose commands are shell's), "cmake", or "" when PATH calls nothing."""
    name = posixpath.basename(path)
    if name.endswith(".py"):
        return "py"
    if name.endswith((".sh", ".bash", ".yml", ".yaml")):
        return "shell"
    if name.endswith(".cmake") or name == "CMakeLists.txt":
        return "cmake"
    return ""


def _under(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r + "/") for r in roots)


def program(path: str, text: str | None) -> Program | None:
    """PATH's argparse command line, read from its TEXT (`Program`); None when it builds none."""
    if not text or not path.endswith(".py") or "ArgumentParser(" not in text:
        return None
    pairs, _strings, comments = code_spans(path, text)
    close = dict(pairs)
    options: set[str] = set()
    rest: set[str] = set()
    known = True
    for m in re.finditer(r"\badd_argument\(", text):
        start = m.end() - 1
        if start not in close:  # in a string or a comment
            continue
        call = text[start : close[start]]
        names = []
        for a, b in elements(text, start + 1, close[start]):
            lit = re.fullmatch(r"""\s*[rRuU]?("|')(.*)\1\s*""", text[a:b], re.S)
            if not lit:
                break
            names.append(lit.group(2))
        if not names:
            known = False  # a name built at run time
            continue
        opts = {x for x in names if x.startswith("-")}
        if "BooleanOptionalAction" in call:
            opts |= {"--no-" + x[2:] for x in opts if x[:2] == "--"}
        options |= opts
        if re.search(r"""REMAINDER|nargs\s*=\s*["']\.\.\.["']""", call):
            rest |= opts
    if any(x in text for x in OPEN_ENDED) or _handed_off(text):
        known = False
    code = "".join(
        text[a:b]
        for a, b in zip(
            [0] + [end for _start, end in comments],
            [start for start, _end in comments] + [len(text)],
        )
    )
    mentioned = {x for x in literals(code) if OPTION.fullmatch(x)} - options
    abbrev = "allow_abbrev=False" not in text
    return Program(
        path, frozenset(options), frozenset(mentioned), known, abbrev, frozenset(rest)
    )


def _handed_off(text: str) -> bool:
    """Whether TEXT hands one of its parsers to a function it does not define, which may add options."""
    parsers = set(PARSER.findall(text))
    mine = set(DEF.findall(text)) | PARSER_SAFE
    for m in FLAT_CALL.finditer(text):
        if m.group(1).rsplit(".", 1)[-1] in mine:
            continue
        if any(re.search(rf"(?<![\w.]){p}(?![\w.(])", m.group(2)) for p in parsers):
            return True
    return False


def accepts(programs: list[Program], option: str) -> bool:
    """Whether a call that may run any of PROGRAMS may pass OPTION (a long option's name)."""
    if option == "--help":
        return True
    for p in programs:
        if not p.known or option in p.options or option in p.mentioned:
            return True
        if p.abbrev and any(o.startswith(option) for o in p.options if o[:2] == "--"):
            return True
    return False


def unaccepted(call: Call, programs: list[Program]) -> list[tuple[str, int]]:
    """The (option, line) of each option CALL passes that none of PROGRAMS accepts, up to one that takes the rest."""
    out = []
    for o, at in call.options:
        if not accepts(programs, o):
            out.append((o, at))
        if any(o in p.rest for p in programs):
            break
    return out


def _holder(pos: int, spans: list[tuple[int, int]]) -> tuple[int, int] | None:
    """The span of SPANS (sorted, none inside another) that holds POS."""
    k = bisect.bisect_right(spans, (pos, float("inf"))) - 1
    return spans[k] if k >= 0 and spans[k][0] <= pos < spans[k][1] else None


def _word(text: str, pos: int, end: int) -> tuple[int, str]:
    """The start of the word of TEXT around POS..END (between blanks, quotes and brackets), and the word as the path a
    call gives, its variable parts (VARIABLE) left out."""
    a = pos
    while a > 0 and text[a - 1] not in WORD_START:
        a -= 1
    b = end
    while b < len(text) and text[b] not in WORD_END:
        b += 1
    return a, VARIABLE.sub("", text[a:b])


def _options(text: str, offset: int, line_of) -> tuple[list[tuple[str, int]], bool]:
    """The (option, line) of each long option in TEXT (at OFFSET of its file), up to a lone `--`; and whether one ended
    them."""
    lone = LONE.search(text)
    part = text[: lone.start()] if lone else text
    return [
        (m.group(1), line_of(offset + m.start())) for m in LONG.finditer(part)
    ], bool(lone)


def _command_before(text: str, lo: int, a: int) -> list[str]:
    """The words of the command line in TEXT[lo:a] before a program's word at A: from the command's start (its
    continued lines joined, after the last `&&`, `||`, `;`, `|`, `(` or backtick)."""
    s = text.rfind("\n", lo, a) + 1 or lo
    s = max(s, lo)
    while s > lo:
        p = max(text.rfind("\n", lo, s - 1) + 1, lo)
        if not text[p : s - 1].rstrip().endswith("\\"):
            break
        s = p
    before = text[s:a]
    cuts = list(COMMAND_START.finditer(before))
    if cuts:
        before = before[cuts[-1].end() :]
    return before.replace("\\\n", " ").split()


def _command_after(text: str, end: int, hi: int) -> str:
    """The rest of the command line in TEXT[end:hi] after a program's word: its continued lines, up to `&&`, `||`, `;`,
    `|`, `)`, a backtick or a comment."""
    lines, i = [], end
    while i < hi:
        j = text.find("\n", i, hi)
        j = hi if j == -1 else j
        seg = text[i:j]
        cut = COMMAND_END.search(seg)
        if cut:
            lines.append(seg[: cut.start()])
            break
        lines.append(seg)
        if not seg.rstrip().endswith("\\"):
            break
        i = j + 1
    return "\n".join(lines)


def _argument(words: list[str]) -> bool:
    """Whether the WORDS of a command before a program's path make the path another command's argument: a Python file
    among them, a long option right before it (or glued to it, `--x=`), or `-m` (a module runs).
    """
    return bool(words) and (
        words[-1].startswith("--") or any(w.endswith(".py") or w == "-m" for w in words)
    )


class _Source:
    """One caller's text, read for its calls (`calls`)."""

    def __init__(self, path: str, text: str):
        self.path, self.text, self.how = path, text, caller(path)
        self.pairs, strings, self.comments = code_spans(path, text)
        self.strings = sorted(strings)
        self.starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
        py = self.how == "py"
        prose = prose_lines(path, text) if py else set()
        self.docs = [
            s
            for s in self.strings
            if text.startswith(('"""', "'''"), s[0]) and self.line(s[0]) in prose
        ]
        self.defs = [
            (a, b)
            for _n, a, b in (functions(path, text) if py else [])
            if re.match(r"[ \t]*(?:async[ \t]+)?def\b", self.line_text(a - 1))
        ]
        self.refused = (
            [(a, b) for a, b in self.defs if REFUSED.search(self._lines(a, b))]
            if is_test_path(path)
            else []
        )

    def line(self, pos: int) -> int:
        """The 1-based number of the line that holds POS."""
        return bisect.bisect_right(self.starts, pos)

    def line_text(self, i: int) -> str:
        """The text of the line at 0-based I."""
        a = self.starts[i]
        b = self.starts[i + 1] - 1 if i + 1 < len(self.starts) else len(self.text)
        return self.text[a:b]

    def _lines(self, first: int, last: int) -> str:
        return "\n".join(
            self.line_text(i) for i in range(first - 1, min(last, len(self.starts)))
        )

    def calls(self, names: set[str]) -> list[Call]:
        found = (
            []
        )  # (position, file name, end of the name, the path the call gives or None)
        for name in sorted(names):
            if name not in self.text:
                continue
            rx = re.compile(rf"(?<![\w.-]){re.escape(name)}(?![\w-])")
            for m in rx.finditer(self.text):
                found.append((m.start(), name, m.end(), None))
                if self.how == "py":
                    found += self._assigned(m.start(), name)
        out, seen = [], set()
        for pos, name, end, hint in sorted(found, key=lambda f: f[:3]):
            if (pos, name) in seen:
                continue
            seen.add((pos, name))
            if _holder(pos, self.comments) or _holder(pos, self.docs):
                continue
            if any(a <= self.line(pos) <= b for a, b in self.refused):
                continue
            c = self._call(pos, name, end, hint)
            if c:
                out.append(c)
        return out

    def _assigned(self, pos: int, name: str) -> list[tuple]:
        """The uses of the name that POS's line assigns the program's path to (no list or call around it), as calls
        (`calls`' tuples): in the function that assigns it, or anywhere when the module does.
        """
        i = self.line(pos) - 1
        a = ASSIGNED.match(self.line_text(i))
        if not a or self._holders(pos):
            return []
        var, hint = a.group(2), self._py_hint(pos)
        first, last = 1, len(self.starts)
        if a.group(1):
            inside = [(x, y) for x, y in self.defs if x <= i + 1 <= y]
            if not inside:
                return []
            first, last = max(inside)
        rx = re.compile(
            rf"(?<![\w.]){re.escape(var)}(?![\w(])(?![ \t]*(?::[^=\n]*)?=(?!=))"
        )
        return [
            (m.start(), name, m.end(), hint)
            for m in rx.finditer(self.text)
            if first <= self.line(m.start()) <= last
        ]

    def _call(self, pos: int, name: str, end: int, hint: str | None) -> Call | None:
        """The call that names the program at POS..END; None when the name is another command's argument."""
        if self.how == "py":
            return self._py_call(pos, name, end, hint)
        a, word = _word(self.text, pos, end)
        if self.how == "cmake":
            held = [
                p for p in self.pairs if p[0] < pos < p[1] and self.text[p[0]] == "("
            ]
            lo, hi = (held[-1][0] + 1, held[-1][1]) if held else (0, len(self.text))
            before = re.split(r"\bCOMMAND\b", self.text[lo:a])[-1].split()
            part = re.split(r"\bCOMMAND\b", self.text[end:hi])[0]
        else:
            before = _command_before(self.text, 0, a)
            part = _command_after(self.text, end, len(self.text))
        if _argument(before):
            return None
        opts, _lone = _options(part, end, self.line)
        return Call(
            self.path,
            self.line(pos),
            frozenset(range(self.line(pos), self.line(end + len(part)) + 1)),
            name,
            hint or word,
            tuple(opts),
        )

    def _holders(self, pos: int) -> list[tuple[int, list[tuple[int, int]]]]:
        """The lists and calls around POS that hold more than one element, path joins aside (PATH_CALLS), innermost
        first: (the index of the closing bracket, its elements)."""
        out = []
        for a, b in sorted((p for p in self.pairs if p[0] < pos < p[1]), reverse=True):
            if self.text[a] == "(":
                m = re.search(r"([\w.]+)\s*$", self.text[max(0, a - 80) : a])
                if m and m.group(1).rsplit(".", 1)[-1] in PATH_CALLS:
                    continue
            els = elements(self.text, a + 1, b)
            if len(els) > 1:
                out.append((b, els))
        return out

    def _py_hint(self, pos: int) -> str:
        """The path a Python expression gives at POS: the string literals of the element that holds it (`_holders`;
        its line when none does), their variable parts left out, joined by `/`; a literal with blanks cut to its
        word."""
        held = self._holders(pos)
        if held:
            a, b = next(((x, y) for x, y in held[0][1] if x <= pos < y), (pos, pos))
        else:
            i = self.line(pos) - 1
            a = self.starts[i]
            b = a + len(self.line_text(i))
        parts = []
        for m in LITERAL.finditer(self.text[a:b]):
            lit = m.group(1)[1:-1]
            if a + m.start(1) <= pos < a + m.end(1) and re.search(r"\s", lit):
                lit = _word(self.text, pos, pos + 1)[1]
            parts.append(VARIABLE.sub("", lit).strip("/"))
        return "/".join(p for p in parts if p)

    def _py_call(self, pos: int, name: str, end: int, hint: str | None) -> Call | None:
        held = _holder(pos, self.strings)
        hint = self._py_hint(pos) if hint is None else hint
        if held and re.search(r"\s", self.text[held[0] + 1 : held[1] - 1]):
            # A command line in a string: the words around the name in it; in a test, sample text.
            if is_test_path(self.path):
                return None
            a, _w = _word(self.text, pos, end)
            if _argument(_command_before(self.text, held[0] + 1, a)):
                return None
            part = _command_after(self.text, end, held[1] - 1)
            opts, _lone = _options(part, end, self.line)
            lines = range(self.line(pos), self.line(end + len(part)) + 1)
            return Call(
                self.path, self.line(pos), frozenset(lines), name, hint, tuple(opts)
            )
        opts: list[tuple[str, int]] = []
        last = self.line(end)
        holders = self._holders(pos)
        if (
            holders
        ):  # the elements after the program's in the list or call that holds it
            close, els = holders[0]
            words = [
                (m.group(1)[1:-1] if m else "?")
                for m in (
                    LITERAL.fullmatch(self.text[x:y].strip())
                    for x, y in els
                    if y <= pos
                )
            ]
            if _argument(words):
                return None
            lone = False
            for x, y in (e for e in els if e[0] > pos):
                if lone or re.fullmatch(r"""\s*("|')--\1\s*""", self.text[x:y]):
                    break
                for m in LITERAL.finditer(self.text[x:y]):
                    more, lone = _options(
                        m.group(1)[1:-1], x + m.start(1) + 1, self.line
                    )
                    opts += more
                    if lone:
                        break
            last = self.line(close)
        return Call(
            self.path,
            self.line(pos),
            frozenset(range(self.line(pos), last + 1)),
            name,
            hint,
            tuple(opts),
        )


def calls(path: str, text: str, names: set[str]) -> list[Call]:
    """Each call in PATH's TEXT of a program whose file name is one of NAMES (`Call`); [] when PATH calls nothing."""
    if not caller(path) or not text or not any(n in text for n in names):
        return []
    return _Source(path, text).calls(names)


def resolve(call: Call, paths: list[str]) -> list[str]:
    """Those of PATHS (the programs of the call's file name) the call may run."""
    hint = call.hint
    if hint.startswith(("./", "../")):
        near = posixpath.normpath(posixpath.join(posixpath.dirname(call.path), hint))
        if near in paths:
            return [near]
        hint = re.sub(r"^(?:\.\.?/)+", "", hint)
    if "/" in hint:
        pool = [p for p in paths if p == hint or p.endswith("/" + hint)]
    else:
        pool = list(paths)
    here = posixpath.dirname(call.path).split("/")

    def shared(p: str) -> int:
        there, k = posixpath.dirname(p).split("/"), 0
        while k < min(len(here), len(there)) and here[k] == there[k]:
            k += 1
        return k

    best = max((shared(p) for p in pool), default=0)
    return [p for p in pool if shared(p) == best]


class _Programs:
    """The programs of one PR's trees, each read once."""

    def __init__(self, trees):
        self.trees = trees
        self._read: dict[tuple[str, str], Program | None] = {}

    def get(self, rev: str, path: str | None) -> Program | None:
        if not path:
            return None
        if (rev, path) not in self._read:
            self._read[(rev, path)] = program(path, self.trees.text(rev, path))
        return self._read[(rev, path)]

    def all(self, rev: str, paths: list[str]) -> list[Program]:
        self.trees.texts(rev, [p for p in paths if (rev, p) not in self._read])
        return [x for x in (self.get(rev, p) for p in paths) if x]


def _what(programs: list[Program], name: str) -> str:
    if len(programs) == 1:
        return programs[0].path
    return f"each of the {len(programs)} programs named {name}"


def _passed(path: str | None, text: str | None, names: set[str]) -> dict[str, set]:
    """A program's file name -> the options PATH's calls of it pass in TEXT."""
    out: dict[str, set] = {}
    for call in calls(path or "", text or "", names):
        out.setdefault(call.name, set()).update(o for o, _at in call.options)
    return out


def check(trees, values: dict) -> list[dict]:
    """The command-line contract items of one PR (the module's docstring)."""
    roots = project_roots(trees.K, values)
    head, mb = trees.head, trees.mb
    named: dict[str, list[str]] = (
        {}
    )  # a Python file name -> the paths of the files of that name under the roots
    for root in roots:
        for p in trees.files(head, root):
            if p.endswith(".py"):
                named.setdefault(posixpath.basename(p), []).append(p)
    progs = _Programs(trees)
    items: dict[tuple, dict] = {}

    def add(call: Call, option: str, what: str, lead: bool = False) -> None:
        key = (call.path, call.line, option)
        if key not in items or (items[key].get("lead") and not lead):
            items[key] = {"at": f"{call.path}:{call.line}", "what": what}
            if lead:
                items[key]["lead"] = True

    def dropped(call: Call, option: str, what: str) -> None:
        add(
            call,
            option,
            f"passes `{option}` to {what}, which accepted it before the PR and does not now",
        )

    # The calls the PR adds or changes (the texts read at once: a PR may change thousands of files).
    known = set(named)
    callers = [
        p
        for p, d in trees.diff.items()
        if d["lines"] and caller(p) and _under(p, roots)
    ]
    for path, text in sorted(trees.texts(head, callers).items()):
        d = trees.diff[path]
        added = {at for at, _line in d["lines"]}
        text = text or ""
        names = set(PROGRAM_FILE.findall(text)) & known
        before = (
            None  # the options the file's calls passed before the PR, read when needed
        )
        for call in calls(path, text, names):
            if not added & call.lines:
                continue
            cands = [p for p in resolve(call, named[call.name]) if p != path]
            now = progs.all(head, cands)
            bad = unaccepted(call, now) if now else []
            if not bad:
                continue
            what = _what(now, call.name)
            if before is None:
                old = d.get("old")
                before = _passed(old, trees.text(mb, old) if old else None, names)
            for o, _at in bad:
                if accepts(progs.all(mb, cands), o):
                    dropped(call, o, what)
                elif o in before.get(call.name, ()):
                    add(
                        call,
                        o,
                        f"passes `{o}` to {what}, which does not define it, as before the PR",
                        lead=True,
                    )
                else:
                    add(call, o, f"passes `{o}` to {what}, which does not define it")
    # The programs the PR changes: the options they stop accepting, the opt-out switches they add.
    changed = [
        c
        for c in trees.changes
        if c["status"] in ("M", "R")
        and c["new"].endswith(".py")
        and _under(c["new"], roots)
    ]
    trees.texts(head, [c["new"] for c in changed])
    trees.texts(mb, [c["old"] for c in changed])
    for c in changed:
        new, old = c["new"], c["old"]
        now, was = progs.get(head, new), progs.get(mb, old)
        if not now or not was:
            continue
        stops = (not was.known and now.known) or any(
            o[:2] == "--" and not accepts([now], o) for o in was.options
        )
        outs = {o for o in now.options - was.options if OPT_OUT.match(o)}
        others = {o for o in was.options & now.options if OPT_OUT.match(o)}
        if not stops and not (outs and len(others) >= OPT_OUTS):
            continue
        name = posixpath.basename(new)
        hits = [p for p in trees.grep(head, {name}, roots) if caller(p) and p != new]
        for path, text in sorted(trees.texts(head, hits).items()):
            for call in calls(path, text or "", {name}):
                cands = resolve(call, named.get(name, []))
                if new not in cands:
                    continue
                nows = progs.all(head, cands)
                for o, _at in unaccepted(call, nows) if stops else []:
                    if accepts([was], o):
                        dropped(call, o, _what(nows, name))
                passed = {o for o, _at in call.options}
                if outs and len(others & passed) >= OPT_OUTS and not outs & passed:
                    add(
                        call,
                        " ".join(sorted(outs)),
                        "passes the opt-out switches "
                        + ", ".join(f"`{o}`" for o in sorted(others & passed))
                        + f" of {new} but not the "
                        + ", ".join(f"`{o}`" for o in sorted(outs))
                        + " the PR adds: what that turns off now runs in this call",
                        lead=True,
                    )
    return [items[k] for k in sorted(items)]
