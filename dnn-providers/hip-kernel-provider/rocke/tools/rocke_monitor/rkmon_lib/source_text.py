# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reading source text without running it, for the tree checks (rkmon_lib/tree_checks.py): which lines of a file are
prose (comments, docstrings, documents), where its functions start and end, its string literals, its brackets and
comments (`code_spans`), its lines as code (`code_lines`) and a bracket's comma-separated elements, and a JSON text's
leaves.

Every reader works on any language by its file name: Python, C and C++ (and CUDA/HIP sources), CMake, shell and YAML
read `#` comments; Markdown, reStructuredText and plain text are prose throughout. The readers are approximations
of the languages, made for findings a reviewer confirms: a function is what a definition line and its indentation
(Python) or its braces (C and C++: a head with a name, qualified or not, its parameters and an opening brace) span.
"""

from __future__ import annotations

import bisect
import json
import re

from .pr_lines import CXX

PY = (".py",)
HASH = (".py", ".cmake", ".sh", ".bash", ".yaml", ".yml", ".toml", ".cfg", ".ini")
PROSE = (".md", ".rst", ".txt")

STRING = re.compile(
    r"""(?<![\w])[rRbBuUfF]{0,2}("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')"""
)
DOC_PREFIX = re.compile(r"[rRuUbBfF]{0,2}")  # a string literal's prefix
PY_DEF = re.compile(r"^([ \t]*)(?:async[ \t]+)?(?:def|class)[ \t]+([A-Za-z_]\w*)")
CXX_HEAD = re.compile(
    r"^[ \t]*(?:template[ \t]*<[^;{}]*>[ \t\n]*)?(?:[\w:<>,*&~]+[ \t]+){0,6}[*&]*(?:[A-Za-z_]\w*::)*(~?[A-Za-z_]\w*)"
    r"[ \t]*\(((?:[^;{}()]|\([^;{}()]*\))*)\)[ \t\n\w:&<>,()=\-]*?\{",
    re.M,
)
NOT_FUNCTIONS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "else"}


def norm(text: str) -> str:
    """TEXT in lower case, letters and digits only, words joined by single spaces."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def literals(text: str) -> list[str]:
    """The contents of the string literals in TEXT, in order."""
    return [m.group(1)[1:-1] for m in STRING.finditer(text)]


def kind(path: str) -> str:
    """ "py", "cxx", "hash", "prose" or "" for PATH's file name."""
    name = path.rsplit("/", 1)[-1]
    if name.endswith(PY):
        return "py"
    if CXX.search(name):
        return "cxx"
    if name.endswith(HASH) or name == "CMakeLists.txt":
        return "hash"
    if name.endswith(PROSE):
        return "prose"
    return ""


def prose_lines(path: str, text: str) -> set[int]:
    """The 1-based numbers of TEXT's lines that are prose: comments, Python docstrings (`_py_prose`), every line of
    a document."""
    k = kind(path)
    lines = text.split("\n")
    if k == "prose":
        return set(range(1, len(lines) + 1))
    out: set[int] = set()
    if k == "py":
        out = _py_prose(lines)
    elif k == "cxx":
        block = False
        for i, line in enumerate(lines, 1):
            if block:
                out.add(i)
                block = "*/" not in line
            elif "/*" in STRING.sub("", line):
                out.add(i)
                block = "*/" not in line.split("/*", 1)[-1]
            elif _comment(line, "//"):
                out.add(i)
    elif k == "hash":
        out = {i for i, line in enumerate(lines, 1) if _comment(line, "#")}
    return out


def _py_prose(lines: list[str]) -> set[int]:
    """The lines of a Python text that hold a `#` comment or a docstring: a triple-quoted string that starts its line
    (a string prefix aside) at the module's start or after a line that ends with `:`. Other triple-quoted text, such
    as a test's made-up source, is code, its `#` lines too."""
    out: set[int] = set()
    quote, doc, last = None, False, ""
    for i, line in enumerate(lines, 1):
        j, outside, touched = 0, [], quote is not None and doc
        while True:
            if quote is None:
                found = [
                    x for x in (line.find('"""', j), line.find("'''", j)) if x != -1
                ]
                if not found:
                    outside.append(line[j:])
                    break
                k = min(found)
                outside.append(line[j:k])
                lead = "".join(outside).strip()
                doc = DOC_PREFIX.fullmatch(lead) is not None and (
                    not last or last.endswith(":")
                )
                quote, j, touched = line[k : k + 3], k + 3, touched or doc
            else:
                k = line.find(quote, j)
                if k == -1:
                    break
                quote, j = None, k + 3
        code = STRING.sub("", "".join(outside))
        if touched or "#" in code:
            out.add(i)
        code = code.split("#", 1)[0].strip()
        if code and not DOC_PREFIX.fullmatch(code):
            last = code
    return out


def _comment(line: str, mark: str) -> bool:
    """Whether LINE holds a comment that starts with MARK, alone or after code (outside its string literals)."""
    return mark in STRING.sub("", line)


Span = tuple[int, int]


def code_spans(path: str, text: str) -> tuple[list[Span], list[Span], list[Span]]:
    """TEXT read for its brackets, string literals and comments, by the language of PATH's file name (`kind`): (each
    (), [] and {} pair as the indexes of its opening and its closing bracket; each string literal and each comment as
    its first index and the index past its end). A comment is `#` to the line's end in Python, and in the other `#`
    languages a `#` that starts a word; `//` to the line's end and `/* */` in C and C++. A Python string may be
    triple-quoted; another ends at its line's end at the latest. A bracket that never closes closes at the text's end;
    one that closes none is left out."""
    k = kind(path)
    pairs: list[Span] = []
    strings: list[Span] = []
    comments: list[Span] = []
    stack: list[int] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if (
            (c == "#" and k == "py")
            or (c == "#" and k == "hash" and (i == 0 or text[i - 1] in " \t\n"))
            or (k == "cxx" and text.startswith("//", i))
        ):
            end = text.find("\n", i)
            end = n if end == -1 else end
            comments.append((i, end))
            i = end
            continue
        if k == "cxx" and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end == -1 else end + 2
            comments.append((i, end))
            i = end
            continue
        if c in "\"'":
            if k == "py" and text.startswith(c * 3, i):
                end = text.find(c * 3, i + 3)
                end = n if end == -1 else end + 3
            else:
                end = i + 1
                while end < n and text[end] not in (c, "\n"):
                    end += 2 if text[end] == "\\" else 1
                end = end + 1 if end < n and text[end] == c else min(end, n)
            strings.append((i, end))
            i = end
            continue
        if c in "([{":
            stack.append(i)
        elif c in ")]}" and stack:
            pairs.append((stack.pop(), i))
        i += 1
    pairs += [(s, n) for s in stack]
    return sorted(pairs), strings, comments


def code_lines(path: str, text: str) -> list[str]:
    """TEXT's lines as code: each comment left out (`code_spans`), and a prose line that holds no comment (a
    docstring's, a document's: `prose_lines`) blank."""
    _pairs, _strings, comments = code_spans(path, text)
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    parts, j, commented = [], 0, set()
    for a, b in comments:
        parts += [text[j:a], "\n" * text.count("\n", a, b)]
        j = b
        first = bisect.bisect_right(starts, a)
        commented.update(range(first, bisect.bisect_right(starts, max(a, b - 1)) + 1))
    parts.append(text[j:])
    prose = prose_lines(path, text)
    return [
        "" if i in prose and i not in commented else line
        for i, line in enumerate("".join(parts).split("\n"), 1)
    ]


def elements(text: str, start: int, end: int) -> list[Span]:
    """The comma-separated elements of TEXT[start:end] (a bracket's contents), as (first index, index past the end)
    each, blanks left out: a comma inside a string literal (triple-quoted too) or a nested bracket does not separate.
    """
    out, depth, first = [], 0, start
    i = start
    while i < end:
        c = text[i]
        if c in "\"'":
            if text.startswith(c * 3, i):
                j = text.find(c * 3, i + 3, end)
                i = end if j == -1 else j + 3
                continue
            i += 1
            while i < end and text[i] not in (c, "\n"):
                i += 2 if text[i] == "\\" else 1
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            out.append((first, i))
            first = i + 1
        i += 1
    out.append((first, end))
    return [(a, b) for a, b in out if text[a:b].strip()]


def _cxx_close(text: str, start: int) -> int:
    """The index just past the brace that closes the one at START (string literals and comments skipped); len(TEXT)
    when it never closes."""
    depth, i, n = 0, start, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j == -1 else j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j == -1 else j + 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def functions(path: str, text: str) -> list[tuple[str, int, int]]:
    """(name, first line, last line), 1-based, of each function (and Python class) TEXT defines; nested ones too."""
    k = kind(path)
    out = []
    if k == "py":
        lines = text.split("\n")
        for i, line in enumerate(lines, 1):
            m = PY_DEF.match(line)
            if not m:
                continue
            indent, last = len(m.group(1).expandtabs()), i
            for j in range(i, len(lines)):
                s = lines[j]
                if s.strip():
                    if len(s) - len(s.lstrip()) <= indent and not s.lstrip().startswith(
                        (")", "]")
                    ):
                        break
                    last = j + 1
            out.append((m.group(2), i, last))
    elif k == "cxx":
        for m in CXX_HEAD.finditer(text):
            if m.group(1) in NOT_FUNCTIONS:
                continue
            first = text.count("\n", 0, m.start()) + 1
            end = _cxx_close(text, m.end() - 1)
            out.append((m.group(1), first, text.count("\n", 0, end) + 1))
    return out


def _leaves(value, prefix: str = ""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _leaves(v, f"{prefix}/{i}" if prefix else str(i))
    else:
        yield prefix, value


def leaves(text: str | None) -> dict:
    """A JSON text's leaves: the path of keys (and list indexes) joined by "/" -> the value; {} for no JSON."""
    try:
        return dict(_leaves(json.loads(text))) if text else {}
    except ValueError:
        return {}
