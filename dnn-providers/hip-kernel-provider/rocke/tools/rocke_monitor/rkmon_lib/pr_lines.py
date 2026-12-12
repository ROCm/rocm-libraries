# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A PR's lines as the diff-based checks read them (rkmon_lib/peer_checks.py and the check families it registers):
its added and removed lines by file, its files' texts at a commit, and what kind of line or file each is. Git reads
only.

- `pr_diff(repo, mb, head)`: path -> {"new", "lines": [(line at head, added line)]}, with "old" (the path at the merge
  base) and "removed": [(line at the merge base, removed line)] when asked; `parse_diff` reads git's -U0 output, and
  `patch_hunks` reads it hunk by hunk (where each starts on either side, what it removes and adds).
- `file_texts(repo, rev, paths)`: each path's text at a commit, in one read.
- `parse_py(src)`: a Python source's tree (None when it does not parse); `py_functions(tree)`: its functions and its
  classes' methods; `def_span(fn)`: a function's lines, its decorators included.
- The kinds: TEST (a test file), PY_TEST (a Python test file), DOC (a document), DATA (a data file), CXX (C/C++, by
  the extensions CXX_EXT), CMAKE_FILE (a CMake file), CXX_INCLUDE (a C/C++ include line), CODE (a source file,
  CMake and shell included), and IDENT, a name in code; `is_comment`,
  `comment_part`, `code_part`, `docstring_lines`, `string_lines` and `code_lines` tell a line's comment, string text
  and code apart; `blank_strings` blanks a line's string literals and `blank_cxx` a C/C++ source's comments and
  literals; `py_imports` reads the import statements in a line's code; `Offsets` turns a text's offsets into lines
  and back.
- `changed(diff, pred)`: the paths a PR adds lines to; `item(path, K, line, what)`: one item of a check's section,
  {"at": "<path>:<line>", "what"}; `more(n)`: the other lines an item stands for, said after it.
- `pr_meta(text)`: the title and the description of the PR's staged metadata (pr/meta.md).
"""
from __future__ import annotations

import ast
import bisect
import re
import typing

from . import gitops

TEST = re.compile(
    r"(^|/)(tests?|testing|benchmarks?)/|(^|/)test_[^/]*$|_test\.[a-z]+$|(^|/)conftest\.py$"
)
PY_TEST = re.compile(r"(^|/)tests?/|(^|/)test_[^/]*\.py$|(^|/)conftest\.py$")
# A document: Markdown, reST or text, or a file in a folder whose name ends in doc or docs.
DOC = re.compile(r"\.(md|rst|txt)$|(^|/)[\w.-]*docs?/")
DATA = re.compile(
    r"\.(json|jsonl|csv|tsv|manifest|lock|ll|s|svg|ipynb|patch|diff)$", re.I
)
# The file name extensions of C and C++ sources and headers, CUDA's and HIP's included.
CXX_EXT = (
    "c",
    "cc",
    "cpp",
    "cxx",
    "h",
    "hh",
    "hpp",
    "hxx",
    "inc",
    "inl",
    "cu",
    "cuh",
    "hip",
)
CXX = re.compile(rf"\.({'|'.join(CXX_EXT)})$")
CMAKE_FILE = re.compile(r"(?:^|/)CMakeLists\.txt$|\.cmake$")
CXX_INCLUDE = re.compile(
    r"^\s*#\s*include\s*[\"<]([^\">]+)[\">]"
)  # a C++ include line: its path
CODE = re.compile(rf"\.(py|{'|'.join(CXX_EXT)}|cmake|sh)$|(^|/)CMakeLists\.txt$")
STRING = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')
IDENT = re.compile(r"[A-Za-z_]\w*")  # a name in code


def pr_diff(
    repo: str, mb: str, head: str, timeout: int = 600, removed: bool = False
) -> dict[str, dict]:
    """path -> {"new": the PR adds the file, "lines": [(line number at head, added line)]}: merge base to head, git's
    rename detection on (a moved file's lines are not added lines). `removed`: each file also has "old" (its path at the
    merge base, None when added) and "removed": [(line number at the merge base, removed line)].
    """
    text = gitops.git(
        repo,
        "-c",
        "core.quotepath=false",
        "-c",
        "diff.renameLimit=20000",
        "diff",
        "-U0",
        "--no-color",
        "-M",
        "--no-ext-diff",
        mb,
        head,
        timeout=timeout,
    )
    return parse_diff(text, removed)


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,\d+)? @@")


class Hunk(typing.NamedTuple):
    old: int  # the line number of its first removed line; when it removes none, the line after which it adds
    new: int  # the line number of its first added line after the change
    removed: list  # the texts of the lines it removes
    added: list  # the texts of the lines it adds


def patch_hunks(text: str) -> dict[str, dict]:
    """Git's -U0 patch (one diff) by file: path after the change -> {"new": the patch adds the file, "old": its path
    before (None when added), "hunks": [Hunk], in order}. A file the patch deletes, or moves without a change, is not
    in it."""
    out: dict[str, dict] = {}
    cur, new, old, hunks = None, False, None, None
    for ln in text.split("\n"):
        if ln.startswith("diff --git "):
            cur, new, old, hunks = None, False, None, None
        elif hunks is None and ln.startswith("new file mode"):
            new = True
        elif hunks is None and ln.startswith("--- "):
            new = new or ln == "--- /dev/null"
            old = ln[6:] if ln.startswith("--- a/") else None
        elif hunks is None and ln.startswith("+++ "):
            hunks = []
            cur = ln[6:] if ln.startswith("+++ b/") else None
            if cur is not None:
                out[cur] = {"new": new, "old": old, "hunks": hunks}
        elif hunks is not None and (m := HUNK.match(ln)):
            hunks.append(Hunk(int(m[1]), int(m[3]), [], []))
        elif hunks and ln.startswith("+"):
            hunks[-1].added.append(ln[1:])
        elif hunks and ln.startswith("-"):
            hunks[-1].removed.append(ln[1:])
    return out


def parse_diff(text: str, removed: bool = False) -> dict[str, dict]:
    """patch_hunks's files as pr_diff gives them."""
    out: dict[str, dict] = {}
    for path, f in patch_hunks(text).items():
        rec = out[path] = {
            "new": f["new"],
            "lines": [
                (h.new + i, t) for h in f["hunks"] for i, t in enumerate(h.added)
            ],
        }
        if removed:
            rec["old"] = f["old"]
            rec["removed"] = [
                (h.old + i, t) for h in f["hunks"] for i, t in enumerate(h.removed)
            ]
    return out


def rel_path(path: str, K: str) -> str:
    """PATH under the watched folder K, as K-relative; any other path as it is."""
    return path[len(K) + 1 :] if path.startswith(K + "/") else path


def is_comment(path: str, text: str) -> bool:
    """Whether a line of PATH is a whole comment line (Python, CMake, shell, YAML and C/C++ comments)."""
    s = text.strip()
    if path.endswith(".py") or path.endswith(
        (".cmake", "CMakeLists.txt", ".sh", ".yaml", ".yml")
    ):
        return s.startswith("#")
    if CXX.search(path):
        return s.startswith(("//", "/*", "*"))
    return False


def is_doc(path: str) -> bool:
    """A document (Markdown, reST, text, or under a docs tree), CMakeLists.txt aside."""
    return bool(DOC.search(path)) and not path.endswith("CMakeLists.txt")


def file_texts(repo: str, rev: str, paths) -> dict[str, str | None]:
    """path -> its text at `rev` (None when absent), in one cat-file."""
    paths = list(dict.fromkeys(p for p in paths if p))
    got = gitops.cat_blobs(repo, [f"{rev}:{p}" for p in paths])
    return {p: got.get(f"{rev}:{p}") for p in paths}


def old_path(path: str, rec: dict) -> str | None:
    """A changed file's path at the merge base (its old path when moved), None when the PR adds it."""
    return rec["old"] if "old" in rec else (None if rec["new"] else path)


def in_dir(d: str, name: str) -> str:
    """NAME in the folder D ('' is the repository's root)."""
    return f"{d}/{name}" if d else name


def parse_py(src: str | None) -> ast.Module | None:
    """A Python source's tree; None when it does not parse."""
    try:
        return ast.parse(src or "")
    except (SyntaxError, ValueError):
        return None


FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def py_functions(tree: ast.Module):
    """(function, its class or None) for each function of a module and each method of its classes."""
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            yield node, None
        elif isinstance(node, ast.ClassDef):
            for f in node.body:
                if isinstance(f, FUNCTIONS):
                    yield f, node


def def_span(fn) -> set[int]:
    """A function's lines, its decorators included."""
    first = min([fn.lineno] + [d.lineno for d in fn.decorator_list])
    return set(range(first, (fn.end_lineno or fn.lineno) + 1))


def docstring_lines(src: str | None) -> set[int]:
    """The lines of a Python source's docstrings (module, class and function), 1-based; none when it does not parse."""
    return _docstrings(parse_py(src))


def string_lines(src: str | None) -> set[int]:
    """The lines of a Python source that are string text, 1-based: each line of its docstrings, and each line after the
    first of a string literal that spans lines (its first line starts in code); none when it does not parse.
    """
    tree = parse_py(src)
    out = _docstrings(tree)
    for node in ast.walk(tree) if tree else ():
        if isinstance(node, ast.JoinedStr) or (
            isinstance(node, ast.Constant) and isinstance(node.value, str)
        ):
            out.update(range(node.lineno + 1, (node.end_lineno or node.lineno) + 1))
    return out


def _docstrings(tree: ast.Module | None) -> set[int]:
    out: set[int] = set()
    for node in ast.walk(tree) if tree else ():
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
        ):
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                out.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    return out


def blank_cxx(src: str) -> str:
    """A C/C++ source with its comments and the insides of its string and character literals blanked (newlines kept),
    so braces and words in them do not count."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in src[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(c + " " * max(0, j - i - 2) + (src[j - 1] if j - i >= 2 else ""))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


class Offsets:
    """A text's lines and offsets, each from the other."""

    def __init__(self, text: str):
        self.starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def offset(self, line: int) -> int:
        """The offset of LINE's first character (1-based lines)."""
        return self.starts[min(max(line, 1), len(self.starts)) - 1]

    def line(self, offset: int) -> int:
        """The line OFFSET is on (1-based)."""
        return bisect.bisect_right(self.starts, offset)


def _comment_mark(path: str) -> str:
    """What opens a trailing comment in PATH's lines: # (Python, CMake, shell), // (C/C++), '' for other files."""
    if path.endswith((".py", ".cmake", "CMakeLists.txt", ".sh")):
        return "#"
    return "//" if CXX.search(path) else ""


def comment_part(path: str, text: str) -> str:
    """A code line's comment: the whole line when it is one, else its trailing comment (strings blanked); '' if none."""
    if is_comment(path, text):
        return text
    mark = _comment_mark(path)
    if not mark:
        return ""
    bare = STRING.sub('""', text)
    i = bare.find(mark)
    return bare[i:] if i >= 0 else ""


def blank_strings(text: str) -> str:
    """A line with the insides of its string literals blanked, their quotes and the line's length kept (an offset in
    it is one in the line), so words in them do not count."""
    return STRING.sub(lambda m: m[0][0] + " " * (len(m[0]) - 2) + m[0][-1], text)


def code_part(path: str, text: str) -> str:
    """A line's code: '' for a comment line, else the line up to its trailing comment, the insides of its strings
    blanked (blank_strings)."""
    if is_comment(path, text):
        return ""
    bare = blank_strings(text)
    mark = _comment_mark(path)
    i = bare.find(mark) if mark else -1
    return bare[:i] if i >= 0 else bare


# A Python import statement in a line's code (code_part): at its start, or after a `;` or a `:` (`try: import x`).
FROM_IMPORT = re.compile(r"(?:^|[;:])\s*from\s+([\w.]+)\s+import\b")
IMPORT = re.compile(
    r"(?:^|[;:])\s*import\s+([\w.]+(?:\s+as\s+\w+)?(?:\s*,\s*[\w.]+(?:\s+as\s+\w+)?)*)"
)


def py_imports(code: str) -> list[tuple[str, bool]]:
    """The modules a line's code imports, in order: (module, True) for `from M import ...` (a relative M starts with a
    dot), (module, False) for each M of `import M [as x], ...`."""
    got = [(m.start(), m.group(1), True) for m in FROM_IMPORT.finditer(code)]
    got += [
        (m.start(), x.split()[0], False)
        for m in IMPORT.finditer(code)
        for x in m.group(1).split(",")
    ]
    return [(mod, frm) for _, mod, frm in sorted(got, key=lambda g: g[0])]


def code_lines(
    path: str, lines: list[tuple[int, str]], src: str | None
) -> list[tuple[int, str]]:
    """The lines that are code: not comments, not docstrings, not blank."""
    ds = docstring_lines(src) if path.endswith(".py") else set()
    return [
        (n, t)
        for n, t in lines
        if t.strip() and not is_comment(path, t) and n not in ds
    ]


def changed(diff: dict, pred) -> list[str]:
    """The paths PRED accepts that the PR adds lines to, sorted."""
    return [p for p, rec in sorted(diff.items()) if rec["lines"] and pred(p)]


def item(path: str, K: str, line: int, what: str) -> dict:
    """One item of a check's section: where (PATH under the watched folder K as K-relative, and its line) and what."""
    return {"at": f"{rel_path(path, K)}:{line}", "what": what}


def more(n: int) -> str:
    """' (and N more lines)' for the N other lines an item stands for; '' for none."""
    return f" (and {n} more line{'s' * (n != 1)})" if n else ""


# The PR's staged metadata, as worker/fetch_pr.py writes pr/meta.md: its first line `# PR #N: <title>`, its description
# after the line `## Description` (post.META_DESCRIPTION).
META_TITLE = re.compile(r"^# PR #\d+: (.*)$")


def pr_meta(text: str) -> tuple[str, str]:
    """A staged meta.md's title and description ("" when it has none); ValueError when its first line is no
    `# PR #N: <title>`."""
    from .post import META_DESCRIPTION

    m = META_TITLE.match(text.split("\n", 1)[0])
    if not m:
        raise ValueError("no `# PR #N: title` line")
    parts = text.split(META_DESCRIPTION, 1)
    return m.group(1), parts[1] if len(parts) > 1 else ""
