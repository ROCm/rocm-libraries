# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Changes to the product's surface that the PR's title and body do not name (tree check `surface`,
rkmon_lib/tree_checks.py): what the PR changes in the names and the behaviour the product's users depend on, which
its description leaves out. Each form is a rule for any repository:

- removed public names: a name a public module defined at the merge base that no product file under the project roots
  defines at the head (one the head defines elsewhere moved). Python: a function, class or upper-case constant a
  public module (a file of a package, a folder with an __init__.py, with no folder or module name that starts with
  `_`) defines at its top level, a name its `__all__` lists, and a name a package's __init__.py imports; C and C++: a
  function, macro, type or enumerator a public header declares (`public_header`);
- changed signatures: a public function of a public Python module, or a public method of one of its public classes,
  that loses a parameter, gains one with no default, or changes a default;
- changed exception types: a raise (Python) or throw (C and C++) the PR removes whose message a raise or throw it adds
  holds with another exception type;
- new refusals: a raise or throw with a message the PR adds to a function the merge base has (by its name, in the
  same file) when the file held no such message;
- changed versions: a named integer constant with a word of VERSION_WORDS (parallels.constants), a Python
  `__version__` and a CMake project()'s VERSION, whose value the PR changes;
- changed install rules: an install() command a CMake file that is not a test's gains or loses (its arguments, the
  spaces between them aside), one that installs tests aside (`installs_tests`: `DESTINATION ${X_TEST_DIR}/support`).

Product files are those under the project roots that rkmon_lib/hybrid/common.is_test_path does not take for tests. A
change is named when the PR's title or body holds one of its words (`Description.names`): a name as a word, case
aside, or its words (split at `_` and case changes) in a row. Each form's unnamed changes in one file are one lead.
A title whose type promises no product change (NO_PRODUCT_TYPES) over a PR that makes any of these changes, named or
not, is a flag: the type keeps the change from the readers of the history and the release notes.

The PR's title and body are the run's `meta` (pr/meta.md, worker/fetch_pr.py writes it): its `# PR #N: <title>` line
and what follows its `## Description` line (`pr_text`). Without them the check is not run.
Data (tree_checks.*): project_roots (blank: the watched folder).
"""

from __future__ import annotations

import ast
import posixpath
import re
from typing import NamedTuple

from . import cmake_tests, prtree
from .copies import head_line
from .hybrid.common import is_test_path
from .parallels import constants
from .pr_lines import CMAKE_FILE
from .prtree import project_roots
from .source_text import functions, kind, literals, norm
from .untested import RAISE, fragment, statement

NO_PRODUCT_TYPES = (
    "test",
    "docs",
    "style",
    "chore",
)  # Conventional Commits types that leave the product as it is
SHOWN = 6  # changes an item lists
HEADERS = (".h", ".hh", ".hpp", ".hxx", ".inc")
PRIVATE = (
    "internal",
    "detail",
    "details",
    "impl",
    "private",
)  # names that keep a header out of the public ones
VERSION_WORDS = ("VERSION", "ABI")
TEST_WORDS = {"test", "tests"}  # a destination's words that name a tests folder
DEST_WORDS = re.compile(r"[A-Za-z0-9]+")
INSTALL_WORDS = ["install", "installs", "installed", "installing", "installation"]

TITLE_LINE = re.compile(r"^# PR #\d+: (.*)$")
DESCRIPTION = "\n## Description\n"
TITLE_TYPE = re.compile(r"^([A-Za-z]+)(?:\([^)]*\))?!?:")
NAME_WORDS = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])")
UPPER = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*")
PY_VERSION = re.compile(
    r"""^__version__\s*(?::\s*\w+\s*)?=\s*["']([^"'\n]+)["']""", re.M
)

# C and C++ declarations (`declarations`)
DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", re.M)
DIRECTIVE = re.compile(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", re.M)
GUARD = re.compile(r"_(?:H|HH|HPP|HXX|INC|INCLUDED)_*$")  # an include guard's name
ATTRIBUTES = re.compile(
    r"\[\[.*?\]\]|\b(?:alignas|__declspec)\s*\([^()]*\)|\b__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)",
    re.S,
)
SCOPE = re.compile(
    r"^\s*(?:template\s*<[^{};]*>\s*)?(?:typedef\s+)?(namespace|extern|struct|class|union|enum)\b"
)
TYPE = re.compile(
    r"^\s*(?:template\s*<[^{};]*>\s*)?(?:typedef\s+)?(?:struct|class|union|enum(?:\s+(?:class|struct))?)\s+"
    r"(?:[A-Z_][A-Z0-9_]*\s+)*([A-Za-z_]\w*)\s*(?::[^{;]*)?$"
)
USING = re.compile(r"^\s*(?:template\s*<[^{};]*>\s*)?using\s+([A-Za-z_]\w*)\s*=")
TYPEDEF = re.compile(r"^\s*typedef\b")
FUNCTION_POINTER = re.compile(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)")
LAST_NAME = re.compile(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*$")
BEFORE_PAREN = re.compile(r"(?:^|[^\w~])([A-Za-z_]\w*)\s*$")
NOT_NAMES = {
    "if", "for", "while", "switch", "catch", "return", "sizeof", "else", "operator", "static_assert", "decltype",
    "alignof", "noexcept", "throw", "new", "delete", "defined", "typeof", "__typeof__", "asm", "__asm__", "struct",
    "class", "union", "enum", "typedef", "const",
}  # fmt: skip


class Change(NamedTuple):
    """One change to the product's surface: where it is (path:line at the head; the merge base's for a file the PR
    deletes), its form (a key of FORMS), how an item lists it, and the words that name it.
    """

    at: str
    form: str
    label: str
    words: tuple[str, ...]


FORMS = {  # form -> (what an item says the PR does, what the title's flag counts)
    "removed": ("removes the public names", "removed public names"),
    "signature": ("changes the signatures of", "changed signatures"),
    "exception": ("changes exception types:", "changed exception types"),
    "refusal": (
        "adds refusals to the existing functions",
        "new refusals of existing functions",
    ),
    "version": ("changes versions:", "changed versions"),
    "install": ("changes install rules:", "changed install rules"),
}


# --- the PR's description ---


def pr_text(meta: str | None) -> tuple[str, str]:
    """The PR's title and body in META, a staged pr/meta.md's text: its `# PR #N: <title>` first line and what follows
    its `## Description` line; prtree.NotRun when there is no such title line."""
    m = TITLE_LINE.match((meta or "").split("\n", 1)[0])
    if not m:
        raise prtree.NotRun(
            "no PR title and body: the run was given no pr/meta.md (--meta)"
        )
    return m.group(1), meta.split(DESCRIPTION, 1)[1] if DESCRIPTION in meta else ""


def name_words(name: str) -> list[str]:
    """NAME's words in lower case: split at `_` and at case changes (`row2tile` stays one word)."""
    return [w.lower() for part in name.split("_") for w in NAME_WORDS.findall(part)]


class Description:
    """The PR's title and body, read for the words that name a change."""

    def __init__(self, title: str, body: str):
        self.text = f"{title}\n{body}".lower()
        self.normed = f" {norm(title + ' ' + body)} "

    def names(self, words) -> bool:
        """Whether the title or body holds one of WORDS: a word as a word (case aside), a name's words in a row
        (`name_words`), a phrase (words with spaces) in a row."""
        for w in words:
            if not w:
                continue
            if " " in w:
                if f" {norm(w)} " in self.normed:
                    return True
                continue
            if re.search(
                rf"(?<![a-z0-9_]){re.escape(w.lower())}(?![a-z0-9_])", self.text
            ):
                return True
            parts = name_words(w)
            if len(parts) > 1 and f" {' '.join(parts)} " in self.normed:
                return True
        return False


def title_type(title: str) -> str:
    """The type of a Conventional Commits TITLE (`test` of `test(scope): ...`), in lower case; "" for none."""
    m = TITLE_TYPE.match(title)
    return m.group(1).lower() if m else ""


# --- readers ---


def _parse(text: str | None):
    try:
        return ast.parse(text or "")
    except (SyntaxError, ValueError):
        return None


def _top(body: list) -> list:
    """The statements of a module's top level, those inside its top-level if, try and with blocks included."""
    out = []
    for node in body:
        out.append(node)
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            for part in ("body", "orelse", "finalbody"):
                out.extend(_top(getattr(node, part, None) or []))
            for h in getattr(node, "handlers", None) or []:
                out.extend(_top(h.body))
    return out


def bindings(text: str | None, imports: bool = False) -> dict[str, int]:
    """name -> 1-based line of each public name a Python module's TEXT binds at its top level: a function, a class, an
    upper-case constant, and with IMPORTS (a package's __init__.py) a name it imports.
    """
    tree = _parse(text)
    out: dict[str, int] = {}
    for node in _top(tree.body) if tree else []:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [
                t.id
                for t in targets
                if isinstance(t, ast.Name) and UPPER.fullmatch(t.id)
            ]
        elif imports and isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [
                a.asname or a.name.split(".")[0] for a in node.names if a.name != "*"
            ]
        else:
            continue
        for n in names:
            if not n.startswith("_"):
                out.setdefault(n, node.lineno)
    return out


def all_names(text: str | None) -> list[str] | None:
    """The names a Python module's `__all__` lists (assigned or extended with a literal list or tuple); None when it
    has none."""
    tree = _parse(text)
    out = None
    for node in _top(tree.body) if tree else []:
        target = (
            node.targets[0]
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            else getattr(node, "target", None)
        )
        if not (isinstance(target, ast.Name) and target.id == "__all__"):
            continue
        value = getattr(node, "value", None)
        if isinstance(value, (ast.List, ast.Tuple)):
            names = [
                e.value
                for e in value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            out = (out or []) + names if isinstance(node, ast.AugAssign) else names
    return out


class Parameter(NamedTuple):
    name: str
    default: str | None  # its source, None when it has none
    kind: str  # "positional", "keyword", "*" or "**"


def signatures(text: str | None) -> dict[str, tuple[list[Parameter], int]]:
    """qualified name (`f`, `Class.f`) -> (its parameters, its 1-based line) of each public function a Python module's
    TEXT defines at its top level and each public method (and __init__) of its public classes.
    """
    tree = _parse(text)
    out: dict[str, tuple[list[Parameter], int]] = {}

    def add(fn, prefix: str) -> None:
        a = fn.args
        plain = a.posonlyargs + a.args
        defaults = [None] * (len(plain) - len(a.defaults)) + [
            ast.unparse(d) for d in a.defaults
        ]
        params = [Parameter(p.arg, d, "positional") for p, d in zip(plain, defaults)]
        params += [Parameter(a.vararg.arg, None, "*")] if a.vararg else []
        params += [
            Parameter(p.arg, ast.unparse(d) if d is not None else None, "keyword")
            for p, d in zip(a.kwonlyargs, a.kw_defaults)
        ]
        params += [Parameter(a.kwarg.arg, None, "**")] if a.kwarg else []
        out.setdefault(prefix + fn.name, (params, fn.lineno))

    for node in _top(tree.body) if tree else []:
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ) and not node.name.startswith("_"):
            add(node, "")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name == "__init__"
                ):
                    add(item, node.name + ".")
    return out


def cxx_code(text: str) -> str:
    """C or C++ TEXT with its comments and the contents of its string and character literals blanked (spaces, the
    newlines kept), so its code can be read by position."""
    out = list(text)
    i, n = 0, len(text)

    def blank(a: int, b: int) -> None:
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j == -1 else j
            blank(i, j)
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            blank(i, j)
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            blank(i + 1, j)
            i = j + 1
        else:
            i += 1
    return "".join(out)


def declarations(text: str) -> dict[str, int]:
    """name -> 1-based line of each function, macro, type and enumerator a C or C++ header's TEXT declares outside
    function bodies: a `#define` (an include guard's name aside); a struct, class, union or enum, a `using` alias or
    a typedef; a function declared or defined at namespace, `extern "C"` or class scope (a name before the statement's
    first parenthesis, after its return type: no constructor or destructor); an enum's enumerators.
    """
    code = cxx_code(text)
    out: dict[str, int] = {}

    def add(name: str, pos: int) -> None:
        if name not in NOT_NAMES:
            out.setdefault(name, code.count("\n", 0, pos) + 1)

    for m in DEFINE.finditer(code):
        if not GUARD.search(m.group(1)):
            add(m.group(1), m.start(1))
    walk = DIRECTIVE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), code)
    stack: list[str] = []  # each open block: "scope", "type", "enum" or "body"
    typedef_after = (
        False  # a typedef'd type's block just closed: the next statement names it
    )
    start = 0
    for i, c in enumerate(walk):
        if c not in ";{}":
            continue
        stmt = ATTRIBUTES.sub(lambda m: " " * len(m.group(0)), walk[start:i])
        if all(s in ("scope", "type") for s in stack):
            if typedef_after:
                for m in re.finditer(r"([A-Za-z_]\w*)\s*(?=,|$)", stmt):
                    add(m.group(1), start + m.start(1))
            else:
                _declared(stmt, start, c, add)
        elif stack and stack[-1] == "enum" and c == "}":
            for m in re.finditer(r"(?:^|,)\s*([A-Za-z_]\w*)", stmt):
                add(m.group(1), start + m.start(1))
        typedef_after = False
        if c == "{":
            head = SCOPE.match(stmt)
            inside = all(s in ("scope", "type") for s in stack)
            if inside and head and "(" not in stmt:
                stack.append(
                    "enum"
                    if head.group(1) == "enum"
                    else "scope" if head.group(1) in ("namespace", "extern") else "type"
                )
            else:
                stack.append("body")
        elif c == "}":
            if stack:
                closed = stack.pop()
                typedef_after = closed in ("type", "enum") and _opened_typedef(walk, i)
        start = i + 1
    return out


def _opened_typedef(walk: str, close: int) -> bool:
    """Whether the block that closes at CLOSE opened with a typedef (`typedef struct { ... } name_t;`)."""
    depth, j = 0, close
    while j > 0:
        j -= 1
        if walk[j] == "}":
            depth += 1
        elif walk[j] == "{":
            if depth == 0:
                break
            depth -= 1
    head_start = (
        max(walk.rfind(";", 0, j), walk.rfind("}", 0, j), walk.rfind("{", 0, j)) + 1
    )
    return bool(TYPEDEF.match(walk[head_start:j]))


def _declared(stmt: str, start: int, end: str, add) -> None:
    """The names one statement at scope level declares (STMT, from the character START, ending with END)."""
    m = TYPE.match(stmt)
    if m and (end == "{" or not re.search(r"[*&(]", stmt)):
        add(m.group(1), start + m.start(1))
        return
    m = USING.match(stmt)
    if m:
        add(m.group(1), start + m.start(1))
        return
    if TYPEDEF.match(stmt):
        if end == "{":  # its name follows the block (declarations' typedef_after)
            return
        m = FUNCTION_POINTER.search(stmt) or LAST_NAME.search(stmt)
        if m:
            add(m.group(1), start + m.start(1))
        return
    paren = stmt.find("(")
    if (
        paren == -1
        or "=" in stmt[:paren]
        or re.match(r"\s*(?:return|using|friend\s+class)\b", stmt)
    ):
        return
    m = BEFORE_PAREN.search(stmt[:paren])
    if m and re.search(r"[A-Za-z_]\w*[\s*&>]+$", stmt[: m.start(1)]):
        add(m.group(1), start + m.start(1))


def public_header(path: str) -> bool:
    """Whether PATH is a public C or C++ header: a header below an `include` folder, that is no test's, with no folder
    below it and no file name (or its last `_` word) of PRIVATE."""
    parts = path.split("/")
    if not path.endswith(HEADERS) or is_test_path(path) or "include" not in parts[:-1]:
        return False
    below = [
        p.lower() for p in parts[len(parts) - 1 - parts[::-1].index("include") : -1]
    ]
    stem = parts[-1].rsplit(".", 1)[0].lower()
    return not any(p in PRIVATE for p in below) and not any(
        stem == w or stem.endswith("_" + w) for w in PRIVATE
    )


def public_module(path: str, listing: set[str]) -> bool:
    """Whether PATH is a public Python module: a .py file of a package (its folder has an __init__.py in LISTING),
    no test, with no folder or module name that starts with `_` (__init__.py aside)."""
    parts = path.split("/")
    if not path.endswith(".py") or is_test_path(path):
        return False
    if any(p.startswith("_") for p in parts[:-1]) or (
        parts[-1].startswith("_") and parts[-1] != "__init__.py"
    ):
        return False
    return posixpath.join(posixpath.dirname(path), "__init__.py") in listing


# --- the forms ---


def _in_roots(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r + "/") for r in roots)


def _head_at(trees, c: dict, line: int) -> str:
    """Where the merge base's LINE of the changed file C is at the head; the merge base's line of a file the PR
    deletes."""
    if not c["new"]:
        return f"{c['old']}:{line}"
    d = trees.diff.get(c["new"]) or {}
    removed = [at for at, _x in d.get("removed") or []]
    added = [at for at, _x in d.get("lines") or []]
    return f"{c['new']}:{head_line(removed, added, line)}"


def _defined_elsewhere(
    trees, roots: list[str], names: set[str], python: bool
) -> set[str]:
    """Those of NAMES a product file under ROOTS defines at the head: at a Python module's top level (PYTHON), else in
    a public header."""
    if not names:
        return set()
    paths = list(trees.grep(trees.head, names, roots, words=True))
    if python:
        paths = [p for p in paths if p.endswith(".py") and not is_test_path(p)]
    else:
        paths = [p for p in paths if public_header(p)]
    found: set[str] = set()
    for p, t in trees.texts(trees.head, paths).items():
        found |= set(bindings(t) if python else declarations(t or "")) & names
    return found


def removed_names(trees, roots: list[str]) -> list[Change]:
    listing = {p for r in roots for p in trees.files(trees.mb, r)}
    py: list[tuple[dict, str, int, str]] = (
        []
    )  # (change, name, merge base line, how it was public)
    cxx: list[tuple[dict, str, int]] = []
    for c in trees.changes:
        old = c["old"]
        if not old or c["status"] == "A" or not _in_roots(old, roots):
            continue
        if public_module(old, listing):
            before = trees.text(trees.mb, old)
            after = trees.text(trees.head, c["new"]) if c["new"] else None
            init = old.endswith("/__init__.py")
            now, defined = bindings(after, imports=init), bindings(before)
            for n, line in bindings(before, imports=init).items():
                if n not in now:
                    py.append((c, n, line, "definition" if n in defined else "import"))
            listed, listed_now = all_names(before), all_names(after)
            if listed and listed_now is not None:
                line = (before or "").count(
                    "\n", 0, max((before or "").find("__all__"), 0)
                ) + 1
                py.extend(
                    (c, n, line, "__all__")
                    for n in listed
                    if n not in listed_now and n in now
                )
        elif public_header(old):
            before = declarations(trees.text(trees.mb, old) or "")
            now = (
                declarations(trees.text(trees.head, c["new"]) or "") if c["new"] else {}
            )
            cxx.extend((c, n, line) for n, line in before.items() if n not in now)
    moved = _defined_elsewhere(
        trees, roots, {n for _c, n, _l, how in py if how == "definition"}, True
    )
    moved |= _defined_elsewhere(trees, roots, {n for _c, n, _l in cxx}, False)
    out = []
    for c, n, line, how in py:
        if how == "definition" and n in moved:
            continue
        label = f"`{n}` (from `__all__`)" if how == "__all__" else f"`{n}`"
        out.append(Change(_head_at(trees, c, line), "removed", label, (n,)))
    for c, n, line in cxx:
        if n not in moved:
            out.append(Change(_head_at(trees, c, line), "removed", f"`{n}`", (n,)))
    return out


def changed_signatures(trees, roots: list[str]) -> list[Change]:
    listing = {p for r in roots for p in trees.files(trees.mb, r)}
    out = []
    for c in trees.changes:
        if (
            c["status"] not in ("M", "R")
            or not _in_roots(c["new"], roots)
            or not public_module(c["old"], listing)
        ):
            continue
        before = signatures(trees.text(trees.mb, c["old"]))
        after = signatures(trees.text(trees.head, c["new"]))
        for name, (params, _line) in sorted(after.items()):
            if name not in before:
                continue
            old = {p.name: p for p in before[name][0] if p.name not in ("self", "cls")}
            new = {p.name: p for p in params if p.name not in ("self", "cls")}
            notes = []
            lost = [n for n in old if n not in new]
            if lost:
                notes.append("loses " + ", ".join(f"`{n}`" for n in lost))
            needs = [
                n
                for n, p in new.items()
                if n not in old
                and p.default is None
                and p.kind in ("positional", "keyword")
            ]
            if needs:
                notes.append("needs " + ", ".join(f"`{n}`" for n in needs))
            moved = [
                f"`{n}` defaults to `{p.default}`, not `{old[n].default}`"
                for n, p in new.items()
                if n in old
                and p.default is not None
                and old[n].default is not None
                and p.default != old[n].default
            ]
            notes += moved
            if notes:
                short = name.rsplit(".", 1)[-1]
                words = (short, name.split(".")[0], *lost, *needs)
                out.append(
                    Change(
                        f"{c['new']}:{after[name][1]}",
                        "signature",
                        f"`{name}` ({'; '.join(notes)})",
                        words,
                    )
                )
    return out


def _raises(text: str, ats: list[int]) -> list[tuple[int, str, str, str]]:
    """(line, exception type's last name, message fragment (untested.fragment), message) of each raise or throw with a
    message that starts on one of the lines ATS of TEXT."""
    lines = text.split("\n")
    out = []
    for at in ats:
        if at > len(lines):
            continue
        m = RAISE.match(lines[at - 1])
        if not m:
            continue
        parts = literals(statement(lines, at))
        frag = fragment(parts)
        if frag:
            out.append((at, re.split(r"\.|::", m.group(1))[-1], frag, " ".join(parts)))
    return out


def _enclosing(path: str, text: str, line: int) -> str | None:
    """The name of the innermost function of TEXT that holds LINE; None outside every function."""
    best = None
    for name, first, last in functions(path, text):
        if first <= line <= last and (best is None or first >= best[1]):
            best = (name, first)
    return best[0] if best else None


def raised(trees, roots: list[str]) -> list[Change]:
    """The changed exception types and the new refusals of existing functions."""
    out = []
    for c in trees.changes:
        path = c["new"]
        if (
            c["status"] not in ("M", "R")
            or not _in_roots(path, roots)
            or is_test_path(path)
        ):
            continue
        if kind(path) not in ("py", "cxx"):
            continue
        d = trees.diff.get(path) or {}
        added = [at for at, _x in d.get("lines") or []]
        if not added:
            continue
        before = trees.text(trees.mb, c["old"]) or ""
        after = trees.text(trees.head, path) or ""
        gone = _raises(before, [at for at, _x in d.get("removed") or []])
        kinds_before: dict[str, set[str]] = {}
        for _at, kind_, frag, _message in gone:
            kinds_before.setdefault(frag, set()).add(kind_)
        known = {name for name, _f, _l in functions(c["old"], before)}
        normed_before = norm(before)
        refused: dict[str, list[tuple[str, str]]] = (
            {}
        )  # function -> its new refusals' (fragment, message)
        first_at: dict[str, int] = {}
        for at, kind_, frag, message in _raises(after, added):
            fn = _enclosing(path, after, at)
            if frag in kinds_before:
                if kind_ not in kinds_before[frag]:
                    old = "/".join(sorted(kinds_before[frag]))
                    where = f" in `{fn}`" if fn else ""
                    out.append(
                        Change(
                            f"{path}:{at}",
                            "exception",
                            f"`{old}` -> `{kind_}`{where}",
                            (kind_, old, fn or ""),
                        )
                    )
                continue
            if fn and fn in known and frag not in normed_before:
                refused.setdefault(fn, []).append((frag, message))
                first_at.setdefault(fn, at)
        for fn, found in refused.items():
            names_ = sorted(
                {w for _f, m in found for w in re.findall(r"\b[A-Za-z]\w*_\w+\b", m)}
            )
            out.append(
                Change(
                    f"{path}:{first_at[fn]}",
                    "refusal",
                    f"`{fn}`",
                    (fn, *(f for f, _m in found), *names_),
                )
            )
    return out


def _version_words(name: str) -> tuple[str, ...]:
    words = name_words(name)
    keep = [
        w
        for i, w in enumerate(words)
        if w != "version" and not (i == 0 and len(words) > 2)
    ]
    return (name, *keep)


def changed_versions(trees, roots: list[str]) -> list[Change]:
    out = []
    for c in trees.changes:
        path = c["new"]
        if (
            c["status"] not in ("M", "R")
            or not _in_roots(path, roots)
            or is_test_path(path)
            or not _forms_read(path)
        ):
            continue
        before = trees.text(trees.mb, c["old"]) or ""
        after = trees.text(trees.head, path) or ""
        if kind(path) in ("py", "cxx"):
            old = constants(c["old"], before)
            for canon_, (name, value, line) in sorted(constants(path, after).items()):
                if (
                    set(canon_.split("_")) & set(VERSION_WORDS)
                    and canon_ in old
                    and old[canon_][1] != value
                ):
                    out.append(
                        Change(
                            f"{path}:{line}",
                            "version",
                            f"`{name}` {old[canon_][1]} -> {value}",
                            _version_words(name),
                        )
                    )
        if path.endswith(".py"):
            a, b = PY_VERSION.search(before), PY_VERSION.search(after)
            if a and b and a.group(1) != b.group(1):
                line = after.count("\n", 0, b.start()) + 1
                out.append(
                    Change(
                        f"{path}:{line}",
                        "version",
                        f"`__version__` {a.group(1)} -> {b.group(1)}",
                        ("__version__", "version"),
                    )
                )
        if CMAKE_FILE.search(path):
            a, b = _project_version(before), _project_version(after)
            if a and b and a[0] != b[0]:
                out.append(
                    Change(
                        f"{path}:{b[1]}",
                        "version",
                        f"`project()` VERSION {a[0]} -> {b[0]}",
                        ("version",),
                    )
                )
    return out


def _project_version(text: str) -> tuple[str, int] | None:
    """The VERSION a CMake TEXT's project() gives and its line; None when none does."""
    for cmd in cmake_tests.commands(text):
        if cmd.name == "project":
            args = [a.text for a in cmd.args]
            if "VERSION" in args[:-1]:
                return args[args.index("VERSION") + 1], cmd.line
    return None


def installs_tests(args: list[str]) -> bool:
    """Whether an install() command with the arguments ARGS installs tests: it gives a DESTINATION, and each one it
    gives is a tests folder (one of its words, split at anything but letters and digits, case aside, is in TEST_WORDS).
    """
    dests = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "DESTINATION"]
    return bool(dests) and all(
        TEST_WORDS & {w.lower() for w in DEST_WORDS.findall(d)} for d in dests
    )


def _installs(text: str | None) -> dict[str, int]:
    """Each install() command of a CMake TEXT that does not install tests (`installs_tests`), its arguments joined by
    single spaces -> its 1-based line."""
    out: dict[str, int] = {}
    for cmd in cmake_tests.commands(text or ""):
        if cmd.name == "install" and not installs_tests([a.text for a in cmd.args]):
            out.setdefault(
                " ".join(" ".join(a.text.split()) for a in cmd.args), cmd.line
            )
    return out


def changed_installs(trees, roots: list[str]) -> list[Change]:
    out = []
    for c in trees.changes:
        path = c["new"] or c["old"]
        if (
            not CMAKE_FILE.search(path)
            or not _in_roots(path, roots)
            or is_test_path(path)
        ):
            continue
        before = _installs(trees.text(trees.mb, c["old"]) if c["old"] else None)
        after = _installs(trees.text(trees.head, c["new"]) if c["new"] else None)
        for rule, line in after.items():
            if rule not in before:
                out.append(
                    Change(
                        f"{path}:{line}",
                        "install",
                        f"+`install({_short(rule)})`",
                        tuple(INSTALL_WORDS),
                    )
                )
        for rule, line in before.items():
            if rule not in after:
                out.append(
                    Change(
                        _head_at(trees, c, line),
                        "install",
                        f"-`install({_short(rule)})`",
                        tuple(INSTALL_WORDS),
                    )
                )
    return out


def _short(text: str, n: int = 60) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."


# --- the check ---


def _forms_read(path: str) -> bool:
    """Whether a form reads the file PATH: Python, C and C++ (headers included) and CMake files."""
    return (
        kind(path) in ("py", "cxx")
        or path.endswith(HEADERS)
        or bool(CMAKE_FILE.search(path))
    )


def changes(trees, roots: list[str]) -> list[Change]:
    """Every change the PR makes to the product's surface, in the forms' order. The files the forms read are read
    first, in one batch for each tree (Trees keeps them)."""
    ours = [
        c
        for c in trees.changes
        if any(
            p and _in_roots(p, roots) and _forms_read(p) for p in (c["old"], c["new"])
        )
    ]
    trees.texts(trees.mb, [c["old"] for c in ours if c["old"]])
    trees.texts(trees.head, [c["new"] for c in ours if c["new"]])
    return (
        removed_names(trees, roots)
        + changed_signatures(trees, roots)
        + raised(trees, roots)
        + changed_versions(trees, roots)
        + changed_installs(trees, roots)
    )


def check(trees, data: dict) -> list[dict]:
    title, body = pr_text(trees.meta)
    if not trees.changes:
        return []
    found = changes(trees, project_roots(trees.K, data))
    if not found:
        return []
    described = Description(title, body)
    groups: dict[tuple[str, str], list[Change]] = {}
    for ch in found:
        if not described.names(ch.words):
            groups.setdefault((ch.at.rsplit(":", 1)[0], ch.form), []).append(ch)
    items = []
    type_ = title_type(title)
    if type_ in NO_PRODUCT_TYPES:
        counts: dict[str, int] = {}
        for ch in found:
            counts[ch.form] = counts.get(ch.form, 0) + 1
        what = ", ".join(f"{FORMS[f][1]} ({n})" for f, n in counts.items())
        items.append(
            {
                "at": found[0].at,
                "what": f"the title's type `{type_}` says the PR leaves the product as it is, but it changes the "
                f"product's surface: {what}",
            }
        )
    for (_path, form), chs in groups.items():
        labels = [ch.label for ch in chs]
        listed = ", ".join(labels[:SHOWN]) + (
            f" +{len(labels) - SHOWN}" if len(labels) > SHOWN else ""
        )
        items.append(
            {
                "at": chs[0].at,
                "what": f"the PR {FORMS[form][0]} {listed}, which its title and body do not name",
                "lead": True,
            }
        )
    return items
