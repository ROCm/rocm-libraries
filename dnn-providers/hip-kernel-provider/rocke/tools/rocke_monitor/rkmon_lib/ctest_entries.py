# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The test registration check (tree check `registration`, rkmon_lib/tree_checks.py): a test the build registers that can
never run, or runs with the wrong tool.

It reads the CMake files under the watched folder at the merge base, the head and the merged tree
(rkmon_lib/cmake_tests.py). The entries it looks at are the ones the PR adds or changes: a test the head registers that
the merge base does not, or registers with another command, other properties or under other conditions. Each is read
as the merged tree registers it, beside every other entry of that tree; when the merge fails, the base branch's tip
stands in for it, with the PR's entries in place of its own and without the entries the PR removes. Entries of one
tree are the build tree's
add_test() calls, or the text an install's CTestTestfile is written from (cmake_tests' generated entries); the two never
run in one ctest. Only the problems the PR brings are flagged: one the entries of the same names already have at the
merge base or at the base branch's tip (the same rule, entries, and file, argument or trait) is not the PR's.

An entry runs the test files a test runner collects: the files and directories its command names, less what it leaves
out (--ignore, a --deselect of a whole file). An entry an install's CTestTestfile holds runs the installed tree: of a
directory it runs, only the files the tree's install() rules copy: a file an install(FILES) or install(PROGRAMS) names,
or one an install(DIRECTORY) copies (a file no such rule's folder holds counts as copied). An entry whose program is a
Python interpreter runs a script or a module (`python x.py`, `python -m tool`),
which is its own program and collects no test file, unless the module is pytest. Within a file, an entry runs the
tests its node ids name (the whole file without one), less those its --deselect node ids name, that its -m and -k
expressions select, read from the file's own marks (`@pytest.mark.<name>` on a test or its class, `pytestmark` in the
module or the class); marks a conftest adds while collecting are not seen. The rules:

- runs twice: a test file two entries of one tree both run (named, or in a directory one runs and does not --ignore),
  with a test both select: nothing splits its tests between them (-m or -k expressions, node ids, --deselect,
  conditions that exclude each other);
- names a file the tree lacks: a test file (`*.py`) the entry runs that the merged tree does not have, or, for an
  installed entry, that the install leaves out;
- quotes that reach the program: an argument that still holds a quote character once CMake has read it (an option
  written as `--ignore="x"` into a CTestTestfile's text keeps its quotes, and matches nothing);
- breaks its kind's convention: the entries of one kind (one tree, one program, where a Python interpreter's program is
  the module or script it runs; and, for a label's traits, that label) share their conventions: a property they set,
  a property they take from a variable, a variable their command holds.
  A trait at least CONVENTION_MIN other entries of the kind hold, and at least CONVENTION_SHARE of them, is a
  convention; an entry the PR adds or changes that lacks one is flagged with what the others do;
- runs nowhere in a configuration: a test file an entry leaves out (--ignore) whose every entry that runs it sits under
  a condition the leaving entry does not, so no entry runs it where the leaving entry runs and that condition is false;
  the tree read again as the configuration where that condition is false (cmake_tests.scan's `forced`) must still
  leave it out and run it nowhere, as a leaving entry that leaves it out only under the same condition does not;
- enrolled but recorded as not run: a test file the PR enrols, at least one of its tests, in an entry pull-request CI
  runs, that a registry of tests no CI lane runs still records as run by no CI entry (the data's `pending_registries`,
  paths from the repository's root: tree_checks.pending_registries). An entry that carries one of the data's
  `scheduled_labels` (tree_checks.scheduled_labels: the tiers only scheduled CI runs) is no pull-request CI entry.
  With the data's `pending_whole_file` (tree_checks.pending_whole_file), a Python registry's record counts only when
  the call that names the file sets that keyword to True: a record without it covers some of the file's cases, and
  the file may well run in CI.

A problem of the PR's entries that the base already has is not flagged; one of the rules that break a run (runs twice,
names a file the tree or its install lacks, quotes, runs nowhere) is a lead instead: it is in what the PR touches. When the merge
fails, a problem the stand-in shows between a PR's entry the base branch changed too and the base branch's own entries
(runs twice, a convention, runs nowhere) is a lead as well: it depends on how the conflict is resolved. A runs-twice
item names a test both entries select when one of them picks among the file's tests.
"""

from __future__ import annotations

import ast
import posixpath
import re
from typing import Callable, NamedTuple

from . import cmake_tests
from .pr_lines import CMAKE_FILE

TEST_FILE = re.compile(r"(^|/)test_[^/]*\.py$")
CONVENTION_MIN = 4
CONVENTION_SHARE = 0.8
# pytest options whose value is the next argument (the selectors are read; the rest are skipped)
_VALUE_OPTIONS = {
    "-m",
    "-k",
    "-p",
    "-c",
    "-o",
    "-n",
    "-W",
    "--ignore",
    "--ignore-glob",
    "--deselect",
    "--rootdir",
    "--confcutdir",
    "--basetemp",
    "--junitxml",
    "--timeout",
    "--maxfail",
    "--durations",
    "--tb",
    "--import-mode",
}
_REF = re.compile(r"\$\{[^}]*\}")
_INTERPRETER = re.compile(r"(^|/)python[\d.]*(\.exe)?$", re.IGNORECASE)
_INTERPRETER_VARIABLE = re.compile(r"\$\{[^}]*PYTHON[^}]*\}", re.IGNORECASE)


def _interpreter(program: str) -> bool:
    """A Python interpreter (`python3`, `${Python3_EXECUTABLE}`), not a test runner (`${KIT_PYTEST}`)."""
    if "PYTEST" in program.upper():
        return False
    return bool(
        _INTERPRETER.search(program) or _INTERPRETER_VARIABLE.fullmatch(program)
    )


class Runs(NamedTuple):
    """What one entry runs: test files (path -> node ids, empty for the whole file), directories, what it leaves out, and
    its selectors."""

    files: dict
    dirs: frozenset
    ignored: frozenset
    markers: str | None
    keyword: str | None
    missing: tuple  # test files it names that the tree does not have
    dropped: frozenset = frozenset()  # (file, node id) its --deselect options name


class _Paths:
    """The merged tree's files, and the tree path a command argument names (an install lays the tree out under other
    folders, so a path is matched by its longest suffix)."""

    def __init__(self, files: list[str]):
        self.by_base: dict[str, list[str]] = {}
        self.dirs: dict[str, list[str]] = {}
        seen: set[str] = set()
        for f in files:
            self.by_base.setdefault(posixpath.basename(f), []).append(f)
            d = posixpath.dirname(f)
            while d and d not in seen:
                seen.add(d)
                self.dirs.setdefault(posixpath.basename(d), []).append(d)
                d = posixpath.dirname(d)
        self.tests = sorted(f for f in files if TEST_FILE.search(f))

    def resolve(self, arg: str, near: str, kind: str) -> str | None:
        """The tree path ARG names (KIND "file" or "dir"), preferring one under NEAR (the CMake file's folder); None when
        none or several match."""
        text = _REF.sub("", arg).strip().lstrip("./")
        parts = [p for p in text.split("/") if p and p != "."]
        if not parts:
            return None
        pool = (self.by_base if kind == "file" else self.dirs).get(parts[-1], [])
        for k in range(len(parts), 0, -1):
            suffix = "/".join(parts[-k:])
            hits = [p for p in pool if p == suffix or p.endswith("/" + suffix)]
            if len(hits) > 1:
                close = [p for p in hits if p.startswith(near + "/")]
                hits = close if len(close) == 1 else hits
            if len(hits) == 1:
                return hits[0]
            if hits:
                return None
        return None


def _runs(e: cmake_tests.Entry, paths: _Paths) -> Runs:
    files: dict[str, set] = {}
    dirs, ignored, missing, dropped = set(), set(), [], set()
    markers = keyword = None
    near = posixpath.dirname(e.path)
    args = e.command[1:]
    if e.command and _interpreter(e.command[0]):
        if args[:2] == ["-m", "pytest"]:
            args = args[2:]
        else:  # a script or a module, which collects no test file
            first = next((a for a in args if not a.startswith("-")), "")
            gone = (
                first.endswith(".py")
                and "-m" not in args[: args.index(first)]
                and not paths.resolve(first, near, "file")
                and not paths.by_base.get(posixpath.basename(_REF.sub("", first)))
            )
            return Runs(
                {}, frozenset(), frozenset(), None, None, (first,) if gone else ()
            )
    i = 0
    while i < len(args):
        a = args[i]
        opt, eq, val = a.partition("=")
        if a.startswith("-"):
            if opt in _VALUE_OPTIONS and not eq:
                val = args[i + 1] if i + 1 < len(args) else ""
                i += 1
            if opt == "-m":
                markers = val
            elif opt == "-k":
                keyword = val
            elif opt in ("--ignore", "--deselect") and val:
                target, _sep, node = val.partition("::")
                got = paths.resolve(target, near, "file") or paths.resolve(
                    target, near, "dir"
                )
                if got and opt == "--deselect" and node:
                    dropped.add((got, node))
                elif got:  # a whole file or folder left out
                    ignored.add(got)
            i += 1
            continue
        target, _sep, node = a.partition("::")
        if target.endswith(".py"):
            got = paths.resolve(target, near, "file")
            if got:
                files.setdefault(got, set()).add(node)
            elif not paths.by_base.get(posixpath.basename(_REF.sub("", target))):
                missing.append(target)
        elif "/" in _REF.sub("", a) or _REF.match(a):
            got = paths.resolve(a, near, "dir")
            if got:
                dirs.add(got)
        i += 1
    return Runs(
        {f: frozenset(n) for f, n in files.items()},
        frozenset(dirs),
        frozenset(ignored),
        markers,
        keyword,
        tuple(missing),
        frozenset(dropped),
    )


def _covered(
    r: Runs, paths: _Paths, kept: Callable[[str], bool] | None = None
) -> dict[str, frozenset]:
    """Each test file the entry runs, with its node ids ({""} for the whole file); with KEPT (an installed entry: a
    tree file -> whether the install copies it), only the files of its folders the install copies.
    """
    out = {f: (n if n - {""} else frozenset({""})) for f, n in r.files.items()}
    for d in r.dirs:
        for t in paths.tests:
            if (
                t.startswith(d + "/")
                and not any(t == x or t.startswith(x + "/") for x in r.ignored)
                and (kept is None or kept(t))
            ):
                out.setdefault(t, frozenset({""}))
    return out


def installed(installs, paths: _Paths) -> Callable[[str], bool]:
    """Whether an install copies a tree file: a file an install(FILES) or install(PROGRAMS) rule of INSTALLS names is
    copied; a file under the folders of install(DIRECTORY) rules is copied when one of them copies it; a file under
    none is taken as copied (another rule may install it).
    """
    rules, named = [], set()
    for rule in installs:
        near = posixpath.dirname(rule.path)
        for d in rule.dirs:
            got = paths.resolve(d, near, "dir") if "${" in d else d
            if got:
                rules.append((got, rule))
        named |= {
            paths.resolve(f, near, "file") if "${" in f else f for f in rule.files
        }

    def kept(f: str) -> bool:
        if f in named:
            return True
        verdicts = [
            r.copies(f[len(d) + 1 :], "/" + f)
            for d, r in rules
            if f.startswith(d + "/")
        ]
        return not verdicts or any(verdicts)

    return kept


def _literals(expr: str | None) -> set[tuple[bool, str]]:
    """The literals of a -m or -k expression's top-level conjunction: (True, name) or (False, name) for `not name`."""
    if not expr:
        return set()
    parts, depth, cur = [], 0, ""
    for word in re.split(r"(\s+|\(|\))", expr):
        depth += word.count("(") - word.count(")")
        if depth == 0 and word.strip() == "and":
            parts.append(cur)
            cur = ""
        else:
            cur += word
    parts.append(cur)
    out = set()
    for p in parts:
        p = p.strip()
        while p.startswith("(") and p.endswith(")"):
            p = p[1:-1].strip()
        neg = p.startswith("not ")
        name = p[4:].strip() if neg else p
        if re.fullmatch(r"[\w.\[\]-]+", name):
            out.add((not neg, name))
    return out


def _norm(cond: str) -> str:
    c = re.sub(r"\s+", " ", cond).strip()
    while c.startswith("(") and c.endswith(")"):
        c = c[1:-1].strip()
    return c


def _exclusive(a: tuple, b: tuple) -> bool:
    """Conditions that cannot hold together: one holds X, the other NOT X."""
    na, nb = {_norm(x) for x in a}, {_norm(x) for x in b}
    for x in na:
        if x.startswith("NOT ") and _norm(x[4:]) in nb:
            return True
    for x in nb:
        if x.startswith("NOT ") and _norm(x[4:]) in na:
            return True
    return False


def _split(a: cmake_tests.Entry, ra: Runs, b: cmake_tests.Entry, rb: Runs) -> bool:
    """Something splits the two entries' tests between them."""
    if _exclusive(a.conditions, b.conditions):
        return True
    for x, y in ((ra.markers, rb.markers), (ra.keyword, rb.keyword)):
        la, lb = _literals(x), _literals(y)
        if any((not pos, name) in lb for pos, name in la):
            return True
    return False


class Unit(NamedTuple):
    """One test a file holds: its class ("" for a module-level function), its function ("" for a class whose tests it
    inherits) and the marks it carries (its own, its class's, its module's)."""

    cls: str
    func: str
    marks: frozenset


def _mark_names(x) -> set[str]:
    """The mark names an expression applies: `pytest.mark.a`, `mark.a(...)`, or a list or tuple of them."""
    if isinstance(x, (ast.List, ast.Tuple)):
        return {m for y in x.elts for m in _mark_names(y)}
    if isinstance(x, ast.Call):
        x = x.func
    if isinstance(x, ast.Attribute) and (
        (isinstance(x.value, ast.Attribute) and x.value.attr == "mark")
        or (isinstance(x.value, ast.Name) and x.value.id == "mark")
    ):
        return {x.attr}
    return set()


def _assigned_marks(body: list) -> set[str]:
    """The marks a body's `pytestmark = ...` applies."""
    out: set[str] = set()
    for s in body:
        targets = (
            s.targets
            if isinstance(s, ast.Assign)
            else [s.target] if isinstance(s, ast.AnnAssign) else []
        )
        if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
            out |= _mark_names(s.value)
    return out


def _decorated(node) -> set[str]:
    return {m for d in node.decorator_list for m in _mark_names(d)}


def file_tests(text: str | None) -> list[Unit] | None:
    """The tests of a Python test file, with their marks; None when TEXT is none or no Python."""
    if not text:
        return None
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    module = _assigned_marks(tree.body)
    units: list[Unit] = []
    funcs = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, funcs) and node.name.startswith("test"):
            units.append(Unit("", node.name, frozenset(module | _decorated(node))))
        elif isinstance(node, ast.ClassDef) and (
            node.name.startswith("Test")
            or any(
                (getattr(b, "id", None) or getattr(b, "attr", "")).endswith("TestCase")
                for b in node.bases
            )
        ):
            marks = module | _decorated(node) | _assigned_marks(node.body)
            methods = [
                m
                for m in node.body
                if isinstance(m, funcs) and m.name.startswith("test")
            ]
            units += [
                Unit(node.name, m.name, frozenset(marks | _decorated(m)))
                for m in methods
            ] or [Unit(node.name, "", frozenset(marks))]
    return units


_TOKEN = re.compile(r"\(|\)|[^\s()]+")


def evaluate(expr: str | None, match: Callable[[str], bool]) -> bool | None:
    """A -m or -k expression (`and`, `or`, `not`, parentheses, names) with each name's truth from MATCH; True for no
    expression, None for one this reader does not parse (a mark's arguments, say)."""
    if not expr or not expr.strip():
        return True
    tokens, pos = _TOKEN.findall(expr), 0

    def take() -> str | None:
        nonlocal pos
        pos += 1
        return tokens[pos - 1] if pos <= len(tokens) else None

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def either() -> bool:
        v = both()
        while peek() == "or":
            take()
            v = both() or v
        return v

    def both() -> bool:
        v = negated()
        while peek() == "and":
            take()
            v = negated() and v
        return v

    def negated() -> bool:
        t = take()
        if t == "not":
            return not negated()
        if t == "(":
            v = either()
            if take() != ")":
                raise ValueError("no closing parenthesis")
            return v
        if t is None or t in ("and", "or", ")") or peek() == "(":
            raise ValueError(f"unexpected {t!r}")
        return match(t)

    try:
        v = either()
    except ValueError:
        return None
    return v if pos == len(tokens) else None


def _names_unit(node: str, u: Unit) -> bool:
    """A node id (`TestA`, `TestA::test_m`, `test_f[p]`) names test U."""
    parts = [re.sub(r"\[.*\]$", "", p) for p in node.split("::") if p]
    if not parts:
        return True
    if len(parts) == 1:
        return u.cls == parts[0] or (not u.cls and u.func == parts[0])
    return u.cls == parts[0] and (not u.func or u.func == parts[1])


def _selects(r: Runs, nodes: frozenset, u: Unit, path: str) -> bool:
    """The entry (R, with NODES of file PATH) runs test U: a node id names it (or none is given), no --deselect names
    it, and its -m and -k expressions select it (an expression this reader does not parse selects every test).
    """
    if "" not in nodes and not any(_names_unit(n, u) for n in nodes):
        return False
    if any(f == path and _names_unit(n, u) for f, n in r.dropped):
        return False
    names = [x.lower() for x in (posixpath.basename(path), u.cls, u.func) if x]
    by_mark = evaluate(r.markers, lambda name: name in u.marks)
    by_word = evaluate(
        r.keyword,
        lambda word: word in u.marks or any(word.lower() in x for x in names),
    )
    return by_mark is not False and by_word is not False


def _selective(
    ra: Runs, na: frozenset, rb: Runs, nb: frozenset, path: str = ""
) -> bool:
    """One of two entries picks among the tests of file PATH (node ids, a -m or -k expression, a --deselect): not both
    run it whole."""
    return (
        not ("" in na and "" in nb)
        or any((ra.markers, ra.keyword, rb.markers, rb.keyword))
        or any(f == path for f, _n in ra.dropped | rb.dropped)
    )


def _within(nodes: frozenset, dropped: set) -> bool:
    """Every node id of NODES (none of them the whole file) is one DROPPED names, or lies inside one."""
    return "" not in nodes and all(
        any(n == d or n.startswith(d + "::") or n.startswith(d + "[") for d in dropped)
        for n in nodes
    )


def _shared(
    ra: Runs, na: frozenset, rb: Runs, nb: frozenset, units, path: str
) -> list[str] | None:
    """The tests of file PATH two entries both run (NA, NB: the node ids each gives it; UNITS: its tests, file_tests):
    their names (`Class::test`) when one of the entries picks among them, [] when both run the file whole, None when
    they share no test. Without its tests read (UNITS none), the node ids and --deselect options alone decide.
    """
    if not units:
        da = {n for f, n in ra.dropped if f == path}
        db = {n for f, n in rb.dropped if f == path}
        if _within(nb, da) or _within(na, db):
            return None
        return [] if "" in na or "" in nb or na & nb else None
    if not _selective(ra, na, rb, nb, path):
        return []
    both = [
        "::".join(x for x in (u.cls, u.func) if x)
        for u in units
        if _selects(ra, na, u, path) and _selects(rb, nb, u, path)
    ]
    return both or None


def selected(r: Runs, nodes: frozenset, units, path: str) -> bool:
    """The entry (R, with NODES of file PATH) runs at least one of the file's tests (UNITS: file_tests); True when they
    are not read."""
    return not units or any(_selects(r, nodes, u, path) for u in units)


def _signature(e: cmake_tests.Entry) -> tuple:
    return (
        tuple(e.command),
        tuple(sorted(e.properties.items())),
        e.conditions,
    )


def _where(e: cmake_tests.Entry, K: str) -> str:
    path = e.path[len(K) + 1 :] if K and e.path.startswith(K + "/") else e.path
    return f"{path}:{e.line}"


def _short(path: str, K: str) -> str:
    return path[len(K) + 1 :] if K and path.startswith(K + "/") else path


def scan_at(trees, rev: str, forced: dict | None = None) -> cmake_tests.Scan:
    """Every entry, and every install(DIRECTORY) rule, of the CMake files under the watched folder at REV; with FORCED,
    as the configuration it names registers them (cmake_tests.scan)."""
    paths = [p for p in trees.files(rev) if CMAKE_FILE.search(p)]
    texts = trees.texts(rev, paths)
    return cmake_tests.scan({p: t for p, t in texts.items() if t}, forced)


def entries_at(trees, rev: str) -> list[cmake_tests.Entry]:
    """Every entry the CMake files under the watched folder register at REV."""
    return scan_at(trees, rev).entries


def touched(head: list, base: list) -> set[tuple[str, bool]]:
    """The entries (name, generated) the head registers that the merge base does not, or registers differently."""
    was: dict[tuple, set] = {}
    for e in base:
        was.setdefault((e.name, e.generated), set()).add(_signature(e))
    return {
        (e.name, e.generated)
        for e in head
        if _signature(e) not in was.get((e.name, e.generated), set())
    }


def _traits(e: cmake_tests.Entry) -> set[str]:
    """What an entry does that a convention may name: "set P" (it sets the property P), "P from a variable" (P's value
    holds a variable), "runs with ${V}" (its command holds the variable V as an argument of its own).
    """
    out = set()
    for p, v in e.properties.items():
        out.add(f"set {p}")
        if _REF.search(v):
            out.add(f"{p} from a variable")
    for t in e.command[1:]:
        if _REF.fullmatch(t):
            out.add(f"runs with {t}")
    return out


def _conventions(kind: list[cmake_tests.Entry]) -> dict[str, tuple[int, int]]:
    """The traits most entries of KIND hold: trait -> (holders, entries)."""
    counts: dict[str, int] = {}
    for e in kind:
        for t in _traits(e):
            counts[t] = counts.get(t, 0) + 1
    return {
        t: (c, len(kind))
        for t, c in counts.items()
        if c >= CONVENTION_MIN and c >= CONVENTION_SHARE * len(kind)
    }


def _lack(e: cmake_tests.Entry, trait: str, c: int, n: int, whose: str) -> str:
    """How an entry that lacks TRAIT reads, beside the C of N entries (WHOSE) that hold it."""
    if trait.endswith(" from a variable"):
        prop = trait[: -len(" from a variable")]
        return f"{prop} is {e.properties.get(prop, '')}, where {c} of {n} {whose} take it from a variable"
    if trait.startswith("set "):
        return f"no {trait[4:]}, which {c} of {n} {whose} set"
    return f"no {trait[len('runs with '):]}, which {c} of {n} {whose} run with"


def _program(e: cmake_tests.Entry) -> str:
    """What an entry runs, for its kind: its program, or for a Python interpreter the module (`-m pytest`) or the script
    it runs, each a program of its own."""
    if not e.command or not _interpreter(e.command[0]):
        return e.command[0] if e.command else ""
    args = e.command[1:]
    if args[:1] == ["-m"]:
        return " ".join(e.command[:3])
    return " ".join([e.command[0], *[a for a in args if not a.startswith("-")][:1]])


def _convention_facts(entries: list, mine: set) -> list[tuple]:
    kinds: dict[tuple, list] = {}
    for e in entries:
        if (e.name, e.generated) in mine:
            continue
        launcher = _program(e)
        kinds.setdefault((e.generated, launcher, None), []).append(e)
        for label in e.labels:
            kinds.setdefault((e.generated, launcher, label), []).append(e)
    out = []
    for e in entries:
        if (e.name, e.generated) not in mine:
            continue
        launcher = _program(e)
        have, seen = _traits(e), set()
        for label in [None] + e.labels:
            peers = kinds.get((e.generated, launcher, label), [])
            for t, (c, n) in sorted(_conventions(peers).items()):
                if t in have or t in seen:
                    continue
                if (
                    t.endswith(" from a variable")
                    and f"set {t.split(' ')[0]}" not in have
                ):
                    continue  # the missing property itself is reported
                whose = f"entries labelled {label}" if label else "entries of its kind"
                seen.add(t)
                out.append(("convention", e, None, (t, _lack(e, t, c, n, whose))))
    return out


def _facts(
    entries: list,
    mine: set,
    paths: _Paths,
    read_tests: Callable[[list[str]], dict] = lambda _paths: {},
    kept: Callable[[str], bool] | None = None,
    rescan: Callable[[dict], list] | None = None,
) -> tuple[list[tuple], dict, dict]:
    """The registration problems of the entries MINE names among ENTRIES (one tree's, read against that tree's files
    PATHS; READ_TESTS(paths): each test file's tests, file_tests, read in one go; KEPT: whether the tree's install
    copies a file, for the entries an install's CTestTestfile holds; RESCAN(forced): the same tree's entries as the
    configuration FORCED names registers them, which confirms a file that runs nowhere where a condition fails), as
    facts (rule, entry, the other entry of a pair or None, detail) in the order they are reported; each entry's test
    files (id(entry) -> _covered); and what each entry runs (id(entry) -> Runs).
    """
    runs = {id(e): _runs(e, paths) for e in entries}
    covered = {
        id(e): _covered(runs[id(e)], paths, kept if e.generated else None)
        for e in entries
    }
    ours = [e for e in entries if (e.name, e.generated) in mine]
    out: list[tuple] = []
    pairs = []  # runs twice: the files two entries both run, then the tests both select
    for e in ours:
        for o in entries:
            if o is e or o.generated != e.generated:
                continue
            if (o.name, o.generated) in mine and (o.name, o.line) < (e.name, e.line):
                continue  # a pair of the PR's own entries is reported once
            if _split(e, runs[id(e)], o, runs[id(o)]):
                continue
            ce, co = covered[id(e)], covered[id(o)]
            pairs += [(e, o, f) for f in sorted(set(ce) & set(co))]
    tests = read_tests(
        sorted(
            {
                f
                for e, o, f in pairs
                if _selective(
                    runs[id(e)], covered[id(e)][f], runs[id(o)], covered[id(o)][f], f
                )
            }
        )
    )
    for e, o, f in pairs:
        both = _shared(
            runs[id(e)],
            covered[id(e)][f],
            runs[id(o)],
            covered[id(o)][f],
            tests.get(f),
            f,
        )
        if both is not None:
            out.append(("twice", e, o, (f, both)))
    for (
        e
    ) in (
        ours
    ):  # names a file the tree, or its install, lacks; quotes that reach the program
        out += [("missing", e, None, m) for m in runs[id(e)].missing]
        if e.generated and kept is not None:
            out += [
                ("uninstalled", e, None, f)
                for f in sorted(runs[id(e)].files)
                if not kept(f)
            ]
        out += [("quotes", e, None, a) for a in e.command if '"' in a][:1]
    out += _convention_facts(entries, mine)
    # condition -> the tree where it fails, and what its entries run
    failing: dict[str, tuple[list, dict]] = {}

    def left_out(cond: str, e: cmake_tests.Entry, f: str) -> bool:
        """Whether, where COND fails, an entry of E's name still leaves F out and no entry runs it."""
        if cond not in failing:
            got = rescan({cond: False})
            failing[cond] = (got, {id(o): _runs(o, paths) for o in got})
        got, did = failing[cond]
        kin = [o for o in got if o.generated == e.generated]
        leaves = any(o.name == e.name and f in did[id(o)].ignored for o in kin)
        return leaves and not any(
            f in _covered(did[id(o)], paths, kept if o.generated else None) for o in kin
        )

    for e in ours:  # runs nowhere in a configuration
        where = {_norm(c) for c in e.conditions}
        for f in sorted(runs[id(e)].ignored):
            runners = [
                o for o in entries if o.generated == e.generated and f in covered[id(o)]
            ]
            if not runners or any(
                {_norm(c) for c in o.conditions} <= where for o in runners
            ):
                continue  # none runs it, or one runs it wherever this entry runs
            if any(
                _exclusive(a.conditions, b.conditions) for a in runners for b in runners
            ):
                continue
            conds = sorted({c for o in runners for c in o.conditions})
            if rescan is not None and not any(
                left_out(c, e, f) for c in conds if _norm(c) not in where
            ):
                continue  # where the runners' conditions fail, this entry runs it again
            out.append(("nowhere", e, None, (f, [o.name for o in runners], conds)))
    return out, covered, runs


def _key(fact: tuple) -> tuple:
    """A fact without its lines: the same problem in another tree has the same key."""
    rule, e, o, detail = fact
    names = (e.name,) if o is None else tuple(sorted((e.name, o.name)))
    return (
        rule,
        e.generated,
        names,
        detail[0] if isinstance(detail, tuple) else detail,
    )


def _items(facts: list[tuple], K: str) -> list[dict]:
    """The items of FACTS: a pair's files, and an entry's conventions, are one item."""
    groups: dict[tuple, tuple] = {}
    for rule, e, o, d in facts:
        one = rule in ("twice", "convention")
        key = (rule, id(e), id(o)) if one else (rule, id(e), _key((rule, e, o, d)))
        groups.setdefault(key, (rule, e, o, []))[3].append(d)
    items = []
    for rule, e, o, ds in groups.values():
        more = ""
        if rule == "twice":
            # What a develop merge can change while the PR does not (the other entry's place, how many files the
            # two share, the tests both select) is the item's "more", which the carry leaves out.
            f, both = ds[0]
            what = f"{e.name} runs {_short(f, K)}, which {o.name} also runs: CI runs it twice"
            parts = [f"{o.name} at {_where(o, K)}"]
            if len(ds) > 1:
                parts.append(f"and {len(ds) - 1} more file{'s' * (len(ds) > 2)}")
            if both:
                parts.append(
                    f"both select {both[0]}"
                    + (f" and {len(both) - 1} more" if len(both) > 1 else "")
                )
            more = f"({'; '.join(parts)})"
        elif rule == "missing":
            what = f"{e.name} runs {ds[0]}, which the merged tree does not have"
        elif rule == "uninstalled":
            what = f"{e.name} runs {_short(ds[0], K)}, which the install leaves out"
        elif rule == "quotes":
            what = f"{e.name}: the argument {ds[0]} keeps its quotes, so the program gets them"
        elif rule == "convention":
            what = f"{e.name}: " + "; ".join(text for _trait, text in ds)
        else:
            f, runners, conds = ds[0]
            what = (
                f"{e.name} leaves out {_short(f, K)}, which only {', '.join(runners)} runs, under "
                f"{' and '.join(conds)}: no entry runs it otherwise"
            )
        items.append(
            {"at": _where(e, K), "what": what, **({"more": more} if more else {})}
        )
    return items


class _Landing(NamedTuple):
    entries: list
    files: list
    rev_of: Callable[[str], str]  # the revision a file of it is read at
    guessed: set  # the PR's entries whose landing is a guess
    installs: list


def _landing(
    trees,
    scan: Callable[[str], cmake_tests.Scan],
    mine: set,
) -> _Landing:
    """The tree the PR lands in (SCAN(rev): a revision's entries and install rules): the merged tree; or, when there is
    no merge and the base branch moved on, its tip with the PR's entries in place of its own and without the ones the PR
    removes (a file the PR changes is read at the head, and its install rules are the head's), where a PR's entry the
    base branch changed too is a guess (the merge fails, and its resolution may well differ); or the head.
    """
    head = scan(trees.head)
    if trees.merged != trees.head:
        merged = scan(trees.merged)
        entries = list(merged.entries)
        present = {(e.name, e.generated) for e in entries}
        entries += [
            e
            for e in head.entries
            if (e.name, e.generated) in mine and (e.name, e.generated) not in present
        ]
        return _Landing(
            entries,
            trees.files(trees.merged),
            lambda _path: trees.merged,
            set(),
            merged.installs,
        )
    if trees.tip == trees.mb:
        return _Landing(
            head.entries,
            trees.files(trees.head),
            lambda _path: trees.head,
            set(),
            head.installs,
        )
    base, tip = scan(trees.mb), scan(trees.tip)
    removed = {(e.name, e.generated) for e in base.entries} - {
        (e.name, e.generated) for e in head.entries
    }
    landed = [e for e in tip.entries if (e.name, e.generated) not in mine | removed] + [
        e for e in head.entries if (e.name, e.generated) in mine
    ]
    changed = {c["new"] or c["old"] for c in trees.changes}
    files = sorted(set(trees.files(trees.tip)) | set(trees.files(trees.head)))
    return _Landing(
        landed,
        files,
        lambda path: trees.head if path in changed else trees.tip,
        touched(tip.entries, base.entries) & mine,
        [i for i in tip.installs if i.path not in changed]
        + [i for i in head.installs if i.path in changed],
    )


def _reader(trees, rev_of: Callable[[str], str]) -> Callable[[list[str]], dict]:
    """READ_TESTS for _facts: each test file's tests (file_tests), its text read at REV_OF(path), one read per
    revision."""

    def read(paths: list[str]) -> dict:
        by_rev: dict[str, list[str]] = {}
        for p in paths:
            by_rev.setdefault(rev_of(p), []).append(p)
        return {
            p: file_tests(text)
            for rev, group in by_rev.items()
            for p, text in trees.texts(rev, group).items()
        }

    return read


def recorded(text: str | None, keyword: str = "") -> Callable[[str], bool]:
    """Whether a registry of tests no CI lane runs (TEXT) records a file (its path from the watched folder) as run by no
    CI entry: any quoted mention of it; with KEYWORD, a Python registry's call that names it (an argument, an item of a
    list argument, or of a list a module-level name holds) and sets KEYWORD=True. A registry KEYWORD cannot read
    records nothing."""
    if not text:
        return lambda _path: False
    if not keyword:
        return lambda path: bool(re.search(r"[\"']" + re.escape(path) + r"[\"']", text))
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return lambda _path: False
    lists = {
        t.id: s.value
        for s in tree.body
        if isinstance(s, ast.Assign) and isinstance(s.value, (ast.List, ast.Tuple))
        for t in s.targets
        if isinstance(t, ast.Name)
    }
    whole: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not any(
            k.arg == keyword
            and isinstance(k.value, ast.Constant)
            and k.value.value is True
            for k in node.keywords
        ):
            continue
        for a in node.args:
            if isinstance(a, ast.Starred) and isinstance(a.value, ast.Name):
                a = lists.get(a.value.id, a)
            for c in a.elts if isinstance(a, (ast.List, ast.Tuple)) else [a]:
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    whole.add(c.value)
    return lambda path: path in whole


RUN_RULES = (
    "twice",
    "missing",
    "uninstalled",
    "quotes",
    "nowhere",
)  # the rules a problem the base has too is a lead for
GUESS_RULES = ("twice", "convention", "nowhere")  # the rules that read other entries
KNOWN = " (the base has it too: not the PR's)"
GUESS = " (the base branch changed this entry too and the merge fails: how it lands is a guess)"


def check(trees, data: dict) -> list[dict]:
    K = trees.K
    if not any(
        CMAKE_FILE.search(c["new"] or c["old"] or "")
        and (c["new"] or c["old"] or "").startswith(K + "/")
        for c in trees.changes
    ):
        return []
    scans: dict[tuple, cmake_tests.Scan] = {}

    def scan(rev: str, forced: dict | None = None) -> cmake_tests.Scan:
        """REV's entries and install rules (scan_at, with FORCED), read once."""
        key = (rev, tuple(sorted((forced or {}).items())))
        if key not in scans:
            scans[key] = scan_at(trees, rev, forced)
        return scans[key]

    base, head = scan(trees.mb), scan(trees.head)
    mine = touched(head.entries, base.entries)
    if not mine:
        return []
    moved = trees.tip != trees.mb
    tip = scan(trees.tip) if moved else base
    land = _landing(trees, scan, mine)
    merged, registry_rev, guessed = land.entries, land.rev_of, land.guessed
    paths = _Paths(land.files)
    read_tests = _reader(trees, registry_rev)
    facts, covered, runs = _facts(
        merged,
        mine,
        paths,
        read_tests,
        installed(land.installs, paths),
        lambda forced: _landing(trees, lambda rev: scan(rev, forced), mine).entries,
    )
    before: set = set()
    had: list = []
    for rev, at in [(trees.mb, base)] + ([(trees.tip, tip)] if moved else []):
        # a problem the merge base, or the base branch's tip, has is not the PR's
        at_paths = _Paths(trees.files(rev))
        old, old_covered, _runs_then = _facts(
            at.entries,
            mine,
            at_paths,
            _reader(trees, lambda _p, rev=rev: rev),
            installed(at.installs, at_paths),
            lambda forced, rev=rev: scan(rev, forced).entries,
        )
        had += old
        before |= {f for files in old_covered.values() for f in files}
    known = {_key(f) for f in had}

    def guess(fact: tuple) -> bool:
        rule, e, o, _detail = fact
        return (
            (e.name, e.generated) in guessed
            and rule in GUESS_RULES
            and (o is None or (o.name, o.generated) not in mine)
        )

    items = _items([f for f in facts if _key(f) not in known and not guess(f)], K)
    leads = [
        dict(x, what=x["what"] + KNOWN, lead=True)
        for x in _items([f for f in facts if _key(f) in known and f[0] in RUN_RULES], K)
    ] + [
        dict(x, what=x["what"] + GUESS, lead=True)
        for x in _items([f for f in facts if _key(f) not in known and guess(f)], K)
    ]
    return (
        items
        + _stale_records(trees, data, land, mine, covered, runs, before, read_tests)
        + leads
    )


def _stale_records(
    trees, data: dict, land: _Landing, mine: set, covered, runs, before: set, read_tests
) -> list[dict]:
    """Enrolled but recorded as not run: a test file a pull-request CI entry of the PR's (one that carries none of the
    scheduled_labels) runs, at least one of its tests, while a registry of tests no CI lane runs (pending_registries)
    still records the whole file; not one a base entry ran already."""
    K = trees.K
    registries = [r for r in data.get("pending_registries") or () if r]
    if not registries:
        return []
    scheduled = {x for x in data.get("scheduled_labels") or () if x}
    records = {
        r: recorded(trees.text(land.rev_of(r), r), data.get("pending_whole_file") or "")
        for r in registries
    }
    found = []
    for e in land.entries:
        if (e.name, e.generated) not in mine or scheduled & set(e.labels):
            continue
        for r, has in records.items():
            named = [
                f
                for f in sorted(covered[id(e)])
                if f not in before and has(_short(f, K))
            ]
            if named:
                found.append((e, r, named))
    tests = read_tests(sorted({f for _e, _r, named in found for f in named}))
    items = []
    for e, r, named in found:
        named = [
            _short(f, K)
            for f in named
            if selected(runs[id(e)], covered[id(e)][f], tests.get(f), f)
        ]
        if named:
            more = f" (+{len(named) - 1} more)" if len(named) > 1 else ""
            items.append(
                {
                    "at": _where(e, K),
                    "what": f"{e.name} enrols {named[0]}{more}, which {_short(r, K)} still records as "
                    "run by no CI entry",
                }
            )
    return items
