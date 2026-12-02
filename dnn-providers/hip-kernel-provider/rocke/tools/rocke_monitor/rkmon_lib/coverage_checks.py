# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Coverage checks on a PR's diff: changes that let a test, or a CI run, pass without checking what it says it checks.
Each is a peer check of the review's checks: rkmon_lib/peer_checks.py registers them (CHECKS, KEYS, VALUES_ONLY,
LINE_CHECKS below), runs them and reports them. Git reads only.

Flags:
- hiddenskips: skips that hide checks, in the Python test code the PR adds or changes (tests, conftest.py and test
  helpers, whose calls are followed HOPS deep into the test helpers they import):
  - an import-or-skip (in the function, or first thing in a helper it calls) before a check that has a skip of its own
    on another condition: where the module does not import, the first skip takes that check with it;
  - a test that can skip at the head (a skip mark, a skip in it, in a helper it calls or in a fixture it asks for) and
    could not at the merge base (nor through a resource mark, such as a GPU's, which a conftest.py hook may skip on): a
    lane where that skip fires drops the checks the test ran there. A skip through a strict gate (below), or inside a
    loop over what the environment offers (`for engine in available_engines()`), is no way to skip here; a test whose
    module or class can skip as a whole (a skip at module level, in pytestmark or in a fixture every test gets) is
    spared;
  - a skip in a function that also calls one of the repository's strict gates (strict_gates: functions that fail
    rather than skip where the repository requires their tools): there the skip passes the test unchecked;
  - a test's loop that continues, or skips, past a case whose own collection is empty (the case itself, an attribute
    or item of it, or a name the loop assigns one of those to), with no allowlist of the cases that may be empty: such
    a case passes unchecked;
- ciworkflow: CI changes that let a failure pass unseen:
  - a test run that retries failing tests until they pass (`--repeat until-pass`, `--reruns`, a flaky mark, or an
    action around a test command whose name says it retries or whose input asks for more attempts, `attempts: 3`), in
    a file that reports no first-attempt failure;
  - a build flag changed (ci_reuse: flags) while CI keeps reusing the results of the run a file pins (ci_reuse: file
    and pin) and the PR leaves that pin as it is;
  - a workflow's report, log or lint step that runs only when every step before it succeeds (no `if:` on always(),
    !cancelled(), failure() or a step's outcome), where the PR adds it, or adds a step before it that can fail;
- toolbaselines: a removed exit or skip under a condition on the compiler's identity (its build, flavor, provenance or
  version), in a file that compares with committed output, and a removed test of such a skip: the comparison then runs
  on whatever compiler CI installs, and a toolchain change alone (a nightly or unpinned compiler) turns it red.
Leads (never flags):
- resultcounts: a result that a test the PR adds or changes asserts on (an attribute of it in an assert or a check
  call), whose class (the return annotation of the function that made it, a class of the repository named as a
  result: `*Result`, `*Verdict`, `*Report`, ...) has int counts (`invalid_count`, `n_*`, `num_*`) that the test never
  asserts: NaN or out-of-range outputs that such a count records pass unseen. When the function that makes the result
  (or one whose result it returns) folds counts into a field (`if invalid_count: violations.append(...)`), those
  counts are the outcomes, and a test that requires the field empty or reads its contents (`not r.violations`,
  `"invalid" in r.violations`) asserts them; `assert r.violations` alone does not. Whether a count should be zero is
  the verifier's call.
"""
from __future__ import annotations

import ast
import re
import typing

from . import gitops
from .pr_lines import (
    DATA,
    FUNCTIONS,
    PY_TEST,
    changed,
    def_span,
    file_texts,
    is_comment,
    is_doc,
    item,
    more,
    old_path,
    parse_py,
    py_functions,
    rel_path,
)

# check -> (status tag, status key, section title, lead)
CHECKS = {
    "hiddenskips": (
        "HIDDENSKIPS",
        "hiddenskips",
        "Skips that hide the checks of a test",
        False,
    ),
    "ciworkflow": (
        "CIWORKFLOW",
        "ciworkflow",
        "CI changes that let a failure pass unseen (retries, reused results, report steps)",
        False,
    ),
    "toolbaselines": (
        "TOOLBASELINES",
        "toolbaselines",
        "Removed skips on a different compiler before a comparison with committed output",
        False,
    ),
    "resultcounts": (
        "RESULTCOUNTS",
        "resultcounts",
        "Lead, never a flag: results a test asserts on whose counts it never asserts",
        True,
    ),
}
# check -> the package keys it reads, by their names in the section peer_checks (registry.PACKAGE_KEYS describes each).
KEYS = {"hiddenskips": ("strict_gates",), "ciworkflow": ("ci_reuse",)}
# The checks that are their values alone: none here; a blank key turns off the one rule that reads it.
VALUES_ONLY: tuple[str, ...] = ()


# --- hiddenskips: skips that hide checks ------------------------------------------------------------------------------

# How deep the rules follow calls: a test's helper, that helper's helper, and so on.
HOPS = 4
# The files whose functions the rules read and follow: tests, conftest.py and test helpers.
FOLLOW = re.compile(
    r"(^|/)(tests?|testing|test_?utils?|test_?helpers?)/|(^|/)test[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$"
)
SKIP_MARK = re.compile(r"(?:^|\.)(?:skip|skipif|skipIf|skipUnless)$")
# A mark of a test that needs a resource, which a conftest.py hook may skip on: a GPU, a device, memory, a slow lane.
RESOURCE_MARK = re.compile(
    r"(?i)^pytest\.mark\.(?:\w*(?:gpu|cuda|hip|rocm|device|hardware|slow|large|memory)\w*|requires\w*|needs\w*|gfx\w*)$"
)
SKIP_ERROR = re.compile(r"(?:^|\.)(?:SkipTest|Skipped)$|^pytest\.skip\.Exception$")
# A call that checks: its result is not used, and its name says it asserts.
CHECK_CALL = re.compile(r"(?i)^_?(?:assert|check|expect|verify|validate|require)")
# Names of flags, not collections: `if not supported: continue` skips a case on purpose.
BOOLISH = re.compile(
    r"(?i)^(?:is|has|can|should|supports?|use|uses|enabled?|enables|allowed|ok|valid|match(?:es|ed)?|found|ready|"
    r"done|want\w*|need\w*|skip\w*)(?:_|$)|_(?:ok|enabled|supported|valid|ready|allowed)$"
)
# Words of an allowlist of the cases that may be empty.
EMPTY_OK = re.compile(
    r"(?i)allow|known|expect|exempt|waive|pending|quarantin|skip(?:ped)?_?(?:list|set|cases|ok)"
)
RECORDS = ("append", "add", "extend", "update")
# A call that lists what the environment offers (`available_engines()`): a loop over it reaches only what is there.
OFFERED = re.compile(
    r"(?i)(?:^|\.)_?(?:available|supported|installed|enabled|present)\w*$"
)
NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _dotted(node: ast.AST) -> str:
    """A name chain as written (`pytest.mark.skipif`, `self.check`), a call's for a call; '' when it is not one."""
    if isinstance(node, ast.Call):
        node = node.func
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ""
    parts.append(node.id)
    return ".".join(reversed(parts))


def _skip(node: ast.AST) -> str | None:
    """What NODE skips on when it is a skip: the module of an import-or-skip that names one, '' for any other skip
    (pytest.skip, skipTest, raise SkipTest); None when it is no skip."""
    if isinstance(node, ast.Raise):
        return (
            ""
            if node.exc is not None and SKIP_ERROR.search(_dotted(node.exc))
            else None
        )
    if not isinstance(node, ast.Call):
        return None
    name = _dotted(node.func)
    if name.rsplit(".", 1)[-1] == "importorskip":
        arg = node.args[0] if node.args else None
        return (
            arg.value
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            else ""
        )
    if name == "pytest.skip" or name.endswith(".skipTest"):
        return ""
    return None


def _walk(nodes):
    """Every node under NODES, the bodies of nested functions and classes aside (lambdas are read)."""
    todo = list(nodes)
    while todo:
        n = todo.pop()
        yield n
        todo += [c for c in ast.iter_child_nodes(n) if not isinstance(c, NESTED)]


def _top_call(st: ast.stmt) -> ast.Call | None:
    """The call a statement makes as a whole (`f(...)`, `x = f(...)`, `return f(...)`); None for any other."""
    value = (
        st.value
        if isinstance(st, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return))
        else None
    )
    if isinstance(value, ast.Await):
        value = value.value
    return value if isinstance(value, ast.Call) else None


def _may_return(st: ast.stmt) -> bool:
    """Whether the function may return at or inside ST, so that what follows it may not run."""
    return any(isinstance(n, ast.Return) for n in _walk([st]))


def _shared(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _find(tree: ast.Module, name: str, cls_name: str | None):
    """(function, its class) of a module by its name and its class's name; (None, None) when it has none."""
    for fn, cls in py_functions(tree):
        if fn.name == name and (cls.name if cls else None) == cls_name:
            return fn, cls
    return None, None


class _Code:
    """One commit's Python as the skip rules read it: files' trees and top-level names, the function a call runs, and
    how a function can skip (memoized). A module name stands for the repository's file whose path ends in the module's
    path, the one nearest the file that imports it. GATES: the repository's strict gates, whose skips the run's policy
    decides (no way to skip for skip_way)."""

    def __init__(self, repo: str, rev: str, gates=()):
        self.repo, self.rev, self.gates = repo, rev, frozenset(gates)
        self._trees: dict[str, ast.Module | None] = {}
        self._names: dict[str, dict] = {}
        self._listed: dict[str, dict[str, list[str]]] = {}
        self._memo: dict = {}

    def read(self, paths) -> None:
        """Read the files of PATHS not read yet, in one git read."""
        todo = [p for p in dict.fromkeys(paths) if p not in self._trees]
        if todo:
            for p, src in file_texts(self.repo, self.rev, todo).items():
                self._trees[p] = parse_py(src) if src is not None else None

    def tree(self, path: str) -> ast.Module | None:
        self.read([path])
        return self._trees[path]

    def names(self, path: str) -> dict[str, tuple]:
        """A file's top-level names: ("def", node) for a function or class it defines, ("from", module, name, level)
        for a name it imports from a module, ("module", module, level) for a module it imports whole, ("set", value)
        for a name it assigns a value."""
        if path not in self._names:
            out: dict[str, tuple] = {}
            tree = self.tree(path)
            for node in tree.body if tree else ():
                if isinstance(node, NESTED):
                    out[node.name] = ("def", node)
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        out[a.asname or a.name] = (
                            "from",
                            node.module or "",
                            a.name,
                            node.level,
                        )
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        name = a.asname or a.name.split(".")[0]
                        out[name] = ("module", a.name if a.asname else name, 0)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
                    targets = (
                        node.targets if isinstance(node, ast.Assign) else [node.target]
                    )
                    for t in targets:
                        if isinstance(t, ast.Name):
                            out[t.id] = ("set", node.value)
            self._names[path] = out
        return self._names[path]

    def _listing(self, top: str) -> dict[str, list[str]]:
        """The Python files under the folder TOP ('' for the whole tree), by file name, read from the commit's trees
        alone (no blob)."""
        if top not in self._listed:
            raw = gitops.git(
                self.repo,
                "-c",
                "core.quotepath=false",
                "ls-tree",
                "-r",
                "--name-only",
                "-z",
                self.rev,
                "--",
                top or ".",
                lazy=False,
            )
            by: dict[str, list[str]] = {}
            for p in raw.split("\0"):
                if p.endswith(".py"):
                    by.setdefault(p.rsplit("/", 1)[-1], []).append(p)
            self._listed[top] = by
        return self._listed[top]

    def module_file(self, importer: str, module: str, level: int) -> str | None:
        """The file of a module IMPORTER imports (LEVEL dots before its name for a relative import), when the
        repository has it."""
        parts = [p for p in module.split(".") if p]
        listing = self._listing(importer.split("/", 1)[0] if "/" in importer else "")
        if level:
            base = importer.split("/")[:-1]
            base = base[: len(base) - level + 1] if level > 1 else base
            for cand in (
                "/".join(base + parts) + ".py",
                "/".join(base + parts + ["__init__.py"]),
            ):
                if cand in listing.get(cand.rsplit("/", 1)[-1], ()):
                    return cand
            return None
        if not parts:
            return None
        found = [
            p
            for tail in ("/".join(parts) + ".py", "/".join(parts + ["__init__.py"]))
            for p in listing.get(tail.rsplit("/", 1)[-1], ())
            if p == tail or p.endswith("/" + tail)
        ]
        here = importer.split("/")
        return (
            max(found, key=lambda p: (_shared(p.split("/"), here), -len(p)))
            if found
            else None
        )

    def defined(
        self, path: str, name: str, hops: int = 2
    ) -> tuple[str, ast.AST] | None:
        """(file, node) of the function or class a top-level NAME of PATH stands for: one PATH defines, or one it
        imports from a module of the repository (any file), through HOPS re-exports."""
        got = self.names(path).get(name)
        if got and got[0] == "def":
            return path, got[1]
        if got and got[0] == "from" and hops:
            target = self.module_file(path, got[1], got[3])
            if target:
                return self.defined(target, got[2], hops - 1)
        return None

    def _bound(self, path: str, got: tuple | None, hops: int = 2) -> tuple | None:
        """(file, function, None) a top-level name of PATH stands for: a function PATH defines, or one it imports from
        a test helper (FOLLOW), through HOPS re-exports."""
        if not got:
            return None
        if got[0] == "def":
            return (path, got[1], None) if isinstance(got[1], FUNCTIONS) else None
        if got[0] == "from" and hops:
            target = self.module_file(path, got[1], got[3])
            if target and FOLLOW.search(target):
                return self._bound(target, self.names(target).get(got[2]), hops - 1)
        return None

    def callee(self, path: str, call: ast.Call, cls: ast.ClassDef | None):
        """(file, function, its class or None) that CALL in PATH runs, when the rules may follow it: a function of PATH,
        a method of CLS called through self, or a function of a test helper (FOLLOW) that PATH imports.
        """
        f = call.func
        if isinstance(f, ast.Name):
            return self._bound(path, self.names(path).get(f.id))
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)):
            return None
        if f.value.id in ("self", "cls"):
            for n in cls.body if cls is not None else ():
                if isinstance(n, FUNCTIONS) and n.name == f.attr:
                    return path, n, cls
            return None
        got = self.names(path).get(f.value.id)
        if got and got[0] == "module":
            target = self.module_file(path, got[1], got[2])
        elif got and got[0] == "from":
            target = self.module_file(
                path, f"{got[1]}.{got[2]}" if got[1] else got[2], got[3]
            )
        else:
            return None
        if target and FOLLOW.search(target):
            return self._bound(target, self.names(target).get(f.attr), 1)
        return None

    def first_skips(self, path: str, fn, cls, hops: int = HOPS) -> dict[str, str]:
        """module -> through: the modules FN import-or-skips before it can return (in its top-level statements up to
        the first that may return, or first thing in the functions they call as a whole, HOPS deep); through: the
        functions on the way, joined by arrows."""
        key = ("first", path, fn.lineno, hops)
        if key not in self._memo:
            self._memo[key] = {}
            out: dict[str, str] = {}
            for st in fn.body:
                call = _top_call(st)
                m = _skip(call) if call is not None else None
                if m:
                    out.setdefault(m, fn.name)
                elif call is not None and m is None and hops:
                    got = self.callee(path, call, cls)
                    for mod, how in (
                        self.first_skips(*got, hops - 1).items() if got else ()
                    ):
                        out.setdefault(mod, f"{fn.name} → {how}")
                if _may_return(st):
                    break
            self._memo[key] = out
        return self._memo[key]

    def own_skip(self, path: str, fn, cls, hops: int = HOPS) -> str | None:
        """How FN can skip before it can return, through: a skip in a top-level statement (up to the first that may
        return), under a condition or not, or one in a function such a statement calls (HOPS deep); None when none.
        """
        key = ("own", path, fn.lineno, hops)
        if key not in self._memo:
            self._memo[key] = None
            out = None
            for st in fn.body:
                for n in _walk([st]):
                    if _skip(n) is not None:
                        out = fn.name
                        break
                    got = (
                        self.callee(path, n, cls)
                        if hops and isinstance(n, ast.Call)
                        else None
                    )
                    how = got and (
                        self.own_skip(*got, hops - 1)
                        or next(iter(self.first_skips(*got, hops - 1).values()), None)
                    )
                    if how:
                        out = f"{fn.name} → {how}"
                        break
                if out or _may_return(st):
                    break
            self._memo[key] = out
        return self._memo[key]

    def mark(self, path: str, name: str, hops: int = 2) -> str:
        """The mark NAME stands for in PATH: NAME itself when dotted (`pytest.mark.skipif`); for a bare name, the mark
        PATH assigns to it at its top level, or the one a test helper (FOLLOW) it imports the name from does (HOPS
        deep)."""
        got = self.names(path).get(name) if name and "." not in name else None
        if got and got[0] == "set":
            return _dotted(got[1]) or name
        if got and got[0] == "from" and hops:
            target = self.module_file(path, got[1], got[3])
            if target and FOLLOW.search(target):
                return self.mark(target, got[2], hops - 1)
        return name

    def marked(self, path: str, nodes, mark: re.Pattern = SKIP_MARK) -> bool:
        """Whether one of NODES (decorators, or the parts of a pytestmark's value) is a mark MARK matches."""
        return any(mark.search(self.mark(path, _dotted(d))) for d in nodes)

    def pytestmark(self, path: str, body, mark: re.Pattern = SKIP_MARK) -> bool:
        """Whether a module's or class's body sets a mark MARK matches in pytestmark."""
        return any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
            )
            and self.marked(
                path,
                [
                    n
                    for n in ast.walk(node.value)
                    if isinstance(n, (ast.Name, ast.Attribute, ast.Call))
                ],
                mark,
            )
            for node in body
        )

    def module_skips(self, path: str) -> bool:
        """Whether the test module PATH can skip as a whole: a skip or import-or-skip at its top level, a skip mark in
        its pytestmark, or a fixture every test of it gets (autouse) that can skip."""
        tree = self.tree(path)
        return tree is not None and (
            self.pytestmark(path, tree.body)
            or any(
                _skip(n) is not None
                for node in tree.body
                if not isinstance(node, NESTED)
                for n in _walk([node])
            )
            or self.autouse_skip(path)
        )

    def class_skips(self, path: str, cls: ast.ClassDef | None) -> bool:
        """Whether a test class can skip as a whole: a skip mark on it or in its pytestmark, or a skip in its setup."""
        if cls is None:
            return False
        return (
            self.marked(path, cls.decorator_list)
            or self.pytestmark(path, cls.body)
            or any(
                isinstance(f, FUNCTIONS)
                and f.name in ("setUp", "setUpClass", "setup_method", "setup_class")
                and any(_skip(n) is not None for n in _walk(f.body))
                for f in cls.body
            )
        )

    def resource_marked(self, path: str, fn, cls: ast.ClassDef | None) -> bool:
        """Whether a test has a resource mark: on it, on its class, or in its class's or module's pytestmark."""
        tree = self.tree(path)
        return (
            self.marked(path, fn.decorator_list, RESOURCE_MARK)
            or (tree is not None and self.pytestmark(path, tree.body, RESOURCE_MARK))
            or (
                cls is not None
                and (
                    self.marked(path, cls.decorator_list, RESOURCE_MARK)
                    or self.pytestmark(path, cls.body, RESOURCE_MARK)
                )
            )
        )

    def can_skip(self, path: str, fn, cls, hops: int = HOPS) -> str | None:
        """How FN can skip at all, through: a skip mark on it, a skip anywhere in it, or one in a function it calls
        (HOPS deep); None when it cannot."""
        key = ("can", path, fn.lineno, hops)
        if key not in self._memo:
            self._memo[key] = None
            self._memo[key] = self.skip_way(path, fn, cls, hops)[1]
        return self._memo[key]

    def skip_way(
        self, path: str, fn, cls, hops: int = HOPS
    ) -> tuple[int | None, str | None]:
        """(the line where FN's way to a skip starts, through) for the first skip FN can reach by a skip mark, a skip in
        it or one in a function it calls (HOPS deep), a strict gate and a loop over what the environment offers aside;
        (None, None) when it can reach none."""
        if self.marked(path, fn.decorator_list):
            return fn.decorator_list[0].lineno, f"{fn.name} (a skip mark)"
        offered = {
            id(n)
            for loop in _walk(fn.body)
            if isinstance(loop, (ast.For, ast.AsyncFor))
            and isinstance(loop.iter, ast.Call)
            and OFFERED.search(_dotted(loop.iter))
            for n in _walk(loop.body)
        }
        for st in fn.body:
            nodes = [n for n in _walk([st]) if id(n) not in offered]
            for n in nodes:
                if _skip(n) is not None:
                    return st.lineno, fn.name
            for n in nodes if hops else ():
                got = self.callee(path, n, cls) if isinstance(n, ast.Call) else None
                how = (
                    got
                    and got[1] is not fn
                    and got[1].name not in self.gates
                    and self.can_skip(*got, hops - 1)
                )
                if how:
                    return st.lineno, f"{fn.name} → {how}"
        return None, None

    def fixtures(self, path: str) -> list[tuple[str, str, ast.AST, list]]:
        """(name, file, function, its fixture decorators) for each fixture a test of PATH may ask for: PATH's own, then
        those of the conftest.py files of its folders, nearest first."""
        key = ("fixtures", path)
        if key not in self._memo:
            parts = path.split("/")[:-1]
            files = list(
                dict.fromkeys(
                    [path]
                    + [
                        "/".join(parts[:i] + ["conftest.py"])
                        for i in range(len(parts), -1, -1)
                    ]
                )
            )
            self.read(files)
            out = []
            for f in files:
                tree = self._trees.get(f)
                for node in tree.body if tree else ():
                    if not isinstance(node, FUNCTIONS):
                        continue
                    marks = [
                        d
                        for d in node.decorator_list
                        if _dotted(d).rsplit(".", 1)[-1] == "fixture"
                    ]
                    named = [
                        kw.value.value
                        for d in marks
                        if isinstance(d, ast.Call)
                        for kw in d.keywords
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant)
                    ]
                    if marks:
                        out.append(((named or [node.name])[0], f, node, marks))
            self._memo[key] = out
        return self._memo[key]

    def fixture_skip(self, path: str, fn, depth: int = 2) -> str | None:
        """How a fixture FN asks for (a parameter of its, and the fixtures those ask for, DEPTH deep) can skip,
        through; None when none can."""
        found = self.fixtures(path)
        for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            got = next(((f, node) for name, f, node, _ in found if name == a.arg), None)
            if got is None or got[1] is fn:
                continue
            own = self.can_skip(got[0], got[1], None)
            if own:
                return f"fixture {own}"
            deeper = self.fixture_skip(got[0], got[1], depth - 1) if depth else None
            if deeper:
                return f"fixture {got[1].name} → {deeper}"
        return None

    def autouse_skip(self, path: str) -> bool:
        """Whether a fixture every test of PATH gets (autouse) can skip."""
        return any(
            any(
                kw.arg == "autouse"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for d in marks
                if isinstance(d, ast.Call)
                for kw in d.keywords
            )
            and self.can_skip(f, node, None) is not None
            for _, f, node, marks in self.fixtures(path)
        )


def _names_read(st: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(st)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _names_bound(st: ast.AST) -> set[str]:
    out = {
        n.id
        for n in ast.walk(st)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    for n in ast.walk(st):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return out


def _gated_checks(
    code: _Code, path: str, fn, cls, added: set[int]
) -> list[tuple[int, str]]:
    """(line, what) for each check of FN that has a skip of its own and comes after an import-or-skip of a module the
    check does not import-or-skip first: the first skip takes it with it."""
    out = []
    gate = None
    after: set[str] = set()
    for st in fn.body:
        call = _top_call(st)
        if gate is None:
            m = _skip(call) if call is not None else None
            if m:
                gate = (m, st.lineno, "")
            elif call is not None and m is None:
                got = code.callee(path, call, cls)
                first = code.first_skips(*got) if got else {}
                if first:
                    mod, how = next(iter(first.items()))
                    gate = (mod, st.lineno, f": {how}")
            if gate is not None:
                after |= _names_bound(st)
        else:
            got = (
                code.callee(path, call, cls)
                if isinstance(st, ast.Expr) and call is not None
                else None
            )
            if (
                got
                and CHECK_CALL.search(got[1].name)
                and not _names_read(st) & after
                and (st.lineno in added or gate[1] in added)
                and gate[0] not in code.first_skips(*got)
            ):
                own = code.own_skip(*got)
                if own:
                    out.append(
                        (
                            st.lineno,
                            f"`{got[1].name}` has a skip of its own ({own}), but runs after an import-or-skip of "
                            f"{gate[0]} (line {gate[1]}{gate[2]}): where {gate[0]} does not import, it never runs; "
                            "call it first, or give it a test of its own",
                        )
                    )
            after |= _names_bound(st)
        if _may_return(st):
            break
    return out


def _gained_skip(
    code: _Code, base: _Code, path: str, base_path: str, fn, cls
) -> list[tuple[int, str]]:
    """[(line, what)] when the test FN can skip at the head and its namesake at the merge base could not (the
    module's docstring)."""
    line, how = code.skip_way(path, fn, cls)
    if how is None:
        line, how = fn.lineno, code.fixture_skip(path, fn)
    if how is None or code.module_skips(path) or code.class_skips(path, cls):
        return []
    btree = base.tree(base_path)
    bfn, bcls = (
        _find(btree, fn.name, cls.name if cls else None) if btree else (None, None)
    )
    if (
        bfn is None
        or base.module_skips(base_path)
        or base.class_skips(base_path, bcls)
        or base.resource_marked(base_path, bfn, bcls)
        or base.can_skip(base_path, bfn, bcls)
        or base.fixture_skip(base_path, bfn)
    ):
        return []
    return [
        (
            line,
            f"`{fn.name}` can skip at the head ({how}) and could not at the merge base: a lane where it skips drops "
            "the checks it ran there; keep those in a test that runs everywhere",
        )
    ]


def _strict_skips(fn, gates: set[str], added: set[int]) -> list[tuple[int, str]]:
    """(line, what) for each skip of FN when FN also calls a strict gate, and the skip or the gate call is added."""
    calls = [
        n
        for n in _walk(fn.body)
        if isinstance(n, ast.Call) and _dotted(n.func).rsplit(".", 1)[-1] in gates
    ]
    if not calls:
        return []
    first = min(calls, key=lambda n: n.lineno)
    gate, lines = _dotted(first.func).rsplit(".", 1)[-1], {n.lineno for n in calls}
    return [
        (
            n.lineno,
            f"skips on its own beside `{gate}` (line {first.lineno}), which fails rather than skips where the "
            "repository requires its tools: there this skip passes the test unchecked; fail instead, or leave the "
            "decision to the gate",
        )
        for n in _walk(fn.body)
        if _skip(n) is not None and (n.lineno in added or lines & added)
    ]


def _of_case(node: ast.expr, cases: set[str]) -> bool:
    """Whether NODE is a case of a loop or part of one: a name the loop binds (CASES), an attribute or item of one
    (`mod.TABLE`, `case["rows"]`), or a getattr of one."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    if (
        isinstance(node, ast.Call)
        and _dotted(node.func) == "getattr"
        and node.args
        and isinstance(node.args[0], ast.Name)
    ):
        node = node.args[0]
    return isinstance(node, ast.Name) and node.id in cases


def _emptiness(test: ast.expr, cases: set[str], bound: dict) -> str | None:
    """The collection of a case that an if-test finds empty (`not x`, `len(x) == 0`, `x == []`): the case itself, part
    of it, or a name BOUND to part of it in the loop; None for any other test, and for a name of a flag.
    """
    target = None
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        target = test.operand
    elif isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if (
            isinstance(left, ast.Call)
            and _dotted(left.func) == "len"
            and left.args
            and isinstance(right, ast.Constant)
            and (
                (isinstance(op, ast.Eq) and right.value == 0)
                or (isinstance(op, ast.Lt) and right.value == 1)
            )
        ):
            target = left.args[0]
        elif (
            isinstance(op, ast.Eq)
            and isinstance(right, (ast.List, ast.Tuple, ast.Set, ast.Dict))
            and not (right.keys if isinstance(right, ast.Dict) else right.elts)
        ):
            target = left
    if target is None:
        return None
    named = isinstance(target, ast.Name) and target.id in bound
    if not _of_case(bound[target.id] if named else target, cases):
        return None
    name = _dotted(target) or ast.unparse(target)
    return name if not BOOLISH.search(name.rsplit(".", 1)[-1]) else None


def _empty_loops(fn, added: set[int]) -> list[tuple[int, str]]:
    """(line, what) for each if of a loop in the test FN that continues or skips past a case whose own collection is
    empty, with nothing else in its body but calls that record nothing, when the PR adds a line of it.
    """
    loops = [n for n in _walk(fn.body) if isinstance(n, (ast.For, ast.AsyncFor))]
    cases = {
        n.id for loop in loops for n in ast.walk(loop.target) if isinstance(n, ast.Name)
    }
    out = []
    for loop in loops:
        bound: dict = {}
        for st in loop.body:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
            ):
                bound[st.targets[0].id] = st.value
            if not isinstance(st, ast.If) or st.orelse:
                continue
            name = _emptiness(st.test, cases, bound)
            if (
                name is None
                or not set(range(st.lineno, (st.end_lineno or st.lineno) + 1)) & added
            ):
                continue
            leaves = any(
                isinstance(b, ast.Continue)
                or (isinstance(b, ast.Expr) and _skip(b.value) is not None)
                for b in st.body
            )
            quiet = all(
                isinstance(b, (ast.Continue, ast.Pass))
                or (
                    isinstance(b, ast.Expr)
                    and isinstance(b.value, ast.Call)
                    and not _dotted(b.value.func).endswith(RECORDS)
                )
                for b in st.body
            )
            if leaves and quiet and not EMPTY_OK.search(ast.unparse(st)):
                out.append(
                    (
                        st.lineno,
                        f"moves past a case whose `{name}` is empty without failing: such a case passes unchecked; "
                        "fail on it, or name the cases that may be empty",
                    )
                )
    return out


def hiddenskips(
    repo: str, mb: str, head: str, diff: dict, K: str, strict_gates=()
) -> list[dict]:
    """An item per finding of the skip rules (the module's docstring) in a function the PR adds or changes."""
    files = changed(diff, lambda p: p.endswith(".py") and bool(FOLLOW.search(p)))
    if not files:
        return []
    gates = set(strict_gates or ())
    code, base = _Code(repo, head, gates), _Code(repo, mb, gates)
    code.read(files)
    out = []
    for path in files:
        tree = code.tree(path)
        if tree is None:
            continue
        rec = diff[path]
        added = {n for n, _ in rec["lines"]}
        base_path = old_path(path, rec)
        found: list[tuple[int, str]] = []
        for fn, cls in py_functions(tree):
            if not added & def_span(fn):
                continue
            found += _gated_checks(code, path, fn, cls, added)
            if gates:
                found += _strict_skips(fn, gates, added)
            if fn.name.startswith("test"):
                found += _empty_loops(fn, added)
                if base_path is not None and PY_TEST.search(path):
                    found += _gained_skip(code, base, path, base_path, fn, cls)
        out += [item(path, K, n, what) for n, what in sorted(set(found))]
    return out


# --- ciworkflow: CI changes that let a failure pass unseen ------------------------------------------------------------

CI_FILE = re.compile(
    r"(^|/)\.github/(workflows|actions)/.+\.ya?ml$|(^|/)\.gitlab-ci\.ya?ml$|(^|/)azure-pipelines[^/]*\.ya?ml$"
    r"|(^|/)\.circleci/.+\.ya?ml$"
)
RETRY = re.compile(
    r"--repeat[ =](?:until-pass|after-timeout)\S*|--reruns\b(?:[ =]\d+)?|--rerun-failed\b|--only-rerun\b"
    r"|\bpytest\.mark\.flaky\b|\bflaky\(\s*max_runs\b"
)
# An action that retries: its name says so, or an input asks for more than one attempt (a count above one, or on).
RETRY_ACTION = re.compile(r"(?i)\buses:\s*\S*(?:retry|rerun)\S*@")
RETRY_INPUT = re.compile(
    r"(?i)^\s*((?:max[-_]?)?(?:attempts?|retries|retry|reruns?)(?:[-_](?:count|times|limit|max))?)\s*:\s*['\"]?(\w+)"
)
RETRY_ON = frozenset(("true", "yes", "on"))
USES = re.compile(r"\buses:")
TEST_RUN = re.compile(r"(?i)\b(?:c?test|pytest|unittest|gtest|tox|nox)\b")
FIRST_ATTEMPT = re.compile(r"(?i)first[-_ ]attempt")
REPORT = re.compile(
    r"(?i)\b(?:reports?|reporting|summary|summari[sz]e|junit|test[-_ ]?results?|lint\w*|pre-commit|coverage|logs?|"
    r"annotat\w*)\b"
)
# A step named for running or building tests, whatever it reports besides.
RUNS_TESTS = re.compile(r"(?i)\b(?:run|build|execute)\w*\b.*\btests?\b")
RUNS_ANYWAY = re.compile(
    r"\balways\(\)|cancelled\(\)|\bfailure\(\)|\.outcome\b|\.conclusion\b"
)
SETUP_USES = re.compile(
    r"(?i)\bactions/(?:checkout|setup-[\w-]+|cache|download-artifact)@"
)
STEPS = re.compile(r"^(\s*)steps:\s*(?:#.*)?$")
KEY = re.compile(r"^([\w-]+):\s*(.*)$")


class Step(typing.NamedTuple):
    """One step of a workflow's or an action's steps: its lines (1-based, the dash's first) and its keys."""

    start: int
    end: int
    name: str
    uses: str
    run: str
    cond: str
    soft: bool

    @property
    def label(self) -> str:
        return self.name or self.uses or self.run or f"the step at line {self.start}"

    @property
    def fails(self) -> bool:
        """Whether the step can fail its job: a command, or an action that does more than set up."""
        return not self.soft and bool(
            self.run or (self.uses and not SETUP_USES.search(f"{self.uses}@"))
        )

    @property
    def reports(self) -> bool:
        """Whether the step reports on what ran before it (a report, summary, log, lint or coverage step) rather than
        running tests itself."""
        said = self.name or self.run
        return bool(
            REPORT.search(said) or REPORT.search(self.uses)
        ) and not RUNS_TESTS.search(self.name)


def _step(start: int, end: int, keys: dict) -> Step:
    def val(k: str) -> str:
        return keys.get(k, "").strip().strip("'\"")

    return Step(
        start,
        end,
        val("name"),
        val("uses").split("@", 1)[0],
        val("run") or ("|" if "run" in keys else ""),
        val("if"),
        val("continue-on-error").lower() == "true",
    )


def steps(text: str) -> list[list[Step]]:
    """Each `steps:` list of a workflow or action file, its steps in order (the keys read: name, uses, run, if and
    continue-on-error, from the step's own level)."""
    lines = text.split("\n")
    out: list[list[Step]] = []
    i = 0
    while i < len(lines):
        m = STEPS.match(lines[i])
        if not m:
            i += 1
            continue
        top = len(m.group(1))
        block: list[Step] = []
        dash, cur = None, None
        j = i + 1
        while j < len(lines):
            ln = lines[j]
            s = ln.strip()
            ind = len(ln) - len(ln.lstrip())
            if s and not s.startswith("#") and ind <= top:
                break
            if (s.startswith("- ") or s == "-") and (dash is None or ind == dash):
                dash = ind
                if cur:
                    block.append(_step(*cur))
                cur = [j + 1, j + 1, {}]
                kv = KEY.match(s[1:].strip())
                if kv:
                    cur[2][kv.group(1)] = kv.group(2)
            elif cur is not None and s and not s.startswith("#"):
                cur[1] = j + 1
                kv = KEY.match(s) if ind == dash + 2 else None
                if kv:
                    cur[2].setdefault(kv.group(1), kv.group(2))
            j += 1
        if cur:
            block.append(_step(*cur))
        out.append(block)
        i = j
    return out


def _retry_input(line: str) -> str | None:
    """A step input that retries (RETRY_INPUT: a count above one, or turned on), as written; None for any other."""
    m = RETRY_INPUT.match(line)
    if not m:
        return None
    v = m.group(2).lower()
    return line.strip() if (v.isdigit() and int(v) > 1) or v in RETRY_ON else None


def _retries(path: str, rec: dict, text: str) -> list[tuple[int, str]]:
    """(line, what) for each added line of PATH that retries failing tests, when PATH reports no first-attempt failure:
    a test command's retry flag (RETRY), or a step that runs tests through an action that retries (RETRY_ACTION by its
    name, or an input that asks for more attempts), where the PR adds the input or the action (the input's line
    first)."""
    if FIRST_ATTEMPT.search(text):
        return []
    lines = text.split("\n")
    added = {n for n, _ in rec["lines"]}
    found: dict[int, str] = {}
    for n, t in rec["lines"]:
        m = None if is_comment(path, t) else RETRY.search(t)
        if m:
            found[n] = m.group(0).strip()
    for block in steps(text):
        for s in block:
            span = lines[s.start - 1 : s.end]
            if not s.uses or not TEST_RUN.search("\n".join(span)):
                continue
            at = s.start + next((i for i, ln in enumerate(span) if USES.search(ln)), 0)
            marks = [
                (s.start + i, got)
                for i, ln in enumerate(span)
                if (got := _retry_input(ln))
            ]
            named = RETRY_ACTION.search(lines[at - 1])
            if named:
                marks.append((at, named.group(0).strip()))
            elif marks:
                marks.append((at, lines[at - 1].strip().lstrip("- ")))
            n, what = next(((n, w) for n, w in marks if n in added), (None, ""))
            if n is not None:
                found.setdefault(n, what)
    return [
        (
            n,
            f"retries failing tests until they pass (`{what}`): a test that fails and then passes counts as passed; "
            "fail, or report, on any first-attempt failure",
        )
        for n, what in sorted(found.items())
    ]


def _report_steps(path: str, rec: dict, text: str) -> list[tuple[int, str]]:
    """(line, what) for each report step that runs only when every step before it succeeds, where the PR adds it or
    adds a step before it that can fail."""
    added = {n for n, _ in rec["lines"]}
    out = []
    for block in steps(text):
        for i, r in enumerate(block):
            if not r.reports or RUNS_ANYWAY.search(r.cond):
                continue
            before = [s for s in block[:i] if s.fails]
            added_steps = [s for s in before if s.start in added]
            if before and (added_steps or added & set(range(r.start, r.end + 1))):
                s = (added_steps or before)[-1]
                out.append(
                    (
                        r.start,
                        f"`{r.label}` runs only when every step before it succeeds: when `{s.label}` (line "
                        f"{s.start}) fails, it does not run and what it reports is lost; give it "
                        "`if: ${{ !cancelled() }}`, or a condition on the outcomes it needs",
                    )
                )
    return out


def _pin_block(text: str, pin: re.Pattern) -> set[int]:
    """The lines of the block a pin's line opens: that line and the lines below it indented deeper (1-based)."""
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        if pin.search(ln):
            ind = len(ln) - len(ln.lstrip())
            out = {i + 1}
            for j in range(i + 1, len(lines)):
                s = lines[j]
                if s.strip() and len(s) - len(s.lstrip()) <= ind:
                    break
                out.add(j + 1)
            return out
    return set()


class ReusePin(typing.NamedTuple):
    file: str
    pin: re.Pattern
    flags: re.Pattern


def reuse_pin(rule: dict) -> ReusePin:
    """A ci_reuse rule, its patterns compiled; ValueError for a rule that is not one."""
    try:
        return ReusePin(
            rule["file"], re.compile(rule["pin"]), re.compile(rule["flags"])
        )
    except (KeyError, TypeError, re.error) as exc:
        raise ValueError(f"not a ci_reuse rule ({exc}): {rule!r}"[:200]) from exc


def _longest(pattern: re.Pattern, text: str) -> str | None:
    """The longest match of PATTERN in TEXT; None when it has none."""
    return max((m.group(0) for m in pattern.finditer(text)), key=len, default=None)


def _reused(
    repo: str, mb: str, head: str, diff: dict, K: str, rule: ReusePin
) -> list[dict]:
    """An item when the PR changes a build flag of RULE and leaves its pin as it is."""
    hits = []
    for path, rec in sorted(diff.items()):
        if is_doc(path) or path == rule.file:
            continue
        for n, t in rec["lines"]:
            flag = None if is_comment(path, t) else _longest(rule.flags, t)
            if flag:
                hits.append((f"{rel_path(path, K)}:{n}", flag))
        base_path = old_path(path, rec) or path
        for n, t in rec.get("removed", ()):
            flag = None if is_comment(path, t) else _longest(rule.flags, t)
            if flag:
                hits.append((f"{rel_path(base_path, K)}:{n} (merge base)", flag))
    if not hits:
        return []
    head_text = file_texts(repo, head, [rule.file])[rule.file]
    block = _pin_block(head_text, rule.pin) if head_text else set()
    if not block:
        return []
    rec = diff.get(rule.file)
    if rec:
        base_path = old_path(rule.file, rec)
        base_text = file_texts(repo, mb, [base_path])[base_path] if base_path else None
        if {n for n, _ in rec["lines"]} & block or (
            base_text
            and {n for n, _ in rec.get("removed", ())} & _pin_block(base_text, rule.pin)
        ):
            return []
    at, flag = hits[0]
    return [
        {
            "at": at,
            "what": f"changes the build flag `{flag}`{more(len(hits) - 1)} while CI keeps reusing the results of the "
            f"run {rule.file} pins, which the PR leaves as it is: results reused from that run were built without "
            "this change; move the pin with it, or keep these builds out of the reuse",
        }
    ]


def ciworkflow(
    repo: str, mb: str, head: str, diff: dict, K: str, ci_reuse=()
) -> list[dict]:
    """An item per finding of the CI rules (the module's docstring)."""
    rules = [reuse_pin(r) for r in ci_reuse or ()]
    files = changed(diff, lambda p: not is_doc(p) and not DATA.search(p))
    texts = file_texts(repo, head, files)
    out = []
    for path in files:
        text = texts.get(path) or ""
        found = _retries(path, diff[path], text)
        if CI_FILE.search(path):
            found += _report_steps(path, diff[path], text)
        out += [item(path, K, n, what) for n, what in sorted(set(found))]
    for rule in rules:
        out += _reused(repo, mb, head, diff, K, rule)
    return out


# --- toolbaselines: removed skips on a different compiler -------------------------------------------------------------

EXIT = re.compile(
    r"^\s*(?:return\b|sys\.exit\(|exit\(|raise\s+SystemExit\b|pytest\.skip\(|self\.skipTest\(|"
    r"raise\s+(?:unittest\.)?SkipTest\b|continue\s*$|exit\s+\d|return\(\))"
)
CONDITION = re.compile(r"^\s*(?:(?:el)?if\b|if\s*\()")
# A condition on the compiler's identity: a compiler's name with what tells its builds apart (TOOL and BUILD), or
# what tells builds apart against a recorded one (IDENTITY and RECORDED).
TOOL = re.compile(r"(?i)compiler|toolchain|clang|gcc|hipcc|nvcc|llvm|\bcc\b|\bcxx\b")
BUILD = re.compile(r"(?i)identity|version|build|flavou?r|provenance|hash")
IDENTITY = re.compile(r"(?i)identity|flavou?r|provenance")
RECORDED = re.compile(r"(?i)blessed|golden|baseline|committed|recorded|pinned")
COMPARES = re.compile(
    r"!=|==|\bnot\s+in\b|\bin\b|[<>]|-ne\b|-eq\b|\bSTREQUAL\b|\bVERSION_\w+"
)
BASELINE = re.compile(
    r"(?i)\b(?:baselines?|golden|committed|blessed|snapshots?|recorded|expected[-_ ]?outputs?)\b"
)
SKIP_TEST = re.compile(r"(?i)^test\w*(?:skip|unvalidated|ignor|tolerat)")
# Words of a compiler's identity inside a test's name.
TOOL_NAME = re.compile(
    r"(?i)compiler|toolchain|clang|gcc|hipcc|nvcc|llvm|flavou?r|provenance|blessed"
)
DEF = re.compile(r"^\s*(?:async\s+)?def\s+(test\w*)\s*\(")
SCRIPT = re.compile(r"\.(py|sh|cmake)$|(^|/)CMakeLists\.txt$")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _on_tool_identity(cond: str) -> bool:
    """Whether a condition compares the compiler's identity: a compiler's identity, version, build, flavor or
    provenance, or an identity against a recorded one."""
    return bool(
        COMPARES.search(cond)
        and (
            (TOOL.search(cond) and BUILD.search(cond))
            or (IDENTITY.search(cond) and RECORDED.search(cond))
        )
    )


def _condition(lines: list[str], n: int) -> str | None:
    """The if-line that holds line N (1-based) of LINES: the nearest line above it indented less; None when that
    line is no if."""
    ind = _indent(lines[n - 1])
    for k in range(n - 2, max(-1, n - 60), -1):
        s = lines[k].strip()
        if s and not s.startswith("#") and _indent(lines[k]) < ind:
            return lines[k] if CONDITION.match(lines[k]) else None
    return None


def _kept(lines: list[str], cond: str) -> bool:
    """Whether LINES still exit under the condition COND (the same if-line, an exit in its block)."""
    for i, ln in enumerate(lines):
        if ln.strip() == cond.strip():
            ind = _indent(ln)
            for body in lines[i + 1 :]:
                if body.strip() and _indent(body) <= ind:
                    break
                if EXIT.match(body):
                    return True
    return False


def toolbaselines(repo: str, mb: str, head: str, diff: dict, K: str) -> list[dict]:
    """An item per removed exit under a compiler-identity condition in a file that compares with committed output, and
    per removed test of such a skip."""
    paths = [
        p for p, rec in sorted(diff.items()) if rec.get("removed") and SCRIPT.search(p)
    ]
    if not paths:
        return []
    base_paths = {p: old_path(p, diff[p]) or p for p in paths}
    heads = file_texts(repo, head, paths)
    bases = file_texts(repo, mb, list(base_paths.values()))
    out = []
    for path in paths:
        rec, base_path = diff[path], base_paths[path]
        base_text = bases.get(base_path) or ""
        base_lines = base_text.split("\n")
        head_text = heads.get(path) or ""
        head_lines = head_text.split("\n")
        found = []
        for n, t in rec["removed"]:
            if EXIT.match(t) and n <= len(base_lines) and BASELINE.search(head_text):
                cond = _condition(base_lines, n)
                if cond and _on_tool_identity(cond) and not _kept(head_lines, cond):
                    found.append(
                        (
                            n,
                            f"the PR removes this exit under a condition on the compiler's identity "
                            f"(`{cond.strip()[:90]}`): the comparison with committed output then runs on whatever "
                            "compiler runs it, so a toolchain change alone (a nightly or unpinned CI compiler) turns it "
                            "red; keep the skip, or pin the compiler it compares with",
                        )
                    )
            m = DEF.match(t) if path.endswith(".py") else None
            if (
                m
                and SKIP_TEST.search(m.group(1))
                and TOOL_NAME.search(m.group(1))
                and BASELINE.search(base_text)
                and not re.search(rf"\bdef\s+{m.group(1)}\s*\(", head_text)
            ):
                found.append(
                    (
                        n,
                        f"the PR removes `{m.group(1)}`, a test that a comparison skips on a different compiler: "
                        "without that skip a toolchain change alone (a nightly or unpinned CI compiler) turns the "
                        "comparison red",
                    )
                )
        out += [
            {"at": f"{rel_path(base_path, K)}:{n} (merge base)", "what": what}
            for n, what in sorted(set(found))
        ]
    return out


# --- resultcounts: counts of a result a test never asserts ------------------------------------------------------------

# An int field that counts something (`invalid_count`, `n_nan`, `num_mismatches`).
COUNT_FIELD = re.compile(r"(?:^|_)count$|^n_|^num_")
# A class named as a result of a check or a run (a config, spec or plan has counts that are inputs, not outcomes).
RESULT_CLASS = re.compile(
    r"(?:Result|Verdict|Report|Outcome|Summary|Stats|Check|Comparison)s?$"
)


def _returned_class(
    code: _Code, path: str, call: ast.Call
) -> tuple[str, ast.ClassDef, ast.AST, str] | None:
    """(name, class, the function, its file) of the result class (RESULT_CLASS) the function CALL runs says it returns
    (its return annotation), when the repository defines both: a function of PATH or one it imports, called by name or
    through a module PATH imports."""
    f = call.func
    got = None
    if isinstance(f, ast.Name):
        got = code.defined(path, f.id)
    elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
        mod = code.names(path).get(f.value.id)
        target = None
        if mod and mod[0] == "module":
            target = code.module_file(path, mod[1], mod[2])
        elif mod and mod[0] == "from":
            target = code.module_file(
                path, f"{mod[1]}.{mod[2]}" if mod[1] else mod[2], mod[3]
            )
        got = code.defined(target, f.attr) if target else None
    if not got or not isinstance(got[1], FUNCTIONS):
        return None
    ret = got[1].returns
    if isinstance(ret, ast.Constant) and isinstance(ret.value, str):
        try:
            ret = ast.parse(ret.value, mode="eval").body
        except SyntaxError:
            return None
    cls = (
        code.defined(got[0], ret.id)
        if isinstance(ret, ast.Name) and RESULT_CLASS.search(ret.id)
        else None
    )
    return (
        (ret.id, cls[1], got[1], got[0])
        if cls and isinstance(cls[1], ast.ClassDef)
        else None
    )


def _folded(fn: ast.AST, cls: str, counts: list[str]) -> dict[str, set[str]]:
    """field -> the COUNTS the function FN folds into it: under an `if` on a count, FN appends to a list it passes as
    that field to the class CLS (`if invalid_count: violations.append(...)`, then `CLS(violations=tuple(violations))`).
    """
    lists: dict[str, set[str]] = {}
    for node in ast.walk(fn):
        named = (
            {x.id for x in ast.walk(node.test) if isinstance(x, ast.Name)} & set(counts)
            if isinstance(node, ast.If)
            else set()
        )
        for call in (c for st in node.body for c in ast.walk(st)) if named else ():
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in ("append", "extend")
                and isinstance(call.func.value, ast.Name)
            ):
                lists.setdefault(call.func.value.id, set()).update(named)
    out: dict[str, set[str]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and _dotted(node.func).rsplit(".", 1)[-1] == cls:
            for kw in node.keywords:
                for x in ast.walk(kw.value):
                    if isinstance(x, ast.Name) and x.id in lists and kw.arg:
                        out.setdefault(kw.arg, set()).update(lists[x.id])
    return out


def _maker_folds(
    code: _Code, made: tuple, counts: list[str], hops: int = 2
) -> dict[str, set[str]]:
    """_folded of the function of MADE (as _returned_class gives it), or, when it folds none, of a function whose
    result of the same class it returns (`return analyze(...)`, or a name assigned one), through HOPS such calls.
    """
    name, _cls, fn, path = made
    got = _folded(fn, name, counts)
    if got or not hops:
        return got
    assigned = {
        st.targets[0].id: st.value
        for st in ast.walk(fn)
        if isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
    }
    for node in ast.walk(fn):
        value = node.value if isinstance(node, ast.Return) else None
        call = assigned.get(value.id) if isinstance(value, ast.Name) else value
        inner = (
            _returned_class(code, path, call) if isinstance(call, ast.Call) else None
        )
        got = (
            _maker_folds(code, inner, counts, hops - 1)
            if inner and inner[0] == name
            else {}
        )
        if got:
            return got
    return {}


def _empty(node: ast.AST) -> bool:
    """Whether NODE is an empty literal or a falsy constant (`()`, `[]`, `0`, `False`, `None`)."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    return isinstance(node, ast.Constant) and not node.value


def _truth_only(x: ast.AST, parent: dict) -> bool:
    """Whether an assert's test reads the field X for its truth alone: X itself, in an and/or, `X != ()`, or `bool(X)`
    or `len(X)` alone or compared with nothing but 0 (`> 0`, `!= 0`, `>= 1`). PARENT: each node's parent in the test.
    """
    up = parent.get(x)
    if (
        isinstance(up, ast.Call)
        and isinstance(up.func, ast.Name)
        and up.func.id in ("bool", "len")
        and up.args[:1] == [x]
    ):
        x, up = up, parent.get(up)
    if up is None or isinstance(up, ast.BoolOp):
        return True
    if not (isinstance(up, ast.Compare) and len(up.ops) == 1):
        return False
    op = type(up.ops[0])
    if up.left is x:
        other = up.comparators[0]
    else:
        other, op = up.left, {ast.Lt: ast.Gt, ast.LtE: ast.GtE}.get(op, op)
    return (op in (ast.NotEq, ast.Gt, ast.IsNot) and _empty(other)) or (
        op is ast.GtE and isinstance(other, ast.Constant) and other.value == 1
    )


def _contents_checked(fn, name: str) -> set[str]:
    """The fields of NAME whose contents an assert of FN checks: it requires one empty (`not NAME.f`, `NAME.f == ()`)
    or reads it (`"kind" in NAME.f`, a loop over it, `NAME.f == (...)`): anything but a test of its truth alone
    (_truth_only)."""
    out: set[str] = set()
    for a in _walk(fn.body):
        if not isinstance(a, ast.Assert):
            continue
        parent = {c: p for p in ast.walk(a.test) for c in ast.iter_child_nodes(p)}
        for x in ast.walk(a.test):
            if (
                isinstance(x, ast.Attribute)
                and isinstance(x.value, ast.Name)
                and x.value.id == name
                and not _truth_only(x, parent)
            ):
                out.add(x.attr)
    return out


def _counts(cls: ast.ClassDef) -> list[str]:
    """The int count fields a class declares (COUNT_FIELD), in order."""
    return [
        st.target.id
        for st in cls.body
        if isinstance(st, ast.AnnAssign)
        and isinstance(st.target, ast.Name)
        and isinstance(st.annotation, ast.Name)
        and st.annotation.id == "int"
        and COUNT_FIELD.search(st.target.id)
    ]


def _checked(fn) -> tuple[dict[str, set[str]], set[str]]:
    """(name -> the attributes of it that FN's checks read, the names a check reads whole): a check is an assert's
    test or the arguments of a check call (CHECK_CALL); an assert's message is none."""
    attrs: dict[str, set[str]] = {}
    whole: set[str] = set()
    for n in _walk(fn.body):
        if isinstance(n, ast.Assert):
            parts = [n.test]
        elif isinstance(n, ast.Call) and CHECK_CALL.search(
            _dotted(n.func).rsplit(".", 1)[-1]
        ):
            parts = list(n.args) + [k.value for k in n.keywords]
        else:
            continue
        for part in parts:
            bases = set()
            for x in ast.walk(part):
                if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name):
                    attrs.setdefault(x.value.id, set()).add(x.attr)
                    bases.add(id(x.value))
            whole |= {
                x.id
                for x in ast.walk(part)
                if isinstance(x, ast.Name) and id(x) not in bases
            }
    return attrs, whole


def resultcounts(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """An item per result a test the PR adds or changes asserts on, whose class has count fields the test never
    asserts."""
    files = changed(diff, lambda p: bool(PY_TEST.search(p)))
    if not files:
        return []
    code = _Code(repo, head)
    code.read(files)
    out = []
    for path in files:
        tree = code.tree(path)
        added = {n for n, _ in diff[path]["lines"]}
        found: dict[tuple[str, str], tuple[int, str]] = {}
        for fn, _cls in py_functions(tree) if tree else ():
            if not added & def_span(fn):
                continue
            attrs, whole = _checked(fn)
            for st in _walk(fn.body):
                if not (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and isinstance(st.value, ast.Call)
                ):
                    continue
                name = st.targets[0].id
                if name in whole or not attrs.get(name):
                    continue
                got = _returned_class(code, path, st.value)
                counts = _counts(got[1]) if got else []
                folded = _maker_folds(code, got, counts) if counts else {}
                if (
                    folded
                ):  # the counts it folds into a field are its outcomes; the others are tallies
                    counts = [c for c in counts if any(c in v for v in folded.values())]
                read = _contents_checked(fn, name) if folded else set()
                covered = {c for f in read for c in folded.get(f, ())}
                missing = [
                    c for c in counts if c not in attrs[name] and c not in covered
                ]
                if missing and (fn.name, name) not in found:
                    found[(fn.name, name)] = (
                        st.lineno,
                        f"`{name}` ({got[0]}): the test asserts {', '.join(sorted(attrs[name]))} and never its "
                        f"count{'s' * (len(missing) != 1)} {', '.join(missing)}",
                    )
        out += [item(path, K, n, what) for n, what in sorted(found.values())]
    return out


LINE_CHECKS = {
    "hiddenskips": (
        lambda c: hiddenskips(c.repo, c.mb, c.head, c.diff, c.K, c.v["strict_gates"]),
        "skip that hides checks",
        "skips that hide checks",
        "no skip in the changed test code hides a check",
    ),
    "ciworkflow": (
        lambda c: ciworkflow(c.repo, c.mb, c.head, c.diff, c.K, c.v["ci_reuse"]),
        "CI change that hides a failure",
        "CI changes that hide failures",
        "no CI change retries tests to a pass, reuses results past a flag change, or skips a report on a failure",
    ),
    "toolbaselines": (
        lambda c: toolbaselines(c.repo, c.mb, c.head, c.diff, c.K),
        "removed skip on a different compiler",
        "removed skips on a different compiler",
        "no skip on a different compiler removed before a comparison with committed output",
    ),
    "resultcounts": (
        lambda c: resultcounts(c.repo, c.head, c.diff, c.K),
        "result whose counts the test never asserts",
        "results whose counts the test never asserts",
        "no changed test asserts on a result and leaves its counts unasserted",
    ),
}
