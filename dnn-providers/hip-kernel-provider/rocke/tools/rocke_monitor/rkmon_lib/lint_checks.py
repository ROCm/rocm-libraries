# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Lint packs on a PR's added lines: rules for classes of bug that a line, or the function around it, shows. Each is a
peer check of the review's checks: rkmon_lib/peer_checks.py registers them (CHECKS, KEYS, VALUES_ONLY, LINE_CHECKS
below), runs them and reports them. Git reads only.

Flags:
- rules: the repository's own rules (project_rules), each a path pattern, a pattern of the added code lines it bans,
  patterns that must all match within NEAR_LINES of the line (near, optional), a pattern whose presence in the file
  spares it (unless, optional), a file the head must have for the rule to hold (needs, optional: the helper its advice
  names), whether a file counts only when it has more such lines than at the merge base (growth, optional: a list
  that grows, not one the PR starts or reorders) and what to say. One item per rule and file;
- localpaths: an absolute path of one machine (a home folder, /root, /scratch, a drive's Users folder; in data files
  /tmp and /opt but /opt/rocm too) in an added line of a file that is not code;
- pylint: Python lines that go wrong quietly (PY_FLAGS): the machine's CPU count sizing a pool, not the CPUs the
  process may use; one entry picked from an unsorted listing; a safety predicate read through getattr(..., True); a
  crash told by a negative return code alone; a query of the fixed device 0; a standard-library name newer than the
  project's requires-python; and, read from the file's tree, a test asking for a fixture that no conftest.py, plugin
  or parametrize defines (a test with a decorator that may give it parameters, one the module does not define as a
  mark, is left alone), a test below the __main__ block, two options with one default compared with each other, a
  bool field without the type check its siblings get, a value clamped by max(1, x) and then divided by, and a raw
  device address (of a parameter that holds memory) kept without its buffer;
- cpplint: C/C++ lines that go wrong quietly (CXX_FLAGS): a local declared const and then const_cast in its function;
  a catch-all that swallows the exception; a query of the fixed device 0;
- subprocs: a process that arms the parent-death signal without becoming the subreaper of the processes it starts;
  a child started with an environment built from nothing (no os.environ; a copy or an unpacking of another mapping
  is built from that one);
- refusaltests: a test that accepts any exception (pytest.raises(Exception) without match=, assertRaises(Exception), an
  except that only passes; a narrower class such as pytest.skip.Exception is not one); a C++ refusal test that checks
  neither the cause nor a control, in a file whose header promises one of them: a case that asserts a refusal
  (something false, negated or empty, or any throw) and no case served, and asserts refusals only or, beside other
  checks, has a name that reads as a refusal (Rejects*, FailsOn*, DoesNotAccept*: a hint; a name alone is none).
Leads (never flags):
- lintleads: lines that often go wrong quietly and as often are meant (PY_LEADS, CXX_LEADS): a type's identity or name
  compared where isinstance may be meant; a map keyed by id(); a byte count as plain long in a public header; % of a
  value a subtraction made (C++ truncates where Python floors);
- fallbacks: an enumerated value (enumerated_values: dtypes, arches) as the fallback of a ternary, an else, a get, a
  getattr, an or or a switch's default: a value no branch names silently becomes it; a C++ matcher that compares
  tensor types only with each other;
- removedguards: a removed guard (an if whose body raises, returns or refuses) that the head has nowhere as a guard (an
  if on that condition whose own body exits); a removed entry of a guard table (a constant named *_ONLY_*, KNOWN_*,
  *ALLOW*, *SUPPORTED*, …) whose other entries stay; a removed memory skip of a test.
"""
from __future__ import annotations

import ast
import re
import typing

from .pr_lines import (
    CODE,
    CXX,
    PY_TEST,
    STRING,
    TEST,
    Offsets,
    blank_cxx,
    changed,
    code_lines,
    code_part,
    file_texts,
    in_dir,
    is_comment,
    item,
    more,
    old_path,
    parse_py,
    rel_path,
)

# check -> (status tag, status key, section title, lead)
CHECKS = {
    "rules": ("RULES", "rules", "Repository rules on added lines", False),
    "localpaths": (
        "LOCALPATHS",
        "localpaths",
        "Absolute paths of one machine in added files that are not code",
        False,
    ),
    "pylint": (
        "PYLINT",
        "pylint",
        "Python lines that go wrong quietly (CPU counts, unsorted listings, fixtures, and more)",
        False,
    ),
    "cpplint": (
        "CPPLINT",
        "cpplint",
        "C/C++ lines that go wrong quietly (const_cast of a const local, swallowed exceptions, device 0)",
        False,
    ),
    "subprocs": (
        "SUBPROCS",
        "subprocs",
        "Child processes that outlive their leader or start without the environment",
        False,
    ),
    "refusaltests": (
        "REFUSALTESTS",
        "refusaltests",
        "Refusal tests that accept any error or never check the cause",
        False,
    ),
    "lintleads": (
        "LINTLEADS",
        "lintleads",
        "Lead, never a flag: lines that often go wrong quietly (exact types, id() keys, plain long sizes, % of a "
        "difference)",
        True,
    ),
    "fallbacks": (
        "FALLBACKS",
        "fallbacks",
        "Lead, never a flag: enumerated values as silent fallbacks",
        True,
    ),
    "removedguards": (
        "REMOVEDGUARDS",
        "removedguards",
        "Lead, never a flag: removed guards, guard-table entries and memory skips",
        True,
    ),
}
# check -> the package keys it reads, by their names in the section peer_checks (registry.PACKAGE_KEYS describes each).
KEYS = {"rules": ("project_rules",), "fallbacks": ("enumerated_values",)}
# The checks that are their values alone: nothing to check while one of their keys is blank.
VALUES_ONLY = ("rules", "fallbacks")


# --- rules: the repository's own ----------------------------------------------------------------------------------

NEAR_LINES = 6


class ProjectRule(typing.NamedTuple):
    paths: re.Pattern
    added: re.Pattern
    near: tuple
    unless: re.Pattern | None
    needs: str
    growth: bool
    what: str


def project_rule(rule: dict) -> ProjectRule:
    """A rule of the key project_rules, compiled; ValueError when it lacks paths, added or what, a pattern does not
    compile or growth is not true or false."""
    try:
        if not isinstance(rule, dict) or not all(
            rule.get(k) for k in ("paths", "added", "what")
        ):
            raise ValueError("paths, added and what are required")
        if not isinstance(rule.get("growth", False), bool):
            raise ValueError("growth is true or false")
        return ProjectRule(
            re.compile(rule["paths"]),
            re.compile(rule["added"]),
            tuple(re.compile(x) for x in rule.get("near") or ()),
            re.compile(rule["unless"]) if rule.get("unless") else None,
            str(rule.get("needs") or ""),
            rule.get("growth", False),
            str(rule["what"]),
        )
    except (ValueError, TypeError, re.error) as exc:
        raise ValueError(f"not a project_rules rule ({exc}): {str(rule)[:160]}")


def _count(pattern: re.Pattern, text: str) -> int:
    """The lines of TEXT that PATTERN finds."""
    return sum(1 for t in text.split("\n") if pattern.search(t))


def rules(repo: str, mb: str, head: str, diff: dict, K: str, table) -> list[dict]:
    """An item per rule of TABLE (the key project_rules) and file whose added code lines it bans."""
    compiled = [project_rule(r) for r in table or ()]
    hits: dict[tuple[str, int], list] = {}
    for path, rec in sorted(diff.items()):
        for i, r in enumerate(compiled):
            # A list the PR starts has nothing to grow from.
            if r.paths.search(path) and not (r.growth and old_path(path, rec) is None):
                lines = [(n, t) for n, t in rec["lines"] if r.added.search(t)]
                if lines:
                    hits[(path, i)] = lines
    if not hits:
        return []
    needs = sorted({compiled[i].needs for _, i in hits if compiled[i].needs})
    src = file_texts(repo, head, [p for p, _ in hits] + needs)
    grown = [old_path(p, diff[p]) for p, i in hits if compiled[i].growth]
    was = file_texts(repo, mb, grown) if grown else {}
    out = []
    for (path, i), lines in sorted(hits.items()):
        r, text = compiled[i], src.get(path) or ""
        if r.needs and src.get(r.needs) is None:
            continue
        if r.unless and r.unless.search(text):
            continue
        if r.growth and _count(r.added, text) <= _count(
            r.added, was.get(old_path(path, diff[path])) or ""
        ):
            continue
        rows = text.split("\n")
        keep = [
            (n, t)
            for n, t in code_lines(path, lines, text)
            if all(
                p.search("\n".join(rows[max(0, n - 1 - NEAR_LINES) : n + NEAR_LINES]))
                for p in r.near
            )
        ]
        if keep:
            n, t = keep[0]
            out.append(
                item(path, K, n, f"{r.what}: `{t.strip()[:90]}`" + more(len(keep) - 1))
            )
    return out


# --- localpaths -----------------------------------------------------------------------------------------------------

# A placeholder in place of a person's folder name is not one machine's path.
_PLACEHOLDER = r"(?:user|username|users|you|me|name|runner|<[^>/\\]*>|\$\{?\w+\}?|\{[^}/\\]*\}|%\w+%|\*|\.\.\.|x+)"
LOCAL_PATH = re.compile(
    r"(?<![\w$.~-])(?:/home/(?!" + _PLACEHOLDER + r"/)[A-Za-z_][\w.-]*/"
    r"|/Users/(?!(?:Shared|" + _PLACEHOLDER + r")/)[A-Za-z_][\w.-]*/"
    r"|/root/|/scratch/|/mnt/[a-z]/Users/"
    r"|\b[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)(?!(?:Public|Default|"
    + _PLACEHOLDER
    + r")(?:\\|/))[\w.-]+)",
    re.I,
)
# In data files (a recorded run's paths), /tmp and /opt are one machine's too; /opt/rocm is ROCm's install folder.
LOCAL_DATA_PATH = re.compile(r"(?<![\w$.~-])(?:/tmp/[\w.-]+|/opt/(?!rocm\b)[\w.-]+/)")
LOCAL_DATA_FILE = re.compile(r"\.(json|jsonl|csv|tsv|log)$", re.I)


def localpaths(diff: dict, K: str) -> list[dict]:
    """An item per file that is not code (CODE) whose added lines hold an absolute path of one machine."""
    out = []
    for path, rec in sorted(diff.items()):
        if CODE.search(path):
            continue
        data = bool(LOCAL_DATA_FILE.search(path))
        hits = []
        for n, t in rec["lines"]:
            m = LOCAL_PATH.search(t) or (LOCAL_DATA_PATH.search(t) if data else None)
            if m:
                hits.append((n, m.group(0)))
        if hits:
            n, found = hits[0]
            out.append(
                item(
                    path,
                    K,
                    n,
                    f"`{found}`: a path of one machine" + more(len(hits) - 1) + ": "
                    "write it relative to the repository, or as a placeholder",
                )
            )
    return out


# --- pylint: Python lines -------------------------------------------------------------------------------------------

BUILTIN_TYPES = frozenset(
    "int float bool str bytes bytearray list dict tuple set frozenset complex type object NoneType None range slice "
    "memoryview".split()
)
TYPE_IS = re.compile(
    r"(?:\btype\(\s*[^()]+?\s*\)|\.__class__)\s*(?:is\s+not|is|==|!=)\s*(?!type\()([A-Za-z_][\w.]*)"
)
TYPE_IN = re.compile(
    r"(?:\btype\(\s*[^()]+?\s*\)|\.__class__)\s+(?:not\s+)?in\s+[(\[{]([^)\]}]*)[)\]}]"
)
TYPE_NAME = re.compile(
    r"(?:\btype\([^()]*\)|\.__class__)\.__(?:name|qualname|module)__"
    r"(?:\s*(?:\.\w+\([^()]*\)|\[[^\]]*\]))*\s*(?:==|!=|\bnot\s+in\b|\bin\b|\.(?:startswith|endswith)\()"
)
CPU_COUNT = re.compile(r"\b(?:os|multiprocessing|mp)\.cpu_count\(\)")
CPU_SIZING = re.compile(
    r"(?i)pool|executor|worker|process(?:es)?\b|\bjobs?\b|nproc|parallel|threads?\b|concurren|(?<!\w)-j\b"
)
CPU_AWARE = re.compile(r"sched_getaffinity|process_cpu_count|affinity|cgroup|quota")
# A map or set keyed by id(); deepcopy's memo is keyed so by its protocol.
ID_KEY = re.compile(
    r"\[\s*id\(|\.(?:get|setdefault|pop|add)\(\s*id\(|\bid\([^()]*\)\s+(?:not\s+)?in\b|\{\s*id\([^()]*\)\s*:"
)
LISTING = r"(?:\bglob\.i?glob|\bos\.listdir|\bos\.scandir|\.r?glob|\.iterdir|(?<![\w.])i?glob|(?<![\w.])listdir)\("
GLOB_PICK = re.compile(
    LISTING
    + r"[^()]*(?:\([^()]*\)[^()]*)*\)\s*\)?\s*\[\s*(?:0|-1)\s*\]|\bnext\(\s*(?:iter\(\s*)?.*?"
    + LISTING
)
ORDERED = re.compile(r"\b(?:sorted|min|max)\(")
GETATTR_TRUE = re.compile(
    r"\bgetattr\(\s*[^,()]+,\s*[\"'](?:is_\w+|has_\w+|\w*(?:contiguous|valid|safe|supported|enabled|allowed|"
    r"available|ok|cuda|gpu|device)\w*)[\"']\s*,\s*True\s*\)"
)
NEG_RC = re.compile(r"\b(?:returncode|rc|ret|status|exit_?code)\s*<\s*0\b")
SPAWNS = re.compile(r"\bsubprocess\b|\bPopen\b|\.returncode\b")
WINDOWS_STATUS = re.compile(
    r"0x[cC]0000|NTSTATUS|STATUS_\w+|\bos\.name\b|sys\.platform|win32|& 0x8", re.I
)
DEVICE_ZERO_PY = re.compile(
    r"\b(?:torch\.cuda\.get_device_(?:properties|name|capability)|(?:\w+\.)?hipGetDeviceProperties|"
    r"(?:\w+\.)?hipDeviceGetAttribute|(?:\w+\.)?cudaGetDeviceProperties)\(\s*(?:[^()]*,\s*)?0\s*\)"
)
# Standard-library names by the Python version that added them: (major, minor, module, name or "" for the module).
STDLIB_SINCE = (
    (3, 9, "zoneinfo", ""),
    (3, 9, "graphlib", ""),
    (3, 9, "math", "lcm"),
    (3, 10, "itertools", "pairwise"),
    (3, 10, "inspect", "get_annotations"),
    (3, 10, "contextlib", "aclosing"),
    (3, 10, "typing", "ParamSpec"),
    (3, 10, "typing", "TypeGuard"),
    (3, 10, "typing", "TypeAlias"),
    (3, 10, "typing", "Concatenate"),
    (3, 11, "tomllib", ""),
    (3, 11, "hashlib", "file_digest"),
    (3, 11, "datetime", "UTC"),
    (3, 11, "enum", "StrEnum"),
    (3, 11, "typing", "Self"),
    (3, 11, "typing", "LiteralString"),
    (3, 11, "typing", "Never"),
    (3, 11, "typing", "assert_never"),
    (3, 11, "typing", "Required"),
    (3, 11, "typing", "NotRequired"),
    (3, 11, "asyncio", "TaskGroup"),
    (3, 11, "asyncio", "timeout"),
    (3, 11, "contextlib", "chdir"),
    (3, 11, "operator", "call"),
    (3, 12, "itertools", "batched"),
    (3, 12, "typing", "override"),
    (3, 12, "sys", "monitoring"),
    (3, 12, "math", "sumprod"),
    (3, 13, "os", "process_cpu_count"),
    (3, 13, "copy", "replace"),
    (3, 13, "warnings", "deprecated"),
    (3, 13, "glob", "translate"),
)


def _stdlib_pattern(module: str, name: str) -> re.Pattern:
    if not name:
        return re.compile(rf"^\s*(?:import|from)\s+{module}\b")
    return re.compile(
        rf"\b{module}\.{name}\b|^\s*from\s+{module}\s+import\s+(?:[^#\n]*[,(\s])?{name}\b"
    )


STDLIB = tuple(
    (
        major,
        minor,
        f"{module}.{name}" if name else module,
        _stdlib_pattern(module, name),
    )
    for major, minor, module, name in STDLIB_SINCE
)
VERSION_GUARD = re.compile(
    r"version_info|hasattr\(|\btry\s*:|ImportError|AttributeError"
)
REQUIRES_PYTHON = (
    ("pyproject.toml", re.compile(r"requires-python\s*=\s*[\"']\s*>=?\s*(\d+)\.(\d+)")),
    ("setup.cfg", re.compile(r"python_requires\s*=\s*>=?\s*(\d+)\.(\d+)")),
    ("setup.py", re.compile(r"python_requires\s*=\s*[\"']\s*>=?\s*(\d+)\.(\d+)")),
)


def _floors(repo: str, head: str, paths: list[str]) -> dict[str, tuple | None]:
    """path -> the lowest Python version the nearest pyproject.toml, setup.cfg or setup.py above it allows, None when
    none above it says."""
    dirs = {}
    for p in paths:
        parts = p.split("/")[:-1]
        dirs[p] = ["/".join(parts[:i]) for i in range(len(parts), -1, -1)]
    cands = {
        in_dir(d, f) for ds in dirs.values() for d in ds for f, _ in REQUIRES_PYTHON
    }
    got = file_texts(repo, head, sorted(cands))
    out = {}
    for p, ds in dirs.items():
        out[p] = None
        for d in ds:
            found = [
                (f, pat.search(got.get(in_dir(d, f)) or ""))
                for f, pat in REQUIRES_PYTHON
                if got.get(in_dir(d, f)) is not None
            ]
            if found:
                m = next((m for _, m in found if m), None)
                out[p] = (int(m.group(1)), int(m.group(2))) if m else None
                break
    return out


class _PyLine(typing.NamedTuple):
    """An added code line of a Python file as the line rules read it: its file, number and text, its code (code_part:
    the insides of its strings blanked, its comment cut), the file's text and rows, and the lowest Python version the
    project allows (None when no file above it says).
    """

    path: str
    n: int
    t: str
    code: str
    src: str
    rows: list
    floor: tuple | None


def _search(pat: re.Pattern, x: _PyLine):
    """PAT's first match in a line that starts in its code, not in a string or a comment; None for none."""
    for m in pat.finditer(x.t):
        i = m.start() + len(m.group(0)) - len(m.group(0).lstrip())
        if i < len(x.code) and x.code[i] == x.t[i]:
            return m
    return None


def _exact_type(x: _PyLine) -> str | None:
    """A type's identity or name compared (type(x) is T, type(x).__name__ ==) where isinstance may be meant."""
    m = _search(TYPE_IS, x)
    if m and m.group(1).split(".")[-1] not in BUILTIN_TYPES:
        return f"`{m.group(0).strip()}`: an exact type misses subclasses (isinstance, unless the exact type is meant)"
    m = _search(TYPE_IN, x)
    if m and any(
        v.strip() and v.strip().split(".")[-1] not in BUILTIN_TYPES
        for v in m.group(1).split(",")
    ):
        return f"`{m.group(0).strip()}`: an exact type misses subclasses (isinstance, unless the exact type is meant)"
    m = _search(TYPE_NAME, x)
    if m:
        return (
            f"`{m.group(0).strip()}`: a type told by its name misses subclasses and look-alikes (isinstance, unless "
            "the exact type is meant)"
        )
    return None


def _cpu_count(x: _PyLine) -> str | None:
    """The machine's CPU count sizing workers, in a file that never asks which CPUs the process may use."""
    if _search(CPU_COUNT, x) and CPU_SIZING.search(x.t) and not CPU_AWARE.search(x.src):
        return (
            f"`{x.t.strip()[:70]}`: sizes workers by the machine's CPUs, not the CPUs the process may "
            "use (affinity, a container's quota)"
        )
    return None


def _id_key(x: _PyLine) -> str | None:
    """A map or set keyed by id(), deepcopy's memo aside."""
    if _search(ID_KEY, x) and "memo" not in x.t:
        return f"`{x.t.strip()[:70]}`: keyed by id(), which a later object reuses once its own is freed"
    return None


def _unsorted_pick(x: _PyLine) -> str | None:
    """One entry picked from a listing whose order the file system decides."""
    m = _search(GLOB_PICK, x)
    if m and not ORDERED.search(x.t):
        return (
            f"`{m.group(0)[:70]}`: picks one entry of an unsorted listing, whose order the file "
            "system decides"
        )
    return None


def _getattr_true(x: _PyLine) -> str | None:
    """A safety predicate read through getattr(..., True): an object without the attribute passes."""
    m = _search(GETATTR_TRUE, x)
    return (
        f"`{m.group(0)}`: an object without the attribute passes the check"
        if m
        else None
    )


def _negative_rc(x: _PyLine) -> str | None:
    """A crash told by a negative return code alone, in a file that never reads a Windows status."""
    if _search(NEG_RC, x) and SPAWNS.search(x.src) and not WINDOWS_STATUS.search(x.src):
        return (
            f"`{x.t.strip()[:70]}`: a crash told by a negative return code alone (a Windows crash "
            "exits with a positive status such as 0xC0000005)"
        )
    return None


def _device_zero(x: _PyLine) -> str | None:
    """A query of the fixed device 0 outside tests."""
    m = _search(DEVICE_ZERO_PY, x)
    if m and not TEST.search(x.path):
        return f"`{m.group(0)}`: queries device 0, not the device the work runs on"
    return None


def _newer_stdlib(x: _PyLine) -> str | None:
    """A standard-library name newer than the project's requires-python, with no version guard just above it."""
    if not x.floor:
        return None
    near = "\n".join(x.rows[max(0, x.n - 4) : x.n])
    for major, minor, name, pat in STDLIB:
        if (
            (major, minor) > x.floor
            and _search(pat, x)
            and not VERSION_GUARD.search(near)
        ):
            return f"`{name}` needs Python {major}.{minor}; the project allows {x.floor[0]}.{x.floor[1]}"
    return None


# The line rules of the flag pylint and of the lead lintleads: each a function of an added code line that says what it
# finds (None for nothing). A line gets the first finding of a check's rules.
PY_FLAGS = (
    _cpu_count,
    _unsorted_pick,
    _getattr_true,
    _negative_rc,
    _device_zero,
    _newer_stdlib,
)
PY_LEADS = (_exact_type, _id_key)


def _line_rules(path: str, lines, src: str, floor, rules) -> list[tuple[int, str]]:
    """The added code lines of one Python file that RULES (PY_FLAGS or PY_LEADS) find: (line, what)."""
    rows = src.split("\n")
    out = []
    for n, t in code_lines(path, lines, src):
        x = _PyLine(path, n, t, code_part(path, t), src, rows, floor)
        what = next((w for w in (rule(x) for rule in rules) if w), None)
        if what:
            out.append((n, what))
    return out


# Fixtures every pytest has, and the common plugins'.
BUILTIN_FIXTURES = frozenset(
    "request tmp_path tmp_path_factory tmpdir tmpdir_factory capsys capsysbinary capfd capfdbinary caplog monkeypatch "
    "pytestconfig record_property record_testsuite_property record_xml_attribute recwarn cache doctest_namespace "
    "testdir pytester subtests".split()
)
PLUGIN_FIXTURES = frozenset(
    "mocker class_mocker module_mocker package_mocker session_mocker benchmark benchmark_weave worker_id testrun_uid "
    "httpserver event_loop event_loop_policy unused_tcp_port unused_tcp_port_factory anyio_backend snapshot freezer "
    "requests_mock faker datadir shared_datadir original_datadir fs xprocess qtbot data_regression num_regression "
    "file_regression image_regression ndarrays_regression dataframe_regression".split()
)


def _decorator_name(d: ast.expr) -> str:
    f = d.func if isinstance(d, ast.Call) else d
    parts = []
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    return ".".join(reversed(parts))


def _strings(node) -> list[str]:
    return [
        n.value
        for n in ast.walk(node)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]


def _param_names(d: ast.expr) -> set[str]:
    """The names a parametrize decorator gives."""
    if not (isinstance(d, ast.Call) and _decorator_name(d).endswith("parametrize")):
        return set()
    if not d.args:
        return set()
    first = d.args[0]
    names = _strings(first) if not isinstance(first, ast.Constant) else [first.value]
    return {x.strip() for s in names if isinstance(s, str) for x in s.split(",")}


class _Defines(typing.NamedTuple):
    """What a module gives a test's fixtures: names, the plugins it names, whether it hides any (a star import), and
    its marks kept under a name (NAME = pytest.mark.…), each with the parameter names it gives.
    """

    names: set
    plugins: list
    hidden: bool
    marks: dict


def _is_mark(node: ast.expr) -> bool:
    """Whether NODE is a pytest mark: pytest.mark.x or mark.x, called or not."""
    return "mark" in _decorator_name(node).split(".")[:-1]


def _defines(tree: ast.Module | None) -> _Defines:
    names: set[str] = set()
    plugins: list[str] = []
    marks: dict[str, set] = {}
    hidden = False
    for node in ast.walk(tree) if tree else ():
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                # pytest.fixture and the project's own fixture decorators (_gpu_fixture, pytest_asyncio.fixture).
                if "fixture" in _decorator_name(d).split(".")[-1].lower():
                    names.add(node.name)
                    if isinstance(d, ast.Call):
                        names.update(
                            k.value.value
                            for k in d.keywords
                            if k.arg == "name" and isinstance(k.value, ast.Constant)
                        )
            if node.name == "pytest_generate_tests":
                names.update(s for s in _strings(node) if s.isidentifier())
                names.update(
                    x.strip()
                    for s in _strings(node)
                    for x in s.split(",")
                    if x.strip().isidentifier()
                )
    for node in tree.body if tree else ():
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if a.name == "*":
                    hidden = True
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                    if t.id == "pytest_plugins":
                        plugins += _strings(node.value)
                    if t.id == "pytestmark":
                        for d in ast.walk(node.value):
                            names |= _param_names(d)
                    elif _is_mark(node.value):
                        marks[t.id] = set().union(
                            *(_param_names(d) for d in ast.walk(node.value))
                        )
    return _Defines(names, plugins, hidden, marks)


def _plugin_paths(test: str, module: str) -> list[str]:
    """Where a plugin module of a test file may be: under any folder above it, as a module or a package."""
    sub = module.replace(".", "/")
    parts = test.split("/")[:-1]
    out = []
    for i in range(len(parts), -1, -1):
        d = "/".join(parts[:i])
        out += [in_dir(d, f"{sub}.py"), in_dir(d, f"{sub}/__init__.py")]
    return out


def _tests_asking(tree: ast.Module, added: set[int]):
    """(function, its class or None) for each test function whose signature lines the PR adds."""
    for node in tree.body:
        targets = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            targets = [(node, None)]
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            targets = [
                (f, node)
                for f in node.body
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
        for f, cls in targets:
            if not f.name.startswith("test"):
                continue
            end = f.body[0].lineno if f.body else f.lineno
            if added & set(range(f.lineno, end + 1)):
                yield f, cls


def _fixture_items(
    repo: str, head: str, files: dict[str, str], diff: dict
) -> list[tuple[str, int, str]]:
    """(path, line, what) for each test that asks for a fixture nothing defines."""
    asks = {}
    for path, src in files.items():
        tree = parse_py(src)
        if tree is None:
            continue
        added = {n for n, _ in diff[path]["lines"]}
        tests = list(_tests_asking(tree, added))
        if tests:
            asks[path] = (tree, tests)
    if not asks:
        return []
    conf = {
        p: [
            in_dir("/".join(p.split("/")[:i]), "conftest.py")
            for i in range(p.count("/"), -1, -1)
        ]
        for p in asks
    }
    got = file_texts(repo, head, sorted({c for cs in conf.values() for c in cs}))
    defs = {
        c: _defines(parse_py(got.get(c)))
        for cs in conf.values()
        for c in cs
        if got.get(c)
    }
    out = []
    for path, (tree, tests) in asks.items():
        own = _defines(tree)
        chain = [own] + [defs[c] for c in conf[path] if c in defs]
        if any(d.hidden for d in chain):
            continue
        plugins = [m for d in chain for m in d.plugins]
        found = file_texts(
            repo, head, [x for m in plugins for x in _plugin_paths(path, m)]
        )
        resolved = True
        known = set(BUILTIN_FIXTURES | PLUGIN_FIXTURES)
        for m in plugins:
            text = next(
                (found[x] for x in _plugin_paths(path, m) if found.get(x)), None
            )
            if text is None:
                resolved = False
                break
            pd = _defines(parse_py(text))
            if pd.hidden:
                resolved = False
                break
            known |= pd.names
        if not resolved:
            continue
        for d in chain:
            known |= d.names
        for f, cls in tests:
            decorators = [*(cls.decorator_list if cls else ()), *f.decorator_list]
            # A decorator other than a mark (a patch, hypothesis' given, a wrapper, an imported name) may give the
            # test its parameters: what it asks for is then not all pytest's to give.
            if any(
                not (_is_mark(d) or _decorator_name(d) in own.marks) for d in decorators
            ):
                continue
            if cls is not None and any(
                not (isinstance(b, ast.Name) and b.id == "object") for b in cls.bases
            ):
                continue
            given = set().union(
                *(_param_names(d) for d in decorators),
                *(own.marks.get(_decorator_name(d), set()) for d in decorators),
            )
            a = f.args
            plain = a.posonlyargs + a.args
            with_default = (
                {x.arg for x in plain[len(plain) - len(a.defaults) :]}
                if a.defaults
                else set()
            )
            with_default |= {
                x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None
            }
            missing = [
                x.arg
                for x in plain + a.kwonlyargs
                if x.arg not in ("self", "cls")
                and x.arg not in with_default
                and x.arg not in given
                and x.arg not in known
            ]
            if missing:
                out.append(
                    (
                        path,
                        f.lineno,
                        f"`{f.name}` asks for fixture{'s' * (len(missing) > 1)} "
                        f"{', '.join(missing)}, which no conftest.py, plugin or parametrize defines (it errors at "
                        "setup)",
                    )
                )
    return out


def _main_block(tree: ast.Module) -> int | None:
    """The line of a module's `if __name__ == "__main__":` block that runs tests (unittest.main(), pytest.main())."""
    for node in tree.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and "__main__" in _strings(node.test)
            and any(
                isinstance(c, ast.Call) and _decorator_name(c).split(".")[-1] == "main"
                for c in ast.walk(node)
            )
        ):
            return node.lineno
    return None


# A name that holds memory (int() of it is an address), and one that counts or places it (int() of it is a number).
MEMORY_NAME = re.compile(
    r"(?i)buf|ptr|pointer|addr|tensor|array|alloc|workspace|storage|^ws$"
)
SIZE_NAME = re.compile(r"(?i)size|count|len|bytes|num|idx|index|offset|shape|dim")


def _attr_chain(node: ast.expr) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _tree_rules(path: str, src: str, added: set[int]) -> list[tuple[int, str]]:
    """The rules that read a Python file's tree: (line, what) for each finding on an added line."""
    tree = parse_py(src)
    if tree is None:
        return []
    out = []
    main = _main_block(tree)
    if main and PY_TEST.search(path):
        for node in tree.body:
            if (
                node.lineno > main
                and node.lineno in added
                and (
                    (isinstance(node, ast.ClassDef) and node.name.startswith("Test"))
                    or (
                        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.name.startswith("test")
                    )
                )
            ):
                out.append(
                    (
                        node.lineno,
                        f"`{node.name}` is below the __main__ block (line {main}): running the "
                        "file directly never defines it",
                    )
                )
    # Two options with one non-literal default, compared with each other.
    defaults: dict[str, list] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith("--")
        ):
            d = next((k.value for k in node.keywords if k.arg == "default"), None)
            dest = next(
                (
                    k.value.value
                    for k in node.keywords
                    if k.arg == "dest" and isinstance(k.value, ast.Constant)
                ),
                node.args[0].value[2:].replace("-", "_"),
            )
            if d is not None and not isinstance(d, ast.Constant):
                defaults.setdefault(ast.dump(d), []).append((dest, node.lineno))
    compared = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            names = {
                _attr_chain(x).split(".")[-1]
                for x in [node.left, *node.comparators]
                if _attr_chain(x)
            }
            compared.append((names, node.lineno))
    for same in defaults.values():
        for i, (a, la) in enumerate(same):
            for b, lb in same[i + 1 :]:
                hit = next((ln for names, ln in compared if {a, b} <= names), None)
                if hit and added & {la, lb, hit}:
                    out.append(
                        (
                            lb,
                            f"--{a.replace('_', '-')} and --{b.replace('_', '-')} share one default and "
                            f"line {hit} compares them: left at their defaults, it compares a value with itself",
                        )
                    )
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        fields = {
            s.target.id: s.lineno
            for s in cls.body
            if isinstance(s, ast.AnnAssign)
            and isinstance(s.target, ast.Name)
            and isinstance(s.annotation, ast.Name)
            and s.annotation.id == "bool"
        }
        post = next(
            (
                f
                for f in cls.body
                if isinstance(f, ast.FunctionDef)
                and f.name in ("__post_init__", "__init__")
            ),
            None,
        )
        if not fields or post is None:
            continue
        checked = set()
        for node in ast.walk(post):
            text = ast.get_source_segment(src, node) or ""
            if isinstance(node, (ast.Compare, ast.Call)) and "bool" in text:
                checked |= {m for m in re.findall(r"self\.(\w+)", text) if m in fields}
        for name, line in sorted(fields.items(), key=lambda kv: kv[1]):
            if checked and name not in checked and line in added:
                out.append(
                    (
                        line,
                        f"`{name}: bool` lacks the type check its siblings get in {post.name} "
                        f"({', '.join(sorted(checked)[:3])}): a truthy non-bool is taken",
                    )
                )
    for f in [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]:
        params = {a.arg for a in f.args.posonlyargs + f.args.args + f.args.kwonlyargs}
        clamped = {}
        for node in ast.walk(f):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "max"
                and len(node.value.args) == 2
                and node.lineno in added
            ):
                one = [
                    a
                    for a in node.value.args
                    if isinstance(a, ast.Constant) and a.value == 1
                ]
                other = [a for a in node.value.args if a not in one]
                inner = other[0] if one and other else None
                while (
                    isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Name)
                    and inner.func.id in ("int", "float", "round", "abs")
                    and inner.args
                ):
                    inner = inner.args[0]
                if isinstance(inner, (ast.Attribute, ast.Subscript)) or (
                    isinstance(inner, ast.Name) and inner.id in params
                ):
                    clamped[node.targets[0].id] = (
                        node.lineno,
                        ast.get_source_segment(src, node.value) or "max(1, …)",
                    )
        for node in ast.walk(f):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod))
                and isinstance(node.right, ast.Name)
                and node.right.id in clamped
            ):
                line, text = clamped.pop(node.right.id)
                out.append(
                    (
                        line,
                        f"`{text}` clamps a value it then divides by: a zero, negative or fractional value "
                        "is taken silently where it should be refused",
                    )
                )
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        stored = set()
        for node in ast.walk(cls):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
                stored |= {
                    node.value.id
                    for t in node.targets
                    if _attr_chain(t).startswith("self.")
                }
        for f in [n for n in cls.body if isinstance(n, ast.FunctionDef)]:
            params = {a.arg for a in f.args.args[1:]}
            for node in ast.walk(f):
                if not (isinstance(node, ast.Assign) and node.lineno in added):
                    continue
                if not any(_attr_chain(t).startswith("self.") for t in node.targets):
                    continue
                v = node.value
                base = None
                if isinstance(v, ast.Attribute) and v.attr in (
                    "ptr",
                    "address",
                    "device_ptr",
                ):
                    base = v.value
                elif (
                    isinstance(v, ast.Call)
                    and isinstance(v.func, ast.Attribute)
                    and v.func.attr in ("data_ptr", "ptr", "address")
                ):
                    base = v.func.value
                elif (
                    isinstance(v, ast.Call)
                    and isinstance(v.func, ast.Name)
                    and v.func.id == "int"
                    and v.args
                    and isinstance(v.args[0], ast.Name)
                    and MEMORY_NAME.search(v.args[0].id)
                    and not SIZE_NAME.search(v.args[0].id)
                ):
                    base = v.args[0]
                if (
                    isinstance(base, ast.Name)
                    and base.id in params
                    and base.id not in stored
                ):
                    out.append(
                        (
                            node.lineno,
                            f"keeps the address of `{base.id}` without the buffer itself: the "
                            "memory can be freed while the address is still used",
                        )
                    )
    return out


def pylint(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """An item per finding of the Python flags (the module's docstring) on an added line."""
    files = changed(diff, lambda p: p.endswith(".py"))
    if not files:
        return []
    src = file_texts(repo, head, files)
    floors = _floors(repo, head, files)
    out = []
    for path in files:
        text = src.get(path) or ""
        added = {n for n, _ in diff[path]["lines"]}
        found = _line_rules(path, diff[path]["lines"], text, floors.get(path), PY_FLAGS)
        found += _tree_rules(path, text, added)
        out += [item(path, K, n, what) for n, what in sorted(set(found))]
    tests = {p: src.get(p) or "" for p in files if PY_TEST.search(p)}
    out += [
        item(p, K, n, what) for p, n, what in _fixture_items(repo, head, tests, diff)
    ]
    return out


# --- cpplint: C/C++ lines -------------------------------------------------------------------------------------------


CONTROL = frozenset(
    "if for while switch catch return sizeof decltype alignof noexcept".split()
)
QUALIFIERS = re.compile(
    r"(?:\s*(?:const|noexcept(?:\([^)]*\))?|override|final|mutable|->\s*[\w:<>,\s*&]+))*\s*$"
)


def functions(blanked: str) -> list[tuple[int, int]]:
    """The function bodies of a blanked C/C++ source (blank_cxx), lambdas and test macros included: (offset of the
    opening brace, offset of the closing one)."""
    out, stack = [], []
    for i, ch in enumerate(blanked):
        if ch == "{":
            head = QUALIFIERS.sub("", blanked[max(0, i - 400) : i])
            fn = False
            if head.endswith(")"):
                depth, j = 0, len(head) - 1
                while j >= 0:
                    if head[j] == ")":
                        depth += 1
                    elif head[j] == "(":
                        depth -= 1
                        if depth == 0:
                            break
                    j -= 1
                word = re.search(r"([A-Za-z_]\w*)\s*$", head[:j]) if j > 0 else None
                fn = j > 0 and not (word and word.group(1) in CONTROL)
            stack.append((i, fn))
        elif ch == "}" and stack:
            start, fn = stack.pop()
            if fn:
                out.append((start, i))
    return out


def _innermost(funcs: list[tuple[int, int]], offset: int) -> tuple[int, int] | None:
    inside = [f for f in funcs if f[0] < offset < f[1]]
    return min(inside, key=lambda f: f[1] - f[0]) if inside else None


CONST_LOCAL = re.compile(
    r"^\s*(?:static\s+)?const\s+(?:auto|[\w:]+(?:<[^;=(){}]*>)?)\s*[&*]?\s*(\w+)\s*(?:=|\{|\()"
)
CATCH_ALL = re.compile(
    r"\bcatch\s*\(\s*(?:\.\.\.|(?:const\s+)?std::exception\s*&?\s*\w*)\s*\)\s*\{"
)
PUBLIC_HEADER = re.compile(r"(^|/)include/.+\.(h|hh|hpp|hxx)$")
LONG_SIZE = re.compile(r"(?i)bytes|size|offset|count|length|\blen\b")
DEVICE_ZERO_CXX = re.compile(
    r"\b(?:hip|cuda)DeviceGetAttribute\s*\([^;]*,\s*0\s*\)|\b(?:hip|cuda)GetDeviceProperties\s*\(\s*[^,;]+,\s*0\s*\)"
)
SIGNED_DECL = r"\b(?:const\s+)?(?:int|int32_t|int64_t|long|auto|ssize_t|ptrdiff_t|index_t)\s+{v}\s*=\s*([^;]*)"
MINUS = re.compile(r"[\w)\]]\s*-\s*[\w(]")


class _CxxFile(typing.NamedTuple):
    """A C/C++ file as the line rules read it: its path and text, the text blanked (blank_cxx), its function bodies
    (functions), its offsets and the blanked text's rows."""

    path: str
    text: str
    blanked: str
    funcs: list
    at: Offsets
    rows: list


def _const_cast(f: _CxxFile, n: int, line: str) -> str | None:
    """A local declared const that its function then const_casts."""
    m = CONST_LOCAL.match(line)
    if not m:
        return None
    off = f.at.offset(n)
    fn = _innermost(f.funcs, off)
    if fn and re.search(
        rf"const_cast\s*<[^>]*>\s*\(\s*&?\s*{re.escape(m.group(1))}\b",
        f.blanked[off : fn[1]],
    ):
        return (
            f"`{m.group(1)}` is declared const and its function then const_casts it: the "
            "declaration claims an object that is written is never changed"
        )
    return None


def _catch_all(f: _CxxFile, n: int, line: str) -> str | None:
    """A catch-all whose body only returns, continues or breaks: no log, no rethrow."""
    m = CATCH_ALL.search(line)
    if not m:
        return None
    start = f.at.offset(n) + m.end() - 1
    depth, j = 0, start
    while j < len(f.blanked):
        depth += {"{": 1, "}": -1}.get(f.blanked[j], 0)
        if depth == 0:
            break
        j += 1
    if re.fullmatch(
        r"\s*(?:return\b[^;]*;|continue\s*;|break\s*;)?\s*", f.blanked[start + 1 : j]
    ):
        return f"`{m.group(0).rstrip('{').strip()}` swallows every exception: no log, no rethrow"
    return None


def _device_zero_cxx(f: _CxxFile, n: int, line: str) -> str | None:
    """A query of the fixed device 0 outside tests."""
    m = DEVICE_ZERO_CXX.search(line)
    if m and not TEST.search(f.path):
        return f"`{m.group(0)[:70]}`: queries device 0, not the device the work runs on"
    return None


def _long_size(f: _CxxFile, n: int, line: str) -> str | None:
    """A byte count or size declared plain long in a public header."""
    if not PUBLIC_HEADER.search(f.path):
        return None
    bare = re.sub(r"\blong\s+(?:long|double)\b", "", line)
    if re.search(r"\blong\b", bare) and LONG_SIZE.search(line):
        return (
            f"`{f.text.split(chr(10))[n - 1].strip()[:70]}`: plain long is 32 bits on Windows; "
            "a byte count or size wants int64_t or long long"
        )
    return None


def _mod_difference(f: _CxxFile, n: int, line: str) -> str | None:
    """% of a signed value a subtraction made, with no sign handled before it."""
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*%\s*[\w(]", line):
        v = m.group(1)
        fn = _innermost(f.funcs, f.at.offset(n))
        before = f.blanked[fn[0] : f.at.offset(n)] if fn else ""
        d = re.search(SIGNED_DECL.format(v=re.escape(v)), before)
        if (
            d
            and MINUS.search(d.group(1).replace("->", "."))
            and not re.search(
                rf"\+\s*\w+\s*\)\s*%|{re.escape(v)}\s*<\s*0|{re.escape(v)}\s*>=\s*0",
                before + line,
            )
        ):
            return (
                f"`{v} % …` where {v} comes from a subtraction: C++ truncates toward zero, so a "
                "negative value gives a negative remainder (Python floors)"
            )
    return None


# The line rules of the flag cpplint and of the lead lintleads: each a function of an added line (blanked) that says
# what it finds (None for nothing). A line gets every rule's finding.
CXX_FLAGS = (_const_cast, _catch_all, _device_zero_cxx)
CXX_LEADS = (_long_size, _mod_difference)


def _cxx_rules(path: str, text: str, lines, rules) -> list[tuple[int, str]]:
    """The added lines of one C/C++ file that RULES (CXX_FLAGS or CXX_LEADS) find: (line, what)."""
    blanked = blank_cxx(text)
    f = _CxxFile(
        path, text, blanked, functions(blanked), Offsets(blanked), blanked.split("\n")
    )
    out = []
    for n in sorted({n for n, _ in lines}):
        if n <= len(f.rows):
            out += [(n, w) for w in (rule(f, n, f.rows[n - 1]) for rule in rules) if w]
    return out


def cpplint(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """An item per finding of the C/C++ flags (the module's docstring) on an added line."""
    files = changed(diff, lambda p: bool(CXX.search(p)))
    if not files:
        return []
    src = file_texts(repo, head, files)
    out = []
    for path in files:
        found = _cxx_rules(path, src.get(path) or "", diff[path]["lines"], CXX_FLAGS)
        out += [item(path, K, n, what) for n, what in sorted(set(found))]
    return out


# --- lintleads (lead) -----------------------------------------------------------------------------------------------


def lintleads(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """A lead per added line that a lead rule finds: PY_LEADS in Python files, CXX_LEADS in C/C++ ones."""
    files = changed(diff, lambda p: p.endswith(".py") or bool(CXX.search(p)))
    src = file_texts(repo, head, files)
    out = []
    for path in files:
        text, lines = src.get(path) or "", diff[path]["lines"]
        if path.endswith(".py"):
            found = _line_rules(path, lines, text, None, PY_LEADS)
        else:
            found = _cxx_rules(path, text, lines, CXX_LEADS)
        out += [item(path, K, n, what) for n, what in sorted(set(found))]
    return out


# --- subprocs -------------------------------------------------------------------------------------------------------

PDEATHSIG = re.compile(r"PR_SET_PDEATHSIG|\bPDEATHSIG\b|\bprctl\(\s*1\s*,")
SPAWN = frozenset(
    "run Popen call check_call check_output create_subprocess_exec create_subprocess_shell execve execvpe spawnve "
    "spawnvpe".split()
)


def _fresh_env(node: ast.expr | None, src: str) -> bool:
    """Whether NODE builds a mapping from nothing, with no os.environ in it: a dict display whose unpacked parts
    (**m) are all such mappings, or a dict() call of keywords alone. A copy (dict(m), dict(**m)), an unpacking of
    another mapping or a comprehension is built from what it reads."""
    if node is None or "environ" in (ast.get_source_segment(src, node) or ""):
        return False
    if isinstance(node, ast.Dict):
        return all(
            _fresh_env(v, src) for k, v in zip(node.keys, node.values) if k is None
        )
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
        and not node.args
        and all(k.arg is not None for k in node.keywords)
    )


def _scopes(tree: ast.Module) -> dict[ast.AST, ast.AST]:
    """node -> the innermost function (or the module) it is in."""
    out: dict[ast.AST, ast.AST] = {}

    def walk(node, scope):
        for child in ast.iter_child_nodes(node):
            out[child] = scope
            walk(
                child,
                (
                    child
                    if isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                    )
                    else scope
                ),
            )

    walk(tree, tree)
    return out


def _env_from_nothing(env: ast.expr, call: ast.Call, scope_of: dict, src: str) -> bool:
    """Whether a spawn's env= is built from nothing: a fresh mapping, or a name whose last assignment in the call's own
    function before it is one that no later update with os.environ fills."""
    if _fresh_env(env, src):
        return True
    if not isinstance(env, ast.Name):
        return False
    scope = scope_of.get(call)
    last, filled = None, False
    for node, s in scope_of.items():
        if s is not scope or getattr(node, "lineno", call.lineno + 1) > call.lineno:
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == env.id for t in node.targets
        ):
            if last is None or node.lineno > last.lineno:
                last = node
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == env.id
            and "environ" in (ast.get_source_segment(src, node) or "")
        ):
            filled = True
    return last is not None and _fresh_env(last.value, src) and not filled


def subprocs(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """An item per process leader that arms the parent-death signal with no subreaper, and per child started with an
    environment built from nothing."""
    files = changed(diff, lambda p: p.endswith(".py"))
    src = file_texts(repo, head, files)
    out = []
    for path in files:
        text = src.get(path) or ""
        lines = code_lines(path, diff[path]["lines"], text)
        added = {n for n, _ in lines}
        # The signal named in a string (a skip's reason, a message) arms nothing.
        arm = [n for n, t in lines if PDEATHSIG.search(STRING.sub('""', t))]
        if arm and "SUBREAPER" not in text:
            out.append(
                item(
                    path,
                    K,
                    arm[0],
                    "arms the parent-death signal with no PR_SET_CHILD_SUBREAPER: the "
                    "processes it starts outlive it when it exits first, and a grandchild that holds its output "
                    "open keeps its caller waiting",
                )
            )
        tree = parse_py(text) if added else None
        if tree is None:
            continue
        scope_of = _scopes(tree)
        for node in scope_of:
            if not isinstance(node, ast.Call):
                continue
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else getattr(node.func, "id", "")
            )
            env = next((k.value for k in node.keywords if k.arg == "env"), None)
            if name not in SPAWN or env is None:
                continue
            if (
                not set(range(node.lineno, (node.end_lineno or node.lineno) + 1))
                & added
            ):
                continue
            if _env_from_nothing(env, node, scope_of, text):
                out.append(
                    item(
                        path,
                        K,
                        node.lineno,
                        f"`{name}(…, env=…)` starts a child with an environment built "
                        "from nothing (no os.environ): it loses PATH, and on Windows SYSTEMROOT, without which "
                        "Python cannot start",
                    )
                )
    return out


# --- refusaltests ---------------------------------------------------------------------------------------------------

# The broad exception classes, by the names a test writes them: pytest.skip.Exception and the like are narrow.
BROAD = frozenset(
    ("Exception", "BaseException", "builtins.Exception", "builtins.BaseException")
)
# A gtest case (TEST, TEST_F, TEST_P, TYPED_TEST, TYPED_TEST_P), its name in group 1.
CXX_CASE = re.compile(r"\b(?:TYPED_)?TEST(?:_F|_P)?\s*\(\s*\w+\s*,\s*(\w+)\s*\)")
# A name that reads as a refusal: only a hint, which lets a body that asserts a refusal beside other checks (a setup
# check, a value) count; a body whose assertions are all refusals counts under any name, and a name alone never does.
REFUSAL_NAME = re.compile(
    r"Declin|Refus|Reject|Fail|DoesNot|Cannot|Never|Disallow|Deni|Deny|Forbid|Invalid|Throws"
)
HEADER_PROMISE = re.compile(r"(?i)\b(?:cause|reason)s?\b")
# A check of the cause, in a matcher or in any name that says it (declineCause(), m.reason()).
CAUSE_CHECK = re.compile(
    r"(?i)cause|reason|\bwhy\b|HasSubstr|ContainsRegex|MatchesRegex|loggedDecline|LogRecorder|\.message\b|"
    r"EXPECT_THAT|ASSERT_THAT|EXPECT_STR|ASSERT_STR"
)
# What names an error or a refusal: asserting it false accepts the case.
FAILURE_WORD = re.compile(r"(?i)err|fail|invalid|reject|refus|declin")
# A gtest assertion, its kind after EXPECT_ or ASSERT_ (FALSE, TRUE, EQ, NE, ANY_THROW, ...) in group 1.
ASSERTION = re.compile(r"\b(?:EXPECT|ASSERT)_([A-Z_]+)\s*\(")
# An empty value, as a whole operand.
EMPTY = re.compile(r"(?:std::)?(?:nullopt|nullptr|NULL)")


def _arguments(text: str, at: int) -> list[str]:
    """The top-level arguments of the call whose opening parenthesis is at AT, in a C/C++ text whose comments and
    literals are blanked."""
    args, depth, start = [], 0, at + 1
    for i in range(at, len(text)):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return [a.strip() for a in [*args, text[start:i]]]
        elif c == "," and depth == 1:
            args.append(text[start:i])
            start = i + 1
    return [a.strip() for a in args]


def _assertions(body: str) -> list[str]:
    """Each gtest assertion of a test body, by what it asserts: "refusal" (something false that is not an error query,
    something negated, equal to an empty value, or any throw), "control" (a case served: something true, an error query
    false, something not empty) or "other" (a value, a typed throw or status, a setup check).
    """
    out = []
    for m in ASSERTION.finditer(body):
        kind, args = m.group(1), _arguments(body, m.end() - 1)
        first = args[0] if args else ""
        empty = any(EMPTY.fullmatch(a) for a in args[:2])
        if (
            kind == "ANY_THROW"
            or (kind == "FALSE" and not FAILURE_WORD.search(first))
            or (kind == "TRUE" and first.startswith("!"))
            or (kind == "EQ" and empty)
        ):
            out.append("refusal")
        elif kind in ("TRUE", "FALSE") or (kind == "NE" and empty):
            out.append("control")
        else:
            out.append("other")
    return out


def _broad(node: ast.expr) -> bool:
    if isinstance(node, ast.Tuple):
        return any(_broad(x) for x in node.elts)
    return _attr_chain(node) in BROAD


def refusaltests(repo: str, head: str, diff: dict, K: str) -> list[dict]:
    """An item per test that accepts any exception, and per C++ refusal test that checks neither the cause nor a
    control in a file whose header promises one: a case that asserts a refusal (_assertions) and no control or cause,
    and asserts refusals only or has a name that reads as a refusal (REFUSAL_NAME)."""
    files = changed(
        diff,
        lambda p: bool(TEST.search(p)) and (p.endswith(".py") or bool(CXX.search(p))),
    )
    src = file_texts(repo, head, files)
    out = []
    for path in files:
        text = src.get(path) or ""
        added = {n for n, _ in diff[path]["lines"]}
        if path.endswith(".py"):
            tree = parse_py(text)
            for node in ast.walk(tree) if tree else ():
                if isinstance(node, ast.Call) and node.lineno in added and node.args:
                    name = _attr_chain(node.func).split(".")[-1]
                    if (
                        name == "raises"
                        and _broad(node.args[0])
                        and not any(k.arg == "match" for k in node.keywords)
                    ):
                        out.append(
                            item(
                                path,
                                K,
                                node.lineno,
                                "`pytest.raises(Exception)` with no match=: any error "
                                "passes, a crash or a typo included",
                            )
                        )
                    elif name == "assertRaises" and _broad(node.args[0]):
                        out.append(
                            item(
                                path,
                                K,
                                node.lineno,
                                "`assertRaises(Exception)`: any error passes; check "
                                "the message (assertRaisesRegex)",
                            )
                        )
                elif isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef)
                ) and node.name.startswith("test"):
                    for h in ast.walk(node):
                        if (
                            isinstance(h, ast.ExceptHandler)
                            and h.lineno in added
                            and (h.type is None or _broad(h.type))
                            and all(
                                isinstance(s, (ast.Pass, ast.Continue))
                                or (
                                    isinstance(s, ast.Expr)
                                    and isinstance(s.value, ast.Constant)
                                )
                                for s in h.body
                            )
                        ):
                            out.append(
                                item(
                                    path,
                                    K,
                                    h.lineno,
                                    f"`{node.name}` swallows any exception: the test "
                                    "passes whatever went wrong",
                                )
                            )
            continue
        head_text = "\n".join(text.split("\n")[:80])
        if not HEADER_PROMISE.search(
            "\n".join(ln for ln in head_text.split("\n") if is_comment(path, ln))
        ):
            continue
        blanked = blank_cxx(text)
        at = Offsets(blanked)
        for m in CXX_CASE.finditer(blanked):
            line = at.line(m.start())
            brace = blanked.find("{", m.end())
            if brace < 0:
                continue
            depth, j = 0, brace
            while j < len(blanked):
                depth += {"{": 1, "}": -1}.get(blanked[j], 0)
                if depth == 0:
                    break
                j += 1
            body = blanked[brace : j + 1]
            span = set(range(line, at.line(j) + 1))
            kinds = _assertions(body)
            if (
                span & added
                and "refusal" in kinds
                and "control" not in kinds
                and (set(kinds) == {"refusal"} or REFUSAL_NAME.search(m.group(1)))
                and not CAUSE_CHECK.search(body)
            ):
                out.append(
                    item(
                        path,
                        K,
                        line,
                        f"`{m.group(1)}` asserts the refusal only: neither the cause it "
                        "logs nor a control case, which the file's header promises",
                    )
                )
    return out


# --- fallbacks (lead) -----------------------------------------------------------------------------------------------

PY_FALLBACK = (
    re.compile(r"\bif\b[^#\n]*\belse\s+([\"']?[\w.:]+[\"']?)"),
    re.compile(r"\.get\([^,()]+,\s*([\"']?[\w.:]+[\"']?)\s*\)"),
    re.compile(r"\bgetattr\([^,()]+,[^,()]+,\s*([\"']?[\w.:]+[\"']?)\s*\)"),
    re.compile(r"\bor\s+([\"'][\w.:]+[\"'])\s*(?:$|[),\]#])"),
)
CXX_FALLBACK = (
    re.compile(r"\?[^:;?]+:\s*([\"']?[\w.:]+[\"']?)\s*[;),]"),
    re.compile(r"\bdefault\s*:\s*(?:return\s+|\w+\s*=\s*)([\"']?[\w.:]+[\"']?)\s*;"),
    re.compile(r"\bvalue_or\(\s*([\"']?[\w.:]+[\"']?)\s*\)"),
)
# Two members' types compared with each other (`x.dataType() == w.dataType()`), not with a value.
TYPE_COMPARE = re.compile(
    r"(?:\w+(?:\.|->))+\w*(?:[Dd]ata[Tt]ype|dtype|[Ee]lement[Tt]ype)\w*\s*(?:\(\))?\s*[!=]=\s*(?:\w+(?:\.|->))+"
    r"\w*(?:[Dd]ata[Tt]ype|dtype|[Ee]lement[Tt]ype)"
)


def _enumerated(enum: re.Pattern, value: str) -> bool:
    """Whether a literal or a name (quotes, a namespace and an enum's class dropped) is an enumerated value."""
    return bool(enum.fullmatch(re.split(r"::|\.", value.strip("\"'"))[-1]))


def fallbacks(repo: str, head: str, diff: dict, K: str, enumerated) -> list[dict]:
    """A lead per added line whose fallback is an enumerated value (ENUMERATED: the key enumerated_values, a regular
    expression), and per C++ matcher that compares tensor types only with each other."""
    if not enumerated:
        return []
    enum = re.compile(str(enumerated))
    files = changed(diff, lambda p: p.endswith(".py") or bool(CXX.search(p)))
    src = file_texts(repo, head, files)
    out = []
    for path in files:
        text = src.get(path) or ""
        py = path.endswith(".py")
        lines = code_lines(path, diff[path]["lines"], text)
        found = []
        prev = (0, "")
        for n, t in lines:
            for pat in PY_FALLBACK if py else CXX_FALLBACK:
                m = pat.search(t)
                if m and _enumerated(enum, m.group(1)):
                    found.append(
                        (
                            n,
                            f"`{m.group(0).strip()[:70]}`: {m.group(1)} is the fallback, so a value no "
                            "branch names becomes it silently (refuse it instead)",
                        )
                    )
                    break
            else:
                m = re.match(
                    r"\s*(?:return\s+|\w+\s*=\s*)([\"']?[\w.:]+[\"']?)\s*;?\s*$", t
                )
                if (
                    m
                    and prev[0] == n - 1
                    and re.match(
                        r"\s*(?:else\s*:|\}?\s*else\s*\{?|default\s*:)\s*$", prev[1]
                    )
                    and _enumerated(enum, m.group(1))
                ):
                    found.append(
                        (
                            n,
                            f"`{t.strip()[:70]}` under an else: a value no branch names becomes "
                            f"{m.group(1)} silently (refuse it instead)",
                        )
                    )
            prev = (n, t)
        if not py:
            blanked = blank_cxx(text)
            at = Offsets(blanked)
            for start, end in functions(blanked):
                hdr = blanked[max(0, start - 200) : start]
                name = re.search(r"(\w*[Mm]atch\w*)\s*\([^()]*\)[^()]*$", hdr)
                body_lines = set(range(at.line(start), at.line(end) + 1))
                body = text[start:end]
                if (
                    name
                    and body_lines & {n for n, _ in lines}
                    and TYPE_COMPARE.search(blanked[start:end])
                    and not enum.search(body)
                ):
                    found.append(
                        (
                            at.line(start),
                            f"`{name.group(1)}` compares tensor types only with each "
                            "other: any one type matches, those the kernels do not serve included",
                        )
                    )
        out += [item(path, K, n, what) for n, what in sorted(set(found))]
    return out


# --- removedguards (lead) -------------------------------------------------------------------------------------------

PY_GUARD_IF = re.compile(r"^\s*(?:el)?if\s+(.+?):\s*(?:#.*)?$")
CXX_GUARD_IF = re.compile(r"^\s*(?:else\s+)?if\s*\((.+)\)\s*\{?\s*$")
GUARD_EXIT = re.compile(
    r"\braise\b|\breturn\b|\bthrow\b|_FAIL\w*\(|\bpytest\.skip\(|\bsys\.exit\("
)
# A constant's assignment that opens a collection, and the names that make it a guard table.
CONSTANT = re.compile(
    r"^\s*(_?[A-Z][A-Z0-9_]*)\s*(?::[^=]+)?=\s*(?:frozenset|set|tuple|dict|list)?\s*\(?\s*[\(\[{]"
)
GUARD_NAME = re.compile(
    r"_ONLY_|KNOWN_|ALLOW|DENY|UNSUPPORTED|SUPPORTED|BLOCK|SKIP|EXCLUDE|BANNED|GUARD"
)
MEMORY_SKIP = re.compile(
    r"(?i)skip\w*\(.*(?:memory|gib|\bgb\b|vram|mem_get_info|total_memory|free_memory)"
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _body(rows: list[str], n: int) -> list[tuple[int, str]]:
    """The block that line N of ROWS (1-based) opens: the lines after it indented deeper, with the braces that open
    (on a line of their own) and close it, at most 12 lines: (line, text)."""
    t = rows[n - 1]
    ind = len(t) - len(t.lstrip())
    body = []
    for k in range(n + 1, min(n + 13, len(rows) + 1)):
        row = rows[k - 1]
        if (
            row.strip()
            and (len(row) - len(row.lstrip())) <= ind
            and not row.strip().startswith(("}", ")", "{"))
        ):
            break
        body.append((k, row))
    return body


def _guards(path: str, text: str) -> list[str]:
    """The conditions (whitespace dropped) of the guards in TEXT: each if whose own block exits (raises, returns,
    throws, fails or skips)."""
    pat = PY_GUARD_IF if path.endswith(".py") else CXX_GUARD_IF
    rows = text.split("\n")
    out = []
    for n, t in enumerate(rows, 1):
        m = pat.match(t)
        if m and any(GUARD_EXIT.search(r) for _, r in _body(rows, n)):
            out.append(_norm(m.group(1)))
    return out


def _table_text(text: str, name: str) -> str | None:
    """The text of the assignment of the constant NAME in TEXT, up to its closing bracket; None when TEXT has none."""
    m = re.search(rf"^[ \t]*{re.escape(name)}\b[ \t]*(?::[^=\n]+)?=", text, re.M)
    if not m:
        return None
    depth, i = 0, m.end()
    while i < len(text):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth <= 0:
                return text[m.start() : i + 1]
        elif ch == "\n" and depth == 0 and text[m.end() : i].strip():
            return text[m.start() : i]
        i += 1
    return text[m.start() :]


def removedguards(repo: str, mb: str, head: str, diff: dict, K: str) -> list[dict]:
    """A lead per removed guard whose condition the head guards nowhere, per removed guard-table entry whose table
    keeps other entries, and per removed memory skip of a test."""
    files = [
        p
        for p, rec in sorted(diff.items())
        if rec.get("removed")
        and (p.endswith(".py") or CXX.search(p))
        and old_path(p, rec)
    ]
    if not files:
        return []
    now = file_texts(repo, head, files)
    was = file_texts(repo, mb, [old_path(p, diff[p]) for p in files])
    out = []
    for path in files:
        rec = diff[path]
        old = (was.get(old_path(path, rec)) or "").split("\n")
        head_text = now.get(path) or ""
        head_guards = _guards(path, head_text)
        removed = dict(rec["removed"])
        py = path.endswith(".py")
        found = []
        memory_skip = PY_TEST.search(path) and not MEMORY_SKIP.search(head_text)
        done: set[int] = set()
        for n, t in sorted(removed.items()):
            if n in done or is_comment(path, t):
                continue
            m = (PY_GUARD_IF if py else CXX_GUARD_IF).match(t)
            if m:
                body = _body(old, n) if n <= len(old) else []
                cond = _norm(m.group(1))
                if (
                    body
                    and all(k in removed for k, _ in body if _.strip())
                    and any(GUARD_EXIT.search(row) for _, row in body)
                    and not any(cond in g for g in head_guards)
                ):
                    done.update(k for k, _ in body)
                    kind = (
                        "memory skip"
                        if memory_skip and any(MEMORY_SKIP.search(r) for _, r in body)
                        else "guard"
                    )
                    found.append(
                        (
                            n,
                            f"removed {kind} `{t.strip()[:80]}`: the head guards that condition nowhere",
                        )
                    )
                continue
            if memory_skip and MEMORY_SKIP.search(t):
                found.append(
                    (
                        n,
                        f"removed memory skip `{t.strip()[:80]}`: the test allocates whatever the device has",
                    )
                )
                continue
            entry = re.match(
                r"^\s*([\"']?[\w.:-]+[\"']?)\s*(?::[^,]*)?,?\s*(?:#.*)?$", t
            )
            if not entry:
                continue
            table = None
            for k in range(n - 1, max(0, n - 200), -1):
                row = old[k - 1] if k <= len(old) else ""
                g = CONSTANT.match(row)
                if g:
                    table = g.group(1) if GUARD_NAME.search(g.group(1)) else None
                    break
                if (
                    row
                    and not row.startswith((" ", "\t"))
                    and not row.strip().startswith((")", "]", "}"))
                ):
                    break
            block = _table_text(head_text, table) if table else None
            if block is not None and entry.group(1) not in block:
                found.append(
                    (
                        n,
                        f"removed `{entry.group(1)}` from {table} while its other entries stay: the case it "
                        "guarded is let through",
                    )
                )
        out += [
            {"at": f"{rel_path(old_path(path, rec), K)}:{n} (merge base)", "what": what}
            for n, what in sorted(set(found))
        ]
    return out


# check -> (function of the run's context, one item, many items, the pass line)
LINE_CHECKS = {
    "rules": (
        lambda c: rules(c.repo, c.mb, c.head, c.diff, c.K, c.v["project_rules"]),
        "line a repository rule bans",
        "lines the repository's rules ban",
        "no added line that a rule of the repository bans",
    ),
    "localpaths": (
        lambda c: localpaths(c.diff, c.K),
        "file with a path of one machine",
        "files with paths of one machine",
        "no absolute path of one machine in added files that are not code",
    ),
    "pylint": (
        lambda c: pylint(c.repo, c.head, c.diff, c.K),
        "Python line that goes wrong quietly",
        "Python lines that go wrong quietly",
        "no added Python line that a lint rule flags",
    ),
    "cpplint": (
        lambda c: cpplint(c.repo, c.head, c.diff, c.K),
        "C/C++ line that goes wrong quietly",
        "C/C++ lines that go wrong quietly",
        "no added C/C++ line that a lint rule flags",
    ),
    "subprocs": (
        lambda c: subprocs(c.repo, c.head, c.diff, c.K),
        "child process started unsafely",
        "child processes started unsafely",
        "no child process that outlives its leader or starts without the environment",
    ),
    "refusaltests": (
        lambda c: refusaltests(c.repo, c.head, c.diff, c.K),
        "refusal test that checks too little",
        "refusal tests that check too little",
        "no added test that accepts any error or skips the cause",
    ),
    "lintleads": (
        lambda c: lintleads(c.repo, c.head, c.diff, c.K),
        "line that often goes wrong quietly",
        "lines that often go wrong quietly",
        "no added line that a lead rule reads",
    ),
    "fallbacks": (
        lambda c: fallbacks(c.repo, c.head, c.diff, c.K, c.v["enumerated_values"]),
        "enumerated value as a silent fallback",
        "enumerated values as silent fallbacks",
        "no enumerated value as a silent fallback in added lines",
    ),
    "removedguards": (
        lambda c: removedguards(c.repo, c.mb, c.head, c.diff, c.K),
        "removed guard",
        "removed guards",
        "no removed guard, guard-table entry or memory skip",
    ),
}
