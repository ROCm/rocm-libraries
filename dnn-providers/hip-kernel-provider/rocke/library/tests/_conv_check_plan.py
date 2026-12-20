# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What ``tests/conv_check.py`` runs: the conv tests the registered CTest
entries select, for one run size.

Nothing here keeps a test list of its own. The registration is listed by
CTest (``rocke.tests.ctest_listing``), each pytest entry's command is mapped
back to the source test files it names (``rocke.tests.entry_selection``),
and only the conv files of ``conv_check_scope.json`` are kept, with the
entry's own ``-m``, ``-k`` and ``--deselect`` filters. The tier of an entry
comes from its labels, the provider categories' included.

Run sizes (:data:`SIZES`):

* ``smoke``: the ``gate`` selection cut to the node-id prefixes of the scope's
  ``smoke`` lists;
* ``gate``: every conv test of the quick and standard entries, and the ones a
  comprehensive entry selects that are not ``exhaustive``;
* ``full``: every conv test of every entry, the ``exhaustive`` ones included.

Paths in this module are relative to the rocke directory and use "/".
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from rocke.tests.entry_selection import (
    Layout,
    arguments_after_interpreter,
    normalized_path,
    runs_pytest,
    selected_test_files,
)

__all__ = [
    "ROCKE",
    "SCOPE_FILE",
    "SIZES",
    "TIERS",
    "Entry",
    "OtherEntry",
    "Scope",
    "SmokeCase",
    "affected_files",
    "changed_paths",
    "combined_marker",
    "conv_entries",
    "conv_files",
    "deduplicate",
    "entries_for_size",
    "group_key",
    "is_conv_file",
    "load_scope",
    "matches_prefix",
    "module_imports",
    "restrict_entries",
    "split_arguments",
    "tier_of",
]

ROCKE = Path(__file__).resolve().parents[2]  # tests -> library -> rocke
SCOPE_FILE = Path(__file__).resolve().with_name("conv_check_scope.json")
SIZES = ("smoke", "gate", "full")
# CI tiers, lowest first: an entry runs in its lowest tier and every one above.
TIERS = ("quick", "standard", "comprehensive")
GPU_LOCK = "rocke_gpu"
EXHAUSTIVE = "exhaustive"

# pytest options whose value is the next argument.
_VALUE_OPTIONS = frozenset(
    {
        "-p",
        "-m",
        "-k",
        "-c",
        "-o",
        "-W",
        "--deselect",
        "--ignore",
        "--ignore-glob",
        "--basetemp",
        "--rootdir",
        "--confcutdir",
        "--rocke-workers",
        "--rocke-reference-operation",
        "--rocke-reference-arch",
        "--rocke-reference-bundle",
        "--rocke-reference-lock",
        "--rocke-reference-variant",
    }
)
# Plugins an installed entry loads that a source run replaces: the runner
# spreads the tests over processes itself, and a source tree has the C++
# engine only when the developer built it (the preflight says which).
_DROPPED_PLUGINS = frozenset(
    {"rocke.tests.ctest_workers", "rocke.tests.require_cpp_engine"}
)
_DROPPED_VALUE_OPTIONS = frozenset({"--rocke-workers"})
# Environment an entry sets that a source run sets itself, or that names a
# path of the install layout.
_DROPPED_ENVIRONMENT = frozenset(
    {"PATH", "PYTHONPATH", "PYTEST_PLUGINS", "PYTEST_ADDOPTS", "HIP_DEVICE_LIB_PATH"}
)


@dataclass(frozen=True)
class SmokeCase:
    """One numeric smoke row: a conv family, the arches it runs on and the
    node-id prefixes that check it."""

    family: str
    arches: tuple[str, ...]
    algorithms: tuple[str, ...]
    tests: tuple[str, ...]


@dataclass(frozen=True)
class Scope:
    """``conv_check_scope.json``."""

    roots: tuple[str, ...]
    name_pattern: re.Pattern[str]
    import_part_pattern: re.Pattern[str]
    include: frozenset[str]
    exclude: frozenset[str]
    conv_entry_pattern: re.Pattern[str]
    smoke_host: tuple[str, ...]
    smoke_numeric: tuple[SmokeCase, ...]
    # (reason pattern, why it is expected, the preflight fact that makes it
    # unexpected when true, or "").
    expected_skips: tuple[tuple[re.Pattern[str], str, str], ...] = ()

    def expected_skip_patterns(
        self, facts: Mapping[str, bool]
    ) -> tuple[tuple[re.Pattern[str], str], ...]:
        """The expected-skip patterns that hold on a machine with ``facts``
        (preflight facts by name): a row whose ``unless`` fact is true does
        not."""
        return tuple(
            (pattern, why)
            for pattern, why, unless in self.expected_skips
            if not (unless and facts.get(unless))
        )

    @property
    def smoke_prefixes(self) -> tuple[str, ...]:
        return self.smoke_host + tuple(
            test for case in self.smoke_numeric for test in case.tests
        )


def load_scope(path: Path = SCOPE_FILE) -> Scope:
    data = json.loads(path.read_text(encoding="utf-8"))
    files = data["conv_files"]
    smoke = data.get("smoke", {})
    return Scope(
        roots=tuple(files["roots"]),
        name_pattern=re.compile(files["name_pattern"]),
        import_part_pattern=re.compile(files["import_part_pattern"]),
        include=frozenset(files.get("include", ())),
        exclude=frozenset(files.get("exclude", ())),
        conv_entry_pattern=re.compile(data["conv_entry_pattern"]),
        smoke_host=tuple(smoke.get("host", ())),
        smoke_numeric=tuple(
            SmokeCase(
                family=row["family"],
                arches=tuple(row.get("arches", ())),
                algorithms=tuple(row.get("algorithms", ())),
                tests=tuple(row["tests"]),
            )
            for row in smoke.get("numeric", ())
        ),
        expected_skips=tuple(
            (re.compile(row["pattern"]), row["why"], row.get("unless", ""))
            for row in data.get("expected_skips", ())
        ),
    )


# ------------------------------------------------------------------ conv files


def module_imports(source: str) -> set[str]:
    """The module paths a module's import statements name: each ``import a.b``,
    and for ``from a.b import c`` both ``a.b`` and ``a.b.c`` (``c`` may be a
    module)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _names_conv_module(name: str, scope: Scope, modules: frozenset[str]) -> bool:
    """Whether an import names a conv module: a dotted part matches the
    scope's pattern, and the part is a package or module (for the last part of
    a from-import, one in ``modules``), not a function that merely mentions
    conv."""
    parts = name.split(".")
    for index, part in enumerate(parts):
        if not scope.import_part_pattern.search(part):
            continue
        if index < len(parts) - 1 or not modules or name in modules:
            return True
    return False


def is_conv_file(
    relative: str, source: str, scope: Scope, modules: frozenset[str] = frozenset()
) -> bool:
    """Whether the test file at ``relative`` (rocke-relative) with ``source`` is
    a conv file of ``scope``. ``modules`` are the dotted names of the modules
    the tree holds, to tell a module from a name imported from one; empty,
    every last part counts. A file that does not parse counts, so that its
    entry collects it and the run fails on it, rather than leave it out."""
    if relative in scope.exclude:
        return False
    if relative in scope.include:
        return True
    if scope.name_pattern.search(Path(relative).name):
        return True
    try:
        imports = module_imports(source)
    except SyntaxError:
        return True
    return any(_names_conv_module(name, scope, modules) for name in imports)


def _tree_modules(rocke: Path) -> frozenset[str]:
    """Dotted names of the Python modules under the import roots of a test."""
    names = set()
    for root in (rocke / "library", rocke / "platform" / "python"):
        for file in root.rglob("*.py"):
            parts = file.relative_to(root).with_suffix("").parts
            names.add(".".join(parts))
            if parts and parts[0] == "tests":
                names.add(".".join(parts[1:]))
    return frozenset(names)


def conv_files(rocke: Path, scope: Scope) -> set[str]:
    """Every conv test file of the tree, rocke-relative."""
    modules = _tree_modules(rocke)
    found = set()
    for root in scope.roots:
        for file in (rocke / root).rglob("test_*.py"):
            relative = file.relative_to(rocke).as_posix()
            source = file.read_text(encoding="utf-8", errors="replace")
            if is_conv_file(relative, source, scope, modules):
                found.add(relative)
    return found | {path for path in scope.include if (rocke / path).is_file()}


# ------------------------------------------------------------------ entries


@dataclass(frozen=True)
class Entry:
    """One registered pytest entry, cut to its conv tests, as a source tree
    runs it. ``targets`` are rocke-relative paths or node ids under ``root``
    (``library`` or ``platform``)."""

    name: str
    tier: str | None
    gpu: bool
    root: str
    targets: tuple[str, ...]
    options: tuple[str, ...] = ()
    marker: str | None = None
    keyword: str | None = None
    deselect: tuple[str, ...] = ()
    environment: tuple[tuple[str, str], ...] = ()

    @property
    def files(self) -> set[str]:
        return {target.split("::", 1)[0] for target in self.targets}


@dataclass(frozen=True)
class OtherEntry:
    """A conv entry this runner cannot run from a source tree, and why."""

    name: str
    tier: str | None
    reason: str


def tier_of(labels: Iterable[str]) -> str | None:
    """The lowest CI tier ``labels`` put an entry in; None when none."""
    labels = set(labels)
    return next((tier for tier in TIERS if tier in labels), None)


@dataclass
class _Arguments:
    paths: list[str] = field(default_factory=list)
    marker: str | None = None
    keyword: str | None = None
    deselect: list[str] = field(default_factory=list)
    ignore: list[str] = field(default_factory=list)
    options: list[str] = field(default_factory=list)
    config: str | None = None


def split_arguments(arguments: Sequence[str]) -> _Arguments:
    """An entry's pytest arguments by role: the paths and node ids it names,
    its last ``-m`` and ``-k``, its ``--deselect`` and ``--ignore`` values,
    its ``-c`` file and every other option, in order (a source run drops the
    plugins it replaces)."""
    split = _Arguments()
    items = iter(arguments)
    for argument in items:
        option, _, value = argument.partition("=")
        if argument in _VALUE_OPTIONS:
            option, value = argument, next(items, "")
        elif not (argument.startswith("--") and value and option in _VALUE_OPTIONS):
            if argument.startswith("-"):
                split.options.append(argument)
            else:
                split.paths.append(argument)
            continue
        if option == "-m":
            split.marker = value
        elif option == "-k":
            split.keyword = value
        elif option == "--deselect":
            split.deselect.append(value)
        elif option == "--ignore":
            split.ignore.append(value)
        elif option == "-c":
            split.config = value
        elif not (
            (option == "-p" and value in _DROPPED_PLUGINS)
            or option in _DROPPED_VALUE_OPTIONS
        ):
            split.options += [option, value]
    return split


def _properties(entry: Mapping) -> dict[str, object]:
    return {prop["name"]: prop["value"] for prop in entry.get("properties", ())}


def _source_path(path: str, layout: Layout, base: str, rocke: Path) -> str | None:
    """The rocke-relative source path of an entry's path argument (a node id
    keeps its suffix), or None when it maps to nothing under rocke."""
    file, sep, node = path.partition("::")
    source = layout.source_of(normalized_path(base + file))
    if source is None:
        return None
    try:
        relative = source.resolve().relative_to(rocke.resolve()).as_posix()
    except ValueError:
        return None
    return relative + sep + node


def _entry_environment(entry: Mapping) -> tuple[tuple[str, str], ...]:
    kept = []
    for setting in _properties(entry).get("ENVIRONMENT", ()) or ():
        name, _, value = setting.partition("=")
        if name in _DROPPED_ENVIRONMENT or "/" in value or value.startswith("."):
            continue
        kept.append((name, value))
    return tuple(sorted(kept))


def conv_entries(
    listed: Iterable[tuple[Mapping, Layout, str]],
    labels: Mapping[str, set[str]],
    conv: set[str],
    scope: Scope,
    rocke: Path = ROCKE,
) -> tuple[list[Entry], list[OtherEntry]]:
    """The conv entries of a registration: each listed entry with the layout
    and base its command paths are in, cut to the files of ``conv``. A pytest
    entry naming paths in both ``library`` and ``platform`` gives one
    :class:`Entry` per root. Returns the entries this runner runs and the conv
    entries it cannot run."""
    entries: list[Entry] = []
    others: list[OtherEntry] = []
    for listed_entry, layout, base in listed:
        name = listed_entry["name"]
        properties = _properties(listed_entry)
        own = set(properties.get("LABELS", ()) or ())
        tier = tier_of(own | labels.get(name, set()))
        command = listed_entry.get("command") or []
        if not command or not runs_pytest(command):
            if scope.conv_entry_pattern.search(name) and name not in {
                other.name for other in others
            }:
                others.append(
                    OtherEntry(
                        name,
                        tier,
                        "a native program, not pytest: run it with "
                        f"`ctest -R ^{name}$` in a provider build",
                    )
                )
            continue
        arguments = arguments_after_interpreter(command)
        split = split_arguments(arguments)
        # The files the paths and --ignore select; which of their tests -m
        # keeps is pytest's to say (selected_test_files reads module marks
        # only), so it is not given -m.
        unfiltered = [a for a in arguments if a != "-m" and a != split.marker]
        selected = {
            path.resolve().relative_to(rocke.resolve()).as_posix()
            for path in selected_test_files(unfiltered, layout, base)
            if rocke.resolve() in path.resolve().parents
        }
        targets: list[str] = []
        for path in split.paths:
            source = _source_path(path, layout, base, rocke)
            if source is None:
                continue
            file = source.split("::", 1)[0]
            if file.endswith(".py"):
                if file in selected and file in conv:
                    targets.append(source)
            else:
                targets += sorted(
                    candidate
                    for candidate in selected & conv
                    if candidate.startswith(file.rstrip("/") + "/")
                )
        if not targets:
            continue
        deselect = []
        for node in split.deselect:
            source = _source_path(node, layout, base, rocke)
            if source is not None:
                deselect.append(source)
        options = list(split.options)
        if split.config is not None:
            config = _source_path(split.config, layout, base, rocke)
            if config is not None:
                options += ["-c", str(rocke / config)]
        gpu = GPU_LOCK in (properties.get("RESOURCE_LOCK") or ()) or "gpu" in own
        by_root: dict[str, list[str]] = {}
        for target in dict.fromkeys(targets):
            by_root.setdefault(target.split("/", 1)[0], []).append(target)
        for root, rooted in sorted(by_root.items()):
            entries.append(
                Entry(
                    name=name,
                    tier=tier,
                    gpu=gpu,
                    root=root,
                    targets=tuple(rooted),
                    options=tuple(options),
                    marker=split.marker,
                    keyword=split.keyword,
                    deselect=tuple(d for d in deselect if d.startswith(root + "/")),
                    environment=_entry_environment(listed_entry),
                )
            )
    return entries, others


def combined_marker(marker: str | None, extra: str) -> str:
    """``-m`` expression keeping what ``marker`` keeps and ``extra`` keeps."""
    return extra if not marker else f"({marker}) and ({extra})"


def entries_for_size(entries: Iterable[Entry], size: str) -> list[Entry]:
    """The entries a run of ``size`` runs, each with the filter that size
    adds: ``gate`` and ``smoke`` run the quick and standard entries as CI
    does and a comprehensive entry's tests that are not exhaustive; ``full``
    runs every entry as registered, an entry no tier labels included."""
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}, expected one of {SIZES}")
    chosen = []
    for entry in entries:
        if size == "full" or entry.tier in ("quick", "standard"):
            chosen.append(entry)
        elif entry.tier == "comprehensive":
            chosen.append(
                replace(
                    entry, marker=combined_marker(entry.marker, f"not {EXHAUSTIVE}")
                )
            )
    return chosen


def matches_prefix(node_id: str, prefixes: Iterable[str]) -> bool:
    """Whether ``node_id`` is one of ``prefixes`` or lies under one: a file,
    a class, a test, or a test with its parameters."""
    for prefix in prefixes:
        if node_id == prefix:
            return True
        if node_id.startswith(prefix) and node_id[len(prefix)] in ":[":
            return True
    return False


def restrict_entries(entries: Iterable[Entry], files: set[str]) -> list[Entry]:
    """``entries`` cut to the targets in ``files``; an entry left with none is
    dropped."""
    kept = []
    for entry in entries:
        targets = tuple(t for t in entry.targets if t.split("::", 1)[0] in files)
        if targets:
            kept.append(replace(entry, targets=targets))
    return kept


def _order(entry: Entry) -> tuple[int, str, str]:
    tier = TIERS.index(entry.tier) if entry.tier in TIERS else len(TIERS)
    return tier, entry.name, entry.root


def deduplicate(
    selections: Mapping[tuple[str, str], Sequence[str]], entries: Iterable[Entry]
) -> tuple[dict[tuple[str, str], list[str]], dict[tuple[str, str], int]]:
    """Each test once: ``selections`` maps an entry's ``(name, root)`` to the
    node ids it selects; a test two entries select runs in the one of the
    lowest tier (then by name). Returns the node ids each entry runs and how
    many of its selection another entry runs."""
    claimed: set[str] = set()
    kept: dict[tuple[str, str], list[str]] = {}
    dropped: dict[tuple[str, str], int] = {}
    for entry in sorted(entries, key=_order):
        key = (entry.name, entry.root)
        mine = [node for node in selections.get(key, ()) if node not in claimed]
        dropped[key] = len(selections.get(key, ())) - len(mine)
        claimed.update(mine)
        kept[key] = mine
    return kept, dropped


def group_key(entry: Entry) -> tuple:
    """Entries with one key run their tests in the same pytest processes: the
    same source root, GPU lock, options and environment."""
    return (entry.root, entry.gpu, entry.options, entry.environment)


# ------------------------------------------------------------------ --changed


def changed_paths(base: str, rocke: Path = ROCKE) -> list[str]:
    """The rocke-relative paths that differ from ``base`` in the working tree
    (committed, staged, unstaged and untracked; both paths of a rename);
    paths outside rocke are left out."""
    top = subprocess.run(
        ["git", "-C", str(rocke), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "-C", top, "diff", "--name-only", "--no-renames", base, "--"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    untracked = subprocess.run(
        ["git", "-C", top, "ls-files", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    prefix = rocke.resolve().relative_to(Path(top).resolve()).as_posix() + "/"
    return sorted({p[len(prefix) :] for p in diff + untracked if p.startswith(prefix)})


# Changed files whose effect on tests no import closure shows.
_UNMAPPED_NAMES = frozenset({"conftest.py", "pytest.ini", "conv_check_scope.json"})


def affected_files(
    changed: Iterable[str],
    conv: set[str],
    closure_of: Mapping[str, set[str]],
    rocke: Path | None = None,
    shared: Iterable[str] = (),
) -> tuple[set[str], list[str]]:
    """The conv test files a change affects, and the changed paths it cannot
    map (a non-Python file, a conftest, a pytest configuration): when that
    list is not empty the mapping cannot be trusted. ``closure_of`` maps each
    conv test file to the rocke-relative files its imports reach. With
    ``rocke``, a changed path gone from that tree (deleted, or renamed away)
    cannot be mapped either: no import closure reaches a missing file, and
    the tests that imported it are the ones it breaks. ``shared`` are the
    files a run reaches besides the tests' own imports (what the conftests
    and the pytest plugins import); a changed one that no conv test imports
    acts on every test in a way no closure shows (which tests are
    exhaustive, how a skip or a time limit is judged), so it cannot be
    mapped either."""
    reached = set(conv).union(*closure_of.values())
    shared_only = set(shared) - reached
    affected: set[str] = set()
    unmapped: list[str] = []
    for path in changed:
        if (
            not path.endswith(".py")
            or Path(path).name in _UNMAPPED_NAMES
            or (rocke is not None and not (rocke / path).exists())
            or path in shared_only
        ):
            unmapped.append(path)
            continue
        if path in conv:
            affected.add(path)
        affected.update(test for test in conv if path in closure_of.get(test, ()))
    return affected, unmapped
