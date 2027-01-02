# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Select Kintsugi tests by prerequisite or cost.

Both suites infer prerequisite markers from skip reasons on a test, its module, its
fixtures and the local helpers they call by name. Tests can also declare markers
directly, including the workload groups used to keep timing checks out of the profiler.

A module that skips as a whole is collected as one test, ``import``, which carries the
module's markers, so a marker deselects it like any other test.

``KINTSUGI_TEST_NO_SKIP=1`` fails a selected test that skips for a prerequisite in ``REASONS``.
A skip for any other reason still passes. ``all`` fails every skip of a selected test.
``KINTSUGI_TEST_REQUIRE=generator,shipped_logic`` stops a run whose selection holds no test of
a named marker. Together they keep a run that deselects what it lacks from passing because a
test skipped for a known prerequisite, or because a whole group of tests left the selection.

This module uses the standard library and pytest only, because the utility's suite imports
it without the generator.
"""

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

MARKERS = {
    "generator": "needs the TensileLite generator (an importable, built rocisa)",
    "origami": "needs the origami-score executable (KINTSUGI_SCORER)",
    "rocm_origami": "needs the origami Python package (rocm-origami)",
    "gpu": "needs a GPU",
    "browser": "needs Chromium and Playwright (KINTSUGI_CHROMIUM)",
    "shipped_logic": "needs the shipped logic tree of a hipBLASLt checkout",
    "docs": "needs Sphinx to build the generated reference",
}
# Declared in each suite's pytest configuration and applied directly to the tests.
WORKLOADS = {"slow", "timing", "resource"}
# What a skip reason contains when that prerequisite is the missing one. No test needs a GPU.
REASONS = {
    "generator": ("TensileLite", "rocisa", "could not import 'tensilelite"),
    "origami": ("origami-score",),
    "rocm_origami": ("requires the origami Python package", "could not import 'origami'"),
    "browser": ("optional browser test", "Playwright"),
    "shipped_logic": ("requires the shipped",),
    "docs": ("requires Sphinx",),
}
NO_SKIP = "KINTSUGI_TEST_NO_SKIP"
REQUIRE = "KINTSUGI_TEST_REQUIRE"
KNOWN_ONLY = {"1", "true", "yes"}


def missing(reason: str) -> list[str]:
    """The markers of the prerequisites a skip reason reports missing."""
    return [name for name, texts in REASONS.items() if any(text in reason for text in texts)]


def _literal(node) -> str | None:
    """The fixed text of a string or f-string expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(part for part in map(_literal, node.values) if part)
    return None


def _reason(call: ast.Call) -> str | None:
    """What a ``pytest.skip`` or ``pytest.importorskip`` call reports; None for any other call.

    A ``pytest.mark.skip`` is not a call that skips. Marks are read from the collected test.
    """
    function = call.func
    name = getattr(function, "attr", getattr(function, "id", None))
    if name not in ("skip", "importorskip"):
        return None
    if getattr(getattr(function, "value", None), "attr", None) == "mark":
        return None
    reason = next((keyword.value for keyword in call.keywords if keyword.arg == "reason"), None)
    if reason is None and name == "skip" and call.args:
        reason = call.args[0]
    text = _literal(reason)
    if text is None and name == "importorskip" and call.args:
        text = f"could not import {_literal(call.args[0])!r}"  # as pytest words it
    return text or ""


class _Source:
    """The functions, the skips and the sibling imports of one file of a test directory."""

    def __init__(self, path: Path):
        self.path = path
        self.functions = {}  # definitions by name, at module level or in a class
        self.imports = {}  # (sibling file, name there) by local name
        self.reasons = set()  # skips outside every function, which skip the whole module
        self._calls = {}
        self._scan(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))

    def _scan(self, node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions.setdefault(child.name, child)
                continue
            if isinstance(child, ast.ImportFrom):
                self.imports.update(self._siblings(child))
            elif isinstance(child, ast.Call) and (reason := _reason(child)) is not None:
                self.reasons.add(reason)
            self._scan(child)

    def _siblings(self, node: ast.ImportFrom) -> dict:
        """The names that ``from .module import name`` binds from a file beside this one."""
        if node.level != 1 or not node.module:
            return {}
        sibling = self.path.with_name(node.module.split(".")[0] + ".py")
        return {alias.asname or alias.name: (sibling, alias.name) for alias in node.names}

    def calls(self, name: str) -> tuple[set, set]:
        """The skip reasons in one function, and the (file, name) pairs it refers to by name."""
        if name not in self._calls:
            definition = self.functions.get(name)
            if definition is None:
                self._calls[name] = (set(), {self.imports[name]} if name in self.imports else set())
                return self._calls[name]
            found, imported, used, bound = set(), {}, set(), set()
            for node in ast.walk(definition):
                if isinstance(node, ast.Call) and (reason := _reason(node)) is not None:
                    found.add(reason)
                elif isinstance(node, ast.ImportFrom):
                    imported.update(self._siblings(node))
                elif isinstance(node, ast.arg):
                    bound.add(node.arg)
                elif isinstance(node, ast.Name):
                    (used if isinstance(node.ctx, ast.Load) else bound).add(node.id)
            # A parameter or a local variable hides the function of the same name.
            used -= bound
            self._calls[name] = (
                found,
                {imported.get(callee, (self.path, callee)) for callee in used},
            )
        return self._calls[name]


class Sources:
    """The parsed files of the test directories, each read once."""

    def __init__(self):
        self._files = {}

    def of(self, path: Path) -> _Source | None:
        if path not in self._files:
            self._files[path] = _Source(path) if path.is_file() else None
        return self._files[path]

    def reach(self, path: Path, name: str) -> set[str]:
        """The skip reasons a function can reach through calls by name, across files."""
        found, seen, pending = set(), set(), [(path, name)]
        while pending:
            target = pending.pop()
            source = self.of(target[0])
            if target in seen or source is None:
                continue
            seen.add(target)
            reasons, callees = source.calls(target[1])
            found |= reasons
            pending.extend(callees)
        return found


def reasons(item, sources: Sources) -> set[str]:
    """Every skip reason a collected test can meet."""
    found = set()
    for mark in item.iter_markers():
        if mark.name in ("skip", "skipif"):
            reason = mark.kwargs.get("reason")
            if reason is None and mark.name == "skip" and mark.args:
                reason = mark.args[0]
            if isinstance(reason, str):
                found.add(reason)
    source = sources.of(item.path)
    found |= source.reasons
    conftest = item.path.with_name("conftest.py")
    names = [getattr(item, "originalname", None) or item.name, *getattr(item, "fixturenames", ())]
    for name in names:
        here = name in source.functions or name in source.imports
        found |= sources.reach(item.path if here else conftest, name)
    return found


def needs(item, sources: Sources) -> list[str]:
    """The markers of the prerequisites a collected test can skip for."""
    return sorted({name for reason in reasons(item, sources) for name in missing(reason)})


def register(config):
    """Declare the markers, leaving alone a name the configuration already describes."""
    policy = os.environ.get(NO_SKIP, "").strip().lower()
    if policy not in KNOWN_ONLY and policy not in {"", "0", "no", "false", "all"}:
        raise pytest.UsageError(f"{NO_SKIP} expects a boolean or all, got {policy!r}")
    # A declaration can carry the marker's arguments, as "gpu(*archs)" does.
    declared = {line.split(":")[0].split("(")[0].strip() for line in config.getini("markers")}
    for name, text in MARKERS.items():
        if name not in declared:
            config.addinivalue_line("markers", f"{name}: {text}")


def mark(items, directory: Path, spared=None):
    """Mark the tests collected from ``directory`` with what each needs.

    A parametrized test carries the markers of all its cases. ``spared`` names the cases that
    need less, as ``file::test[case]``, with the markers each does not take.
    """
    sources = Sources()
    for item in items:
        if item.path.parent == directory:
            unneeded = (spared or {}).get(f"{item.path.name}::{item.name}", ())
            for name in needs(item, sources):
                if name not in unneeded:
                    item.add_marker(name)


class Unavailable(pytest.Item):
    """The one test that stands for a module skipped as a whole."""

    def runtest(self):
        raise AssertionError(f"{self.nodeid} carries a skip mark and never runs")

    def reportinfo(self):
        return self.path, 0, self.name


class Module(pytest.Module):
    """A test module whose whole-module skip is one skipped test, not a collection skip.

    Markers then select it, and ``KINTSUGI_TEST_NO_SKIP`` fails it, as they do any test.
    """

    def before_import(self):
        """Skip here when the module cannot be imported; the default imports it."""

    def collect(self):
        try:
            self.before_import()
            return list(super().collect())
        except pytest.skip.Exception as skipped:
            self.obj = types.ModuleType(self.name)  # nothing imports the file a second time
            unavailable = Unavailable.from_parent(self, name="import")
            unavailable.add_marker(pytest.mark.skip(reason=skipped.msg or ""))
            return [unavailable]


def require(report):
    """Fail a selected test that skipped under the requested policy."""
    policy = os.environ.get(NO_SKIP, "").strip().lower()
    if not report.skipped or hasattr(report, "wasxfail"):
        return
    if policy == "all":
        reason = report.longrepr[2] if isinstance(report.longrepr, tuple) else report.longrepr
        report.outcome = "failed"
        report.longrepr = f"{reason}\n{NO_SKIP}=all forbids skipping selected tests"
        return
    if policy not in KNOWN_ONLY or not isinstance(report.longrepr, tuple):
        return
    reason = report.longrepr[2]
    if names := missing(reason):
        report.outcome = "failed"
        report.longrepr = f"{reason}\n{NO_SKIP} is set: provide {', '.join(names)} or deselect it"


def require_groups(items):
    """Under ``KINTSUGI_TEST_REQUIRE``, stop a run that selected no test of a named marker."""
    names = [name.strip() for name in os.environ.get(REQUIRE, "").split(",") if name.strip()]
    if unknown := [name for name in names if name not in MARKERS and name not in WORKLOADS]:
        raise pytest.UsageError(f"{REQUIRE} names no prerequisite marker: {', '.join(unknown)}")
    selected = {mark.name for item in items for mark in item.iter_markers()}
    if lost := [name for name in names if name not in selected]:
        raise pytest.UsageError(f"{REQUIRE}: no selected test carries {', '.join(lost)}")


def generator_available() -> bool:
    """Whether a built rocisa is installed.

    False without rocisa, and for the sources that a checkout holds beside TensileLite, which
    import as an empty namespace package. A built rocisa that fails to import is not absent,
    and the import that needs it reports the failure.
    """
    spec = importlib.util.find_spec("rocisa")
    return spec is not None and spec.origin is not None


def hide_unbuilt_rocisa(config):
    """Report rocisa's sources as an absent rocisa until the run ends.

    Without a build the generator fails on first use, on an import error that is not a missing
    module. Tests ask whether rocisa is missing, not whether it is empty.
    """
    spec = importlib.util.find_spec("rocisa")
    if spec is not None and spec.origin is None:
        patch = pytest.MonkeyPatch()
        patch.setitem(sys.modules, "rocisa", None)
        config.add_cleanup(patch.undo)
