# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host checks of ``tests/conv_check.py``'s planning and reporting: which
tests a registration selects for each size, that a test two entries select
runs once, how skips are classed, the attestation text and the ``--changed``
mapping. No GPU, no build, no pytest subprocess."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest
from rocke.tests.entry_selection import SourceLayout
from rocke.tests.lanes import (
    BUILD_VARIANT,
    SOURCE_TREE,
    TICKET,
    skip_until,
    skip_until_reason,
)
from rocke.tests.run_records import RunRecord

from tests._conv_check_plan import (
    Entry,
    Scope,
    affected_files,
    changed_paths,
    conv_entries,
    deduplicate,
    entries_for_size,
    is_conv_file,
    load_scope,
    matches_prefix,
    split_arguments,
)
from tests import conv_check
from tests._conv_check_report import (
    Outcome,
    SkipClass,
    attestation,
    classify_skip,
    compiler_note,
    file_flags,
    health_findings,
    outcomes,
    skip_groups,
)


def _scope(**changes) -> Scope:
    fields = {
        "roots": ("library/tests",),
        "name_pattern": re.compile(r"conv(?!er)"),
        "import_part_pattern": re.compile(r"^\w*conv\w*$"),
        "include": frozenset(),
        "exclude": frozenset(),
        "conv_entry_pattern": re.compile(r"(^|_)conv(_|$)"),
        "smoke_host": (),
        "smoke_numeric": (),
    }
    fields.update(changes)
    return Scope(**fields)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    tests = tmp_path / "library" / "tests"
    tests.mkdir(parents=True)
    for name in ("test_conv_a.py", "test_conv_b.py", "test_attention.py"):
        (tests / name).write_text("def test_x():\n    pass\n")
    (tests / "test_uses_conv.py").write_text(
        "from kernels.common import conv_direct\n\ndef test_y():\n    pass\n"
    )
    return tmp_path


def _posix(path) -> str:
    """A command path as CTest lists one, with "/" on every system."""
    return str(path).replace("\\", "/")


def _entry(name, paths, *arguments, labels=("standard",), lock=None, command=True):
    properties = [{"name": "LABELS", "value": list(labels)}]
    if lock:
        properties.append({"name": "RESOURCE_LOCK", "value": [lock]})
    entry = {"name": name, "properties": properties}
    if command:
        entry["command"] = [
            "python",
            "-m",
            "pytest",
            *arguments,
            *(_posix(p) for p in paths),
        ]
    return entry


def _plan(tree: Path, listed: list[dict], labels=None):
    tests = tree / "library" / "tests"
    conv = {
        f"library/tests/{f.name}"
        for f in tests.glob("test_*.py")
        if is_conv_file(f"library/tests/{f.name}", f.read_text(), _scope())
    }
    return conv_entries(
        [(e, SourceLayout(), "") for e in listed], labels or {}, conv, _scope(), tree
    )


def test_conv_files_by_name_and_by_imported_module(tree):
    scope = _scope()
    assert is_conv_file("library/tests/test_conv_a.py", "", scope)
    assert not is_conv_file("library/tests/test_attention.py", "import os\n", scope)
    source = "from kernels.common import conv_direct\n"
    modules = frozenset({"kernels.common.conv_direct"})
    assert is_conv_file("library/tests/test_uses_conv.py", source, scope, modules)
    # A function named after conv, imported from an unrelated module, is not
    # a conv module.
    other = "from builders.gdn import ref_conv_state\n"
    assert not is_conv_file("library/tests/test_gdn.py", other, scope, modules)
    assert not is_conv_file(
        "library/tests/test_conv_a.py",
        "",
        _scope(exclude=frozenset({"library/tests/test_conv_a.py"})),
    )
    # A test file that does not parse (a conv file by its imports, maybe)
    # counts, so its collection error fails the run instead of the file
    # dropping out of the selection.
    assert is_conv_file("library/tests/test_helpers.py", source + "def x(:\n", scope)


def test_selection_keeps_conv_files_with_the_entry_filters(tree):
    tests = tree / "library" / "tests"
    listed = [
        _entry(
            "mixed_pytest",
            [tests / "test_conv_a.py::test_x", tests / "test_attention.py", tests],
            "-p",
            "rocke.tests.ctest_shard",
            "-p",
            "rocke.tests.ctest_workers",
            "--rocke-workers",
            "4",
            "-m",
            "not gpu",
            "-k",
            "not slow",
            f"--ignore={_posix(tests / 'test_conv_b.py')}",
            "--timeout=30",
        ),
        _entry("rocke_conv_host", [], command=False, labels=("quick",)),
        _entry("rocke_other_host", [], command=False),
    ]
    entries, others = _plan(tree, listed)
    [entry] = entries
    assert entry.targets == (
        "library/tests/test_conv_a.py::test_x",
        "library/tests/test_conv_a.py",
        "library/tests/test_uses_conv.py",
    )
    assert (entry.marker, entry.keyword, entry.tier, entry.gpu) == (
        "not gpu",
        "not slow",
        "standard",
        False,
    )
    # The runner spreads tests over processes itself.
    assert entry.options == ("-p", "rocke.tests.ctest_shard", "--timeout=30")
    assert [o.name for o in others] == ["rocke_conv_host"]


def test_split_arguments_by_role():
    split = split_arguments(
        ["-m", "a", "--deselect", "x.py::t", "-c", "p.ini", "-v", "x.py", "-k", "b"]
    )
    assert (split.marker, split.keyword, split.config) == ("a", "b", "p.ini")
    assert (split.deselect, split.paths, split.options) == (
        ["x.py::t"],
        ["x.py"],
        ["-v"],
    )


def test_gpu_lock_and_tiers_by_size(tree):
    tests = tree / "library" / "tests"
    listed = [
        _entry("standard_gpu", [tests / "test_conv_a.py"], lock="rocke_gpu"),
        _entry(
            "sweep",
            [tests / "test_conv_b.py"],
            "-m",
            "exhaustive",
            labels=("comprehensive",),
        ),
        _entry("unscheduled", [tests / "test_conv_b.py"], labels=()),
    ]
    entries, _ = _plan(tree, listed)
    assert [e.gpu for e in entries] == [True, False, False]
    gate = {e.name: e.marker for e in entries_for_size(entries, "gate")}
    assert gate == {
        "standard_gpu": None,
        "sweep": "(exhaustive) and (not exhaustive)",
    }
    full = {e.name: e.marker for e in entries_for_size(entries, "full")}
    assert full == {"standard_gpu": None, "sweep": "exhaustive", "unscheduled": None}


def test_a_test_two_entries_select_runs_once_in_the_lower_tier():
    def entry(name, tier):
        return Entry(name, tier, False, "library", ("library/tests/test_conv_a.py",))

    entries = [
        entry("z_comprehensive", "comprehensive"),
        entry("a_standard", "standard"),
    ]
    selections = {
        ("z_comprehensive", "library"): ["t::1", "t::2", "t::3"],
        ("a_standard", "library"): ["t::2", "t::4"],
    }
    kept, dropped = deduplicate(selections, entries)
    assert kept == {
        ("a_standard", "library"): ["t::2", "t::4"],
        ("z_comprehensive", "library"): ["t::1", "t::3"],
    }
    assert dropped[("z_comprehensive", "library")] == 1
    ran = [node for nodes in kept.values() for node in nodes]
    assert len(ran) == len(set(ran))


def test_smoke_prefixes_match_files_classes_and_parameters():
    prefixes = ["a.py::T::t", "b.py"]
    assert matches_prefix("a.py::T::t[p1]", prefixes)
    assert matches_prefix("b.py::anything", prefixes)
    assert not matches_prefix("a.py::T::tail", prefixes)


def test_committed_smoke_cases_name_existing_test_files():
    """Every smoke prefix names a test file of this tree, so a renamed file
    cannot leave smoke silently empty (the runner also flags a smoke file
    that selects no test)."""
    scope = load_scope()
    root = Path(__file__).resolve().parents[2]
    if not (root / "platform" / "tests").is_dir():
        skip_until(SOURCE_TREE, reason="the smoke cases name source-tree paths")
    assert scope.smoke_host and scope.smoke_numeric
    for prefix in scope.smoke_prefixes:
        file, _, test = prefix.partition("::")
        assert (root / file).is_file(), prefix
        name = test.split("::")[-1].split("[")[0]
        assert not name or name in (root / file).read_text(encoding="utf-8"), prefix


def test_skip_classification():
    local = ("gfx950",)
    lane = skip_until_reason(TICKET, reason="a scheduled run")
    assert classify_skip(lane, local) == SkipClass("ticket", True)
    assert classify_skip("needs one of ['gfx942']; found gfx950", local).group == (
        "another arch"
    )
    unexpected = classify_skip("rocke_library_engine is not built", local)
    assert (unexpected.group, unexpected.expected) == ("no lane", False)
    patterns = ((re.compile("engine is not built"), "engine not built"),)
    assert classify_skip("rocke_library_engine is not built", local, patterns).expected
    tool = skip_until_reason(BUILD_VARIANT, reason="missing tool: llvm-objdump")
    assert classify_skip(tool, local).group == "build-variant"
    # A test the quarantine registry holds out is tracked there, not unexpected.
    held = classify_skip(
        "quarantined: ROCm/example#1 on gfx950 (expired 2026-01-01)", local
    )
    assert held == SkipClass("quarantined", True)


def test_expected_skip_rows_can_depend_on_the_machine():
    scope = _scope(expected_skips=((re.compile("x"), "why", "engine_modules"),))
    assert scope.expected_skip_patterns({"engine_modules": False})
    assert not scope.expected_skip_patterns({"engine_modules": True})


def test_outcomes_from_records():
    records = [
        RunRecord("/r/library/tests/a.py", "t1", "ran", "passed"),
        RunRecord("/r/library/tests/a.py", "t2", "ran", "passed"),
        RunRecord("/r/library/tests/a.py", "t2", "ran", "error"),
        RunRecord("/r/library/tests/a.py", "t3", "skipped", "why"),
        RunRecord("/r/library/tests/b.py", "", "collect_error"),
    ]

    def to_node_id(file, node):
        relative = file.removeprefix("/r/")
        return f"{relative}::{node}" if node else relative

    selected = [
        "library/tests/a.py::t1",
        "library/tests/a.py::t2",
        "library/tests/a.py::t3",
        "library/tests/a.py::t4",
        "library/tests/b.py::t",
    ]
    states = {n: o.state for n, o in outcomes(records, to_node_id, selected).items()}
    assert states == {
        "library/tests/a.py::t1": "passed",
        "library/tests/a.py::t2": "error",
        "library/tests/a.py::t3": "skipped",
        "library/tests/a.py::t4": "no result",
        "library/tests/b.py::t": "error",
    }


def test_file_flags_and_skip_groups():
    hardware = "needs one of ['gfx942']; found gfx950"
    results = {
        "a.py::t": Outcome("skipped", hardware),
        "b.py::t1": Outcome("skipped", "not built 1"),
        "b.py::t2": Outcome("skipped", "not built 2"),
        "c.py::t": Outcome("passed"),
    }
    flags = file_flags(results, ["a.py", "b.py", "c.py", "d.py"], ("gfx950",))
    assert flags == {
        "no tests": ["d.py"],
        "all skipped": ["b.py"],
        "needs another arch": ["a.py"],
    }
    groups = skip_groups(results, ("gfx950",))
    assert [(g["group"], g["expected"], g["count"]) for g in groups] == [
        ("no lane", False, 2),
        ("another arch", True, 1),
    ]


def _summary(**changes) -> dict:
    summary = {
        "size": "gate",
        "verdict": "RED",
        "commit": "abc123",
        "dirty": False,
        "branch": "topic",
        "platform": {"host": "Linux x86_64", "gpus": {"gfx950": 2}},
        "selection": "gate: registered conv entries",
        "totals": Counter(passed=10, failed=1, skipped=2, deselected=3),
        "failures": [{"node_id": "library/tests/a.py::t", "state": "failed"}],
        "skip_groups": [
            {"group": "no lane", "expected": False, "count": 2, "reason": "odd"}
        ],
        "not_proven": ["gfx942 cases"],
        "forecast": None,
        "durations": {"wall_s": 12.0},
    }
    summary.update(changes)
    return summary


def test_attestation_names_commit_platform_failures_and_gaps():
    text = attestation(_summary())
    assert "`gate`: RED" in text
    assert "commit: `abc123` on `topic`" in text
    assert "gfx950 x2" in text
    assert "10 passed, 1 failed, 2 skipped, 3 deselected" in text
    assert "`library/tests/a.py::t` (failed)" in text
    assert "2 x odd" in text
    assert "  - gfx942 cases" in text
    clean = attestation(_summary(failures=[], skip_groups=[], not_proven=[]))
    assert "failures" not in clean and "unexpected" not in clean
    assert "  - nothing" in clean
    based = attestation(_summary(base={"commit": "0123456789abcdef", "how": "named"}))
    assert "- base: `0123456789ab`, named" in based


def test_budget_failures_under_another_compiler_are_called_so():
    budget = "library/tests/test_conv_instance_health.py::test_fits[gfx950/x]"
    failures = [{"node_id": budget, "state": "failed"}]
    other = {"llvm_version": "22.0.0", "commit": "f58b06dce1f9", "blessed": False}
    platform = {"host": "Linux x86_64", "gpus": {"gfx950": 2}, "compiler": other}
    text = attestation(_summary(failures=failures, platform=platform))
    assert "1 of them are per-instance budget checks (L1) under a compiler" in text
    blessed = {**platform, "compiler": {**other, "blessed": True}}
    assert "budget checks" not in attestation(
        _summary(failures=failures, platform=blessed)
    )


def test_the_compiler_line_says_whether_the_budgets_are_blessed_for_it():
    blessed = {"llvm_version": "24.0.0", "commit": "22f991168c27", "blessed": True}
    assert compiler_note(blessed) == (
        "LLVM 24.0.0 (22f991168c27), the build the health budgets are blessed for"
    )
    other = {**blessed, "llvm_version": "22.0.0", "blessed": False}
    assert "NOT the build" in compiler_note(other)
    assert "unknown" in compiler_note(None)
    platform = {"host": "Linux x86_64", "gpus": {"gfx950": 2}, "compiler": other}
    assert "; compiler LLVM 22.0.0 (22f991168c27), NOT" in attestation(
        _summary(platform=platform)
    )


def _finding(name: str, severity: str) -> dict:
    return {"id": "i", "finding": name, "detail": "", "severity": severity}


def test_health_findings_put_regressions_first_in_the_attestation():
    doc = {
        "findings": [
            _finding("code changed", "context"),
            _finding("code changed", "context"),
            _finding("registers down", "change"),
            _finding("new spill", "regression"),
            _finding("occupancy down", "regression"),
            _finding("new spill", "regression"),
        ]
    }
    found = health_findings(doc)
    assert [(f["name"], f["class"], f["count"]) for f in found] == [
        ("new spill", "regression", 2),
        ("occupancy down", "regression", 1),
        ("registers down", "change", 1),
        ("code changed", "context", 2),
    ]
    health = {"ran": True, "base": "0123456789abcdef", "touched": 3, "findings": found}
    lines = attestation(_summary(health_diff=health)).splitlines()
    start = next(i for i, line in enumerate(lines) if "kernel health" in line)
    assert "touched the IR of 3 catalog instance(s)" in lines[start]
    assert "`0123456789ab`" in lines[start]
    assert lines[start + 1] == "  - **regression: new spill 2, occupancy down 1**"
    assert lines[start + 2] == "  - change: registers down 1"
    assert lines[start + 3] == "  - context: code changed 2"
    quiet = attestation(_summary(health_diff={**health, "touched": 0, "findings": []}))
    assert "touched the IR of no catalog instance" in quiet
    skipped = attestation(_summary(health_diff={"ran": False, "note": "not run: x"}))
    assert "- kernel health diff: not run: x" in skipped


def test_attestation_counts_launches_cache_and_forecast():
    text = attestation(
        _summary(
            instances_launched={"gfx950": {"fwd": [466, 466], "dgrad": [400, 406]}},
            cache={"hits": 7, "misses": 2, "requests": 9},
            forecast={
                "ran": True,
                "introduced": 1,
                "already_on_base": 4,
                "exit_status": 1,
                "base_comparison": "exact",
                "shown": ["grew: rocke_x"],
            },
        )
    )
    assert (
        "launched individually by a passing test: gfx950 dgrad 400/406, fwd 466/466"
        in text
    )
    assert "- compile cache: 7 hits, 2 misses of 9 requests" in text
    assert "1 finding(s) introduced, 4 already on the base; exit status 1" in text
    assert "  - introduced: grew: rocke_x" in text
    missing = attestation(_summary(forecast={"ran": False, "note": "needs --install"}))
    assert "- CI forecast: needs --install" in missing


def _fake_git(answers: dict[tuple[str, ...], str]):
    """``conv_check._git`` answering from ``answers`` (by its arguments)."""
    return lambda *arguments: answers.get(arguments, "")


def _fake_gh(monkeypatch, answer: str | None, code: int = 0):
    """``gh pr view`` answering ``answer`` (None: no ``gh`` on PATH)."""
    monkeypatch.setattr(
        conv_check.shutil, "which", lambda name: None if answer is None else "gh"
    )
    real_run = subprocess.run

    def run(command, *arguments, **options):
        if command[:3] == ["gh", "pr", "view"]:
            return subprocess.CompletedProcess(command, code, answer or "", "")
        return real_run(command, *arguments, **options)

    monkeypatch.setattr(conv_check.subprocess, "run", run)


_BRANCH = {
    ("rev-parse", "--abbrev-ref", "HEAD"): "users/me/feature",
    ("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"): (
        "origin/users/me/feature"
    ),
    ("config", "branch.users/me/feature.remote"): "origin",
    ("config", "branch.users/me/feature.merge"): "refs/heads/users/me/feature",
}


def test_a_named_base_wins_and_is_given_as_its_commit(monkeypatch):
    _fake_gh(monkeypatch, '{"baseRefName": "develop", "state": "OPEN"}')
    answers = {("rev-parse", "--verify", "HEAD~1^{commit}"): "0123abc"}
    monkeypatch.setattr(conv_check, "_git", _fake_git(answers))
    assert conv_check.resolve_base("HEAD~1") == ("0123abc", "HEAD~1, as named")


def test_the_base_is_the_target_of_the_open_pull_request(monkeypatch):
    _fake_gh(monkeypatch, '{"baseRefName": "users/x/staging", "state": "OPEN"}')
    answers = {**_BRANCH, ("merge-base", "HEAD", "origin/users/x/staging"): "abc"}
    monkeypatch.setattr(conv_check, "_git", _fake_git(answers))
    base, how = conv_check.resolve_base(None)
    assert base == "abc" and "origin/users/x/staging" in how and "pull request" in how
    # A merged pull request names no base: the upstream rule decides.
    _fake_gh(monkeypatch, '{"baseRefName": "users/x/staging", "state": "MERGED"}')
    assert conv_check.resolve_base(None)[0] is None


def test_a_branch_is_never_measured_against_its_own_remote_copy(monkeypatch):
    # After `git push -u` the upstream is the branch's own pushed copy: its
    # merge-base is the last push, and the change would look empty.
    answers = {**_BRANCH, ("merge-base", "HEAD", "origin/users/me/feature"): "pushed"}
    monkeypatch.setattr(conv_check, "_git", _fake_git(answers))
    for gh in (None, ""):  # no gh; gh with no pull request (exit status 1)
        _fake_gh(monkeypatch, gh, code=1)
        base, why = conv_check.resolve_base(None)
        assert base is None and "own remote copy" in why and "--base" in why


def test_an_upstream_of_another_name_is_the_base(monkeypatch):
    _fake_gh(monkeypatch, None)
    answers = {
        **_BRANCH,
        ("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"): (
            "origin/develop"
        ),
        ("config", "branch.users/me/feature.merge"): "refs/heads/develop",
        ("merge-base", "HEAD", "origin/develop"): "def",
    }
    monkeypatch.setattr(conv_check, "_git", _fake_git(answers))
    assert conv_check.resolve_base(None) == (
        "def",
        "the merge-base with the upstream origin/develop",
    )
    del answers[("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")]
    base, why = conv_check.resolve_base(None)
    assert base is None and "no upstream" in why


def _tools(monkeypatch, *present: str) -> None:
    """Make the tools named in ``present`` in this tree and the others not
    (the runner tests them by their files)."""
    here = Path(__file__).resolve()
    nowhere = conv_check._ROCKE / "library" / "tests" / "no_such_tool.py"
    monkeypatch.setattr(
        conv_check,
        "_TOOL_FILES",
        {
            name: (here if name in present else nowhere,)
            for name in conv_check._TOOL_FILES
        },
    )


def test_a_tool_not_in_this_tree_is_named_by_its_missing_file(monkeypatch):
    assert set(conv_check._TOOL_FILES) == set(conv_check._WITHOUT)
    _tools(monkeypatch, "CI forecast")
    absent = conv_check._absent_tools()
    assert set(absent) == {"kernel health", "code-object cache", "coverage map"}
    assert absent["kernel health"] == "library/tests/no_such_tool.py"


def test_a_run_with_no_base_stops_and_asks_for_it(tmp_path, monkeypatch):
    _tools(monkeypatch, "kernel health")
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: (None, "own remote copy"))
    with pytest.raises(SystemExit, match="no base .*own remote copy"):
        conv_check.main(["gate", "--devices", "none", "--out", str(tmp_path / "r")])


def _fake_run(writes: dict[str, str], code: int = 0):
    def run(process, timeout=None):
        for flag, text in writes.items():
            Path(process.command[process.command.index(flag) + 1]).write_text(text)
        process.code = code
        return process

    return run


def test_health_diff_gives_findings_and_the_touched_ids(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    doc = {"findings": [_finding("new spill", "regression")]}
    writes = {"--touched": "a\nb\n", "--json": json.dumps(doc), "-o": "md"}
    monkeypatch.setattr(conv_check, "_run", _fake_run(writes))
    health, touched = conv_check.health_diff(tmp_path, "base", findings=True)
    assert touched == ["a", "b"]
    assert health["ran"] and health["touched"] == 2
    assert health["findings"] == [
        {"name": "new spill", "class": "regression", "count": 1}
    ]
    monkeypatch.setattr(conv_check, "_run", _fake_run({"-o": ""}))
    health, touched = conv_check.health_diff(tmp_path, "base", findings=False)
    assert touched == [] and not health["ran"]
    monkeypatch.setattr(conv_check, "_run", _fake_run({}, code=2))
    (tmp_path / "health" / "touched.txt").unlink()
    health, touched = conv_check.health_diff(tmp_path, "base", findings=True)
    assert touched is None and "FAILED" in health["note"]
    # Its reason, the last line it printed, is in the note.
    (tmp_path / "logs" / "health.log").write_text("conv_health: needs llvm-objdump\n\n")
    health, _ = conv_check.health_diff(tmp_path, "base", findings=True)
    assert "exit status 2: conv_health: needs llvm-objdump; see" in health["note"]


def test_the_forecast_needs_an_install_and_reports_its_counts(tmp_path, monkeypatch):
    _tools(monkeypatch, "CI forecast")
    note = conv_check._forecast(tmp_path, None, None, None)
    assert not note["ran"] and "--install" in note["note"]
    (tmp_path / "logs").mkdir()
    report = {
        "introduced": [{"kind": "grown_entry", "key": "grown_entry:linux:rocke_x"}],
        "already_on_base": [{}, {}],
        "exit_status": 1,
        "base_comparison": "exact",
    }
    monkeypatch.setattr(
        conv_check, "_run", _fake_run({"--json": json.dumps(report)}, code=1)
    )
    found = conv_check._forecast(tmp_path, "install", "base-install", "abc")
    assert (found["introduced"], found["already_on_base"]) == (1, 2)
    assert found["exit_status"] == 1
    assert found["shown"] == ["grown_entry:linux:rocke_x"]


def test_a_forecast_that_cannot_run_names_why(tmp_path, monkeypatch):
    # ci_forecast exits 2, with no report, for an install of another tree.
    _tools(monkeypatch, "CI forecast")
    (tmp_path / "logs").mkdir()

    def run(process, timeout=None):
        process.log.write_text("ci_forecast failed - ...\nbuild and install it again\n")
        process.code = 2
        return process

    monkeypatch.setattr(conv_check, "_run", run)
    found = conv_check._forecast(tmp_path, "install", None, "abc")
    assert not found["ran"]
    assert "exit status 2: build and install it again" in found["note"]
    # A report left from elsewhere is not read as this forecast's.
    (tmp_path / "forecast.json").write_text(json.dumps({"introduced": []}))
    assert not conv_check._forecast(tmp_path, "install", None, "abc")["ran"]


def _empty_run(
    tmp_path,
    monkeypatch,
    *arguments,
    forecast=None,
    health=True,
    size="gate",
    conv=(),
    launched=None,
):
    """``conv_check.main`` on a registration with no entries and no GPU (and
    the conv test files ``conv``): its exit status and summary
    (``--no-health-diff`` unless ``health`` is False)."""
    pre = {
        "devices": {},
        "arches": [],
        "families": {},
        "tools": {},
        "engine_modules": True,
        "shared_engine": True,
        "compiler": None,
        "reference_bundles": {},
        "caches": {},
    }
    monkeypatch.setattr(conv_check, "registration", lambda *_: ([], [], set(conv), ""))
    monkeypatch.setattr(conv_check, "preflight", lambda *_: pre)
    monkeypatch.setattr(conv_check, "_instances_launched", lambda *_: launched)
    monkeypatch.setattr(conv_check, "put_llvm_tools_on_path", lambda: {})
    if forecast is not None:
        monkeypatch.setattr(conv_check, "_forecast", lambda *_: forecast)
    out = tmp_path / "run"
    options = ["--no-health-diff"] if health else []
    status = conv_check.main(
        [size, "--devices", "none", *options, "--out", str(out), *arguments]
    )
    if "--list" in arguments:
        return status, None
    return status, json.loads((out / "summary.json").read_text())


def test_a_forecast_asked_for_and_not_given_is_red(tmp_path, monkeypatch):
    # The base is named: the checkout's own (a pull request, an upstream)
    # is not this test's to depend on.
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: ("0123abc", "named"))
    missing = {"ran": False, "note": "could not run (exit status 2: stale)"}
    status, summary = _empty_run(
        tmp_path, monkeypatch, "--forecast", "--install", "x", forecast=missing
    )
    assert (status, summary["verdict"]) == (1, "RED")


def test_the_forecast_is_given_the_resolved_base(tmp_path, monkeypatch):
    # Its own default is the upstream merge-base, the branch's own pushed
    # copy after `git push -u`.
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: ("0123abc", "named"))
    given = []

    def forecast(out, install, base_install, base):
        given.append(base)
        return {"ran": True, "introduced": 0, "already_on_base": 0, "exit_status": 0}

    monkeypatch.setattr(conv_check, "_forecast", forecast)
    _empty_run(tmp_path, monkeypatch, "--forecast", "--install", "x")
    assert given == ["0123abc"]


def test_without_a_tool_the_run_says_so_and_goes_on(tmp_path, monkeypatch, capsys):
    # Each tool lands on its own: in a tree without them, gate needs no base
    # (it has no health diff to run), --cache exports nothing and loads no
    # plugin, and nothing counts the launched instances.
    _tools(monkeypatch)

    def unexpected(*_):
        raise AssertionError("called a tool that is not in this tree")

    for name in ("resolve_base", "health_diff", "_instances_launched"):
        monkeypatch.setattr(conv_check, name, unexpected)
    status, summary = _empty_run(
        tmp_path, monkeypatch, "--cache", str(tmp_path / "cache"), health=False
    )
    shown = capsys.readouterr().out
    assert (status, summary["verdict"]) == (0, "GREEN")
    assert summary["health_diff"] == {
        "ran": False,
        "note": "not run: library/tests/no_such_tool.py (kernel health) is not "
        "in this tree",
    }
    assert summary["base"] is None and summary["cache"] is None
    assert "compiler" not in summary["platform"]
    assert set(summary["absent_tools"]) == set(conv_check._TOOL_FILES)
    assert "--cache is ignored" in shown
    block = (tmp_path / "run" / "attestation.md").read_text()
    assert "- tools not in this tree (not run): CI forecast (`library/" in block
    assert "- kernel health diff: not run: library/tests/no_such_tool.py" in block
    assert "compiler" not in block.split("- selection")[0]


def test_with_every_tool_the_run_calls_each(tmp_path, monkeypatch):
    _tools(monkeypatch, *conv_check._TOOL_FILES)
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: ("0123abc", "named"))
    called = []

    def health_diff(out, base, findings):
        called.append("health")
        return {"ran": False, "note": "x"}, None

    monkeypatch.setattr(conv_check, "health_diff", health_diff)
    status, summary = _empty_run(
        tmp_path, monkeypatch, "--cache", str(tmp_path / "cache"), health=False
    )
    assert status == 0 and called == ["health"]
    assert summary["base"]["commit"] == "0123abc"
    assert summary["cache"] is not None and summary["absent_tools"] == {}
    assert "tools not in this tree" not in attestation(summary)


def test_without_the_forecast_tool_an_asked_forecast_is_red(tmp_path, monkeypatch):
    # The verdict does not change with a missing tool: a check asked for
    # that did not run is RED.
    _tools(monkeypatch, "kernel health", "code-object cache", "coverage map")
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: ("0123abc", "named"))
    status, summary = _empty_run(tmp_path, monkeypatch, "--forecast", "--install", "x")
    assert (status, summary["verdict"]) == (1, "RED")
    assert "(CI forecast) is not in this tree" in summary["forecast"]["note"]


def test_the_cache_plugin_is_imported_only_when_in_this_tree(tmp_path, monkeypatch):
    scope = _scope(roots=())
    for present, loaded in (((), False), (("code-object cache",), True)):
        _tools(monkeypatch, *present)
        out = tmp_path / str(loaded)
        conv_check._shared_sources(out, scope, [])
        script = (out / "changed" / "pytest_plugins.py").read_text()
        assert (conv_check._CACHE_PLUGIN in script) is loaded


def test_without_the_health_tool_the_preflight_names_no_compiler(monkeypatch, capsys):
    _tools(monkeypatch, "code-object cache", "CI forecast", "coverage map")
    monkeypatch.setattr(conv_check, "_python", lambda *_: "unexpected")
    pre = conv_check.preflight([], None, "gate")
    assert pre["compiler"] is None
    pre["reference_bundles"] = {"gfx950": {"published": ["a"], "installed": []}}
    conv_check._print_preflight(pre, [])
    shown = capsys.readouterr().out
    assert (
        "compiler: not named (library/tests/no_such_tool.py is not in this tree)"
        in shown
    )
    assert "not in this tree: kernel health (library/tests/no_such_tool.py)" in shown


def test_only_per_instance_skips_count_as_idle():
    results = {
        "library/tests/test_conv_instance_numeric.py::test_instance_matches_reference[NOTSET]": Outcome(
            "skipped", "got empty parameter set for (instance)"
        ),
        "library/tests/test_conv_instance_health.py::test_x": Outcome("passed"),
        "library/tests/test_conv_a.py::test_y": Outcome(
            "skipped", "got empty parameter set for (x)"
        ),
    }
    assert conv_check.idle_instance_skips(results) == {
        "library/tests/test_conv_instance_numeric.py::test_instance_matches_reference[NOTSET]"
    }


def test_cache_counters_are_summed_over_sessions(tmp_path):
    for session, (hits, misses) in {"s1": (3, 1), "s2": (0, 2)}.items():
        (tmp_path / f"{session}.json").write_text(
            json.dumps(
                {
                    "requests": hits + misses,
                    "hits": hits,
                    "misses": misses,
                    "compile_seconds": 1.5,
                    "processes": 1,
                }
            )
        )
    (tmp_path / "broken.json").write_text("{")
    totals = conv_check._cache_totals(tmp_path)
    assert (totals["requests"], totals["hits"], totals["misses"]) == (6, 3, 3)
    assert totals["compile_s"] == 3.0 and totals["processes"] == 2


def test_changed_files_map_through_import_closures(tmp_path):
    conv = {"library/tests/test_conv_a.py", "library/tests/test_conv_b.py"}
    closures = {
        "library/tests/test_conv_a.py": {"library/kernels/common/conv_x.py"},
        "library/tests/test_conv_b.py": {"library/kernels/common/conv_y.py"},
    }
    affected, unmapped = affected_files(
        ["library/kernels/common/conv_x.py", "library/tests/test_conv_b.py"],
        conv,
        closures,
    )
    assert (affected, unmapped) == (conv, [])
    affected, unmapped = affected_files(
        ["library/kernels/attention.py"], conv, closures
    )
    assert (affected, unmapped) == (set(), [])
    _, unmapped = affected_files(
        ["library/dispatch/instances/gfx950_fwd.json", "library/tests/conftest.py"],
        conv,
        closures,
    )
    assert unmapped == [
        "library/dispatch/instances/gfx950_fwd.json",
        "library/tests/conftest.py",
    ]
    # A deleted (or renamed-away) module breaks the tests that imported it,
    # and no closure reaches it any more: the mapping cannot be trusted.
    (tmp_path / "library" / "kernels" / "common").mkdir(parents=True)
    (tmp_path / "library" / "kernels" / "common" / "conv_x.py").write_text("")
    affected, unmapped = affected_files(
        ["library/kernels/common/conv_x.py", "library/kernels/common/conv_gone.py"],
        conv,
        closures,
        tmp_path,
    )
    assert affected == {"library/tests/test_conv_a.py"}
    assert unmapped == ["library/kernels/common/conv_gone.py"]
    # A file only a conftest or a pytest plugin imports (which tests are
    # exhaustive, how a time limit is judged) acts on every test.
    shared = {"library/tests/_lanes_of_tests.py", "library/kernels/common/conv_x.py"}
    affected, unmapped = affected_files(
        ["library/tests/_lanes_of_tests.py", "library/kernels/common/conv_x.py"],
        conv,
        closures,
        shared=shared,
    )
    assert affected == {"library/tests/test_conv_a.py"}
    assert unmapped == ["library/tests/_lanes_of_tests.py"]


def test_a_run_folder_that_holds_a_previous_run_is_refused(tmp_path):
    # Its records would be counted as this run's (a stale failure, or a
    # stale pass over a test this run never finished).
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / "1-old.jsonl").write_text("")
    with pytest.raises(SystemExit, match="not empty"):
        conv_check.main(["gate", "--list", "--out", str(tmp_path)])


def test_the_attestation_names_the_revision_the_run_started_on(tmp_path, monkeypatch):
    # A commit made while the tests run is not what they tested.
    heads = iter(["started-on"])

    def git(*arguments):
        if arguments[:1] == ("rev-parse",) and arguments[-1] == "HEAD":
            if "--abbrev-ref" in arguments:
                return "branch"
            return next(heads, "committed-during-the-run")
        return ""

    monkeypatch.setattr(conv_check, "_git", git)
    status, summary = _empty_run(tmp_path, monkeypatch)
    assert (status, summary["commit"]) == (0, "started-on")


def test_an_interrupt_stops_the_test_processes_and_starts_no_other(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(conv_check, "_STOPPING", threading.Event())
    # A test process that started a process of its own (a worker, a pool).
    grandchild = tmp_path / "grandchild.pid"
    code = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(grandchild)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(600)\n"
    )
    sleeper = conv_check._Process(
        "sleeper",
        [sys.executable, "-c", code],
        tmp_path,
        dict(os.environ),
        tmp_path / "sleeper.log",
    )
    thread = threading.Thread(target=conv_check._run, args=(sleeper,))
    thread.start()
    deadline = time.monotonic() + 60
    while not grandchild.is_file() and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    with pytest.raises(KeyboardInterrupt):
        conv_check._stop_children(signal.SIGTERM)
    thread.join(timeout=60)
    assert not thread.is_alive() and sleeper.code != 0
    if os.name == "posix":
        pid = int(grandchild.read_text())
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("the test process's own child outlived the run")
    later = conv_check._Process(
        "later",
        [sys.executable, "-c", "pass"],
        tmp_path,
        dict(os.environ),
        tmp_path / "later.log",
    )
    assert conv_check._run(later).code == conv_check._INTERRUPTED
    assert "not started" in later.log.read_text()


def test_an_interrupt_during_a_spawn_stops_that_child_and_does_not_hang(
    tmp_path, monkeypatch
):
    # The signal is handled on the thread that is inside ``Popen`` holding
    # the lock the handler takes: the handler must neither wait for it for
    # ever nor leave the child that was just started (not yet registered).
    monkeypatch.setattr(conv_check, "_STOPPING", threading.Event())
    monkeypatch.setattr(conv_check, "_CHILDREN", set())
    spawned = []
    real_popen = subprocess.Popen

    def popen_then_interrupt(*arguments, **options):
        child = real_popen(*arguments, **options)
        spawned.append(child)
        signal.raise_signal(signal.SIGINT)
        return child

    monkeypatch.setattr(conv_check.subprocess, "Popen", popen_then_interrupt)
    hung = threading.Event()

    def give_up():  # a handler that waits for its own thread's lock
        hung.set()
        conv_check._CHILDREN_LOCK.release()

    watchdog = threading.Timer(5, give_up)
    process = conv_check._Process(
        "spawning",
        [sys.executable, "-c", "import time; time.sleep(600)"],
        tmp_path,
        dict(os.environ),
        tmp_path / "spawning.log",
    )
    previous = signal.signal(signal.SIGINT, conv_check._stop_children)
    watchdog.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            conv_check._run(process)
    finally:
        watchdog.cancel()
        signal.signal(signal.SIGINT, previous)
        running = [child for child in spawned if child.poll() is None]
        for child in running:
            conv_check._signal_group(child, conv_check._KILL)
            child.wait()
        assert not hung.is_set(), "the handler waited for the lock its thread holds"
        assert spawned and not running, "the child started at the signal was left"
    assert conv_check._STOPPING.is_set()


def test_the_test_a_process_ended_in_is_named(tmp_path):
    # One process ran a, then ended (a time limit, a crash) while b ran; c
    # never started. Another process ran d.
    rocke = conv_check._ROCKE.resolve().as_posix()
    test_file = f"{rocke}/library/tests/test_x.py"

    def line(node, **fields):
        return json.dumps({"file": test_file, "node": node, **fields}) + "\n"

    (tmp_path / "1-a.jsonl").write_text(
        line("a", started=True) + line("a", seconds=1.5) + line("b", started=True)
    )
    (tmp_path / "2-b.jsonl").write_text(line("d", started=True) + line("d", seconds=2))
    seconds, ended_in = conv_check.test_seconds(tmp_path)
    assert ended_in == {"library/tests/test_x.py::b"}
    assert seconds == {
        "library/tests/test_x.py::a": 1.5,
        "library/tests/test_x.py::d": 2,
    }


def test_the_timing_plugin_marks_a_test_before_its_setup(tmp_path):
    from types import SimpleNamespace

    from tests._conv_check_timing import _Times

    times = _Times(tmp_path)
    item = SimpleNamespace(path=tmp_path / "test_x.py", nodeid="test_x.py::t[1]")
    times.pytest_runtest_setup(item)
    times.pytest_unconfigure()
    (row,) = [
        json.loads(x) for x in next(tmp_path.glob("*.jsonl")).read_text().splitlines()
    ]
    assert row == {
        "file": item.path.resolve().as_posix(),
        "node": "t[1]",
        "started": True,
    }


def test_an_import_closure_that_cannot_be_read_is_unknown(tmp_path):
    good, bad = tmp_path / "test_good.py", tmp_path / "test_bad.py"
    good.write_text("import os\n")
    bad.write_text("def broken(:\n")
    assert conv_check._closure_job(str(good), [tmp_path]) == (str(good), set())
    assert conv_check._closure_job(str(bad), [tmp_path]) == (str(bad), None)


def test_changed_paths_of_a_synthetic_tree(tmp_path):
    if shutil.which("git") is None:
        skip_until(BUILD_VARIANT, reason="git is not installed")
    rocke = tmp_path / "repo" / "rocke"
    (rocke / "library").mkdir(parents=True)
    (tmp_path / "repo" / "other.txt").write_text("x")
    (rocke / "library" / "a.py").write_text("a = 1\n")
    (rocke / "library" / "kept.py").write_text("value = 1\n" * 20)

    def git(*arguments):
        subprocess.run(
            ["git", "-C", str(tmp_path / "repo"), *arguments],
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    git("-c", "user.email=a@b", "-c", "user.name=a", "add", ".")
    git("-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "base")
    (rocke / "library" / "a.py").write_text("a = 2\n")
    (rocke / "library" / "new.py").write_text("")
    (tmp_path / "repo" / "other.txt").write_text("y")
    assert changed_paths("HEAD", rocke) == ["library/a.py", "library/new.py"]
    # A rename lists the path it left as well as the one it made.
    git("mv", "rocke/library/kept.py", "rocke/library/moved.py")
    assert changed_paths("HEAD", rocke) == [
        "library/a.py",
        "library/kept.py",
        "library/moved.py",
        "library/new.py",
    ]


# ------------------------------------------------------------------ for a newcomer


def _executables(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / (name + (".exe" if os.name == "nt" else ""))
        path.write_text("")
        path.chmod(0o755)


def test_llvm_tools_off_path_are_found_beside_the_loaded_comgr(tmp_path, monkeypatch):
    # The CI-matched venv has its ROCm's LLVM tools in <rocm>/lib/llvm/bin,
    # off PATH: the runner finds them there and gives the tests that PATH.
    rocm = tmp_path / "venv" / "_rocm_sdk_core"
    _executables(rocm / "lib" / "llvm" / "bin", *conv_check._TOOLS)
    (rocm / "lib" / "libamd_comgr.so.3").write_text("")
    _executables(tmp_path / "bin")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "no_rocm"))
    comgr = str(rocm / "lib" / "libamd_comgr.so.3")
    monkeypatch.setattr(conv_check, "_python", lambda *_: comgr)
    located = conv_check.put_llvm_tools_on_path()
    folder = str((rocm / "lib" / "llvm" / "bin").resolve())
    assert located["folder"] == folder
    assert located["how"] == "the ROCm of the loaded COMGR"
    assert located["missing"] == list(conv_check._TOOLS)
    assert os.environ["PATH"].split(os.pathsep)[-1] == folder
    assert conv_check._child_environment()["PATH"].endswith(folder)
    # On PATH already: nothing to do.
    assert conv_check.put_llvm_tools_on_path() == {"missing": [], "folder": None}


def test_llvm_tool_folders_are_tried_in_order_and_need_every_missing_tool(tmp_path):
    folders = conv_check.llvm_tool_folders(
        str(tmp_path / "a" / "lib" / "libamd_comgr.so"), str(tmp_path / "b")
    )
    hows = [how for _, how in folders]
    assert hows[:4] == ["the ROCm of the loaded COMGR"] * 2 + ["$ROCM_PATH"] * 2
    assert folders[0][0] == (tmp_path / "a" / "lib" / "llvm" / "bin").resolve()
    assert folders[2][0] == tmp_path / "b" / "lib" / "llvm" / "bin"
    # A folder with only some of the missing tools is passed over.
    have = {
        ("llc", None): "/usr/bin/llc",
        ("llvm-objdump", str(folders[0][0])): "x",
        ("llvm-objdump", str(folders[2][0])): "y",
        ("llvm-readelf", str(folders[2][0])): "y",
    }
    which = lambda tool, path=None: have.get((tool, path))  # noqa: E731
    assert conv_check.locate_llvm_tools(conv_check._TOOLS, folders, which) == (
        ["llvm-objdump", "llvm-readelf"],
        folders[2][0],
        "$ROCM_PATH",
    )
    assert conv_check.locate_llvm_tools(conv_check._TOOLS, [], which)[1:] == (None, "")


def _tool_skip(node: str) -> Outcome:
    reason = "HSACO introspection unavailable: missing tool: llvm-objdump, llvm-readelf"
    return Outcome("skipped", skip_until_reason(BUILD_VARIANT, reason=reason))


def test_static_checks_skipped_for_missing_tools_are_named_with_the_fix():
    missing = {"path": None, "fix": "export PATH=/r/lib/llvm/bin:$PATH"}
    pre = {
        "tools": {t: missing for t in conv_check._TOOLS},
        "tools_located": {"searched": ["PATH", "/r/lib/llvm/bin"]},
    }
    results = {
        "library/tests/test_conv_instance_health.py::test_fits[a]": _tool_skip("a"),
        "library/tests/test_conv_instance_health.py::test_fits[b]": _tool_skip("b"),
        "library/tests/test_isa.py::test_x": _tool_skip("x"),
        "library/tests/test_y.py::test_y": Outcome("passed"),
    }
    static = conv_check.static_checks_not_run(results, pre)
    assert (static["skipped"], static["per_instance"]) == (3, 2)
    assert "searched PATH, /r/lib/llvm/bin" in static["text"]
    assert static["fix"] == missing["fix"]
    found = {"path": "/x", "fix": ""}
    assert not conv_check.static_checks_not_run(
        results, {"tools": {t: found for t in conv_check._TOOLS}}
    )
    text = attestation(
        _summary(verdict="GREEN with warnings", static_checks_not_run=static)
    )
    first = text.splitlines()[0]
    assert first.startswith("#### conv_check `gate`: GREEN with warnings: the per-")
    assert "static checks did NOT run" in first and "llvm-objdump" in first
    assert f"; fix: {missing['fix']}" in text


def test_a_run_whose_static_checks_did_not_run_is_not_green(tmp_path, monkeypatch):
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: ("0123abc", "named"))
    static = {
        "missing": ["llc"],
        "skipped": 1,
        "per_instance": 1,
        "text": "t",
        "fix": "f",
    }
    monkeypatch.setattr(conv_check, "static_checks_not_run", lambda *_: static)
    status, summary = _empty_run(tmp_path, monkeypatch)
    assert (status, summary["verdict"]) == (0, "GREEN with warnings")
    assert summary["static_checks_not_run"] == static


def test_an_unexpected_skip_is_shown_with_an_example_and_the_ways_out():
    groups = [
        {
            "group": "no lane",
            "expected": False,
            "count": 3,
            "reason": "skip stride > 1 is not supported (got 2)",
            "examples": ["library/tests/test_d.py::test_c[s2]"],
        }
    ]
    text = attestation(_summary(skip_groups=groups))
    assert "3 x skip stride > 1 is not supported (got 2), e.g. " in text
    assert "`library/tests/test_d.py::test_c[s2]`" in text
    assert "RED for skips:" in text and "--allow-unexpected-skips" in text
    assert "name its lane" in text


def _head_or_skip() -> str:
    """HEAD's commit; the test waits for a git checkout where there is none
    (the install tree is not inside one)."""
    head = conv_check._git("rev-parse", "HEAD")
    if not head:
        skip_until(SOURCE_TREE, reason="this tree is not inside a git checkout")
    return head


def test_a_default_base_that_is_head_itself_stops_and_asks_for_one(
    tmp_path, monkeypatch
):
    _tools(monkeypatch, "kernel health")  # its diff is what needs a base
    head = _head_or_skip()
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: (head, "the upstream"))
    with pytest.raises(SystemExit, match="HEAD itself .*--base"):
        _empty_run(tmp_path, monkeypatch, health=False)


def test_a_named_base_that_is_head_itself_is_said_so(tmp_path, monkeypatch):
    _tools(monkeypatch, "kernel health")
    head = _head_or_skip()
    monkeypatch.setattr(conv_check, "resolve_base", lambda _: (head, "HEAD, as named"))
    health = {"ran": True, "base": head, "touched": 0, "findings": [], "seconds": 1}
    health["markdown"] = "diff.md"
    monkeypatch.setattr(conv_check, "health_diff", lambda *_: (health, []))
    _, summary = _empty_run(tmp_path, monkeypatch, "--base", "HEAD", health=False)
    assert "HEAD itself" in summary["base"]["how"]
    # Not "the change touched no instance": there was nothing to compare.
    text = attestation({**summary, "dirty": False})
    assert "nothing compared: the base is HEAD itself" in text
    assert "touched the IR of no catalog instance" not in text
    dirty = attestation({**summary, "dirty": True})
    assert "HEAD itself: uncommitted edits only" in dirty


def test_a_conv_test_file_no_entry_selects_is_a_finding(tmp_path, monkeypatch, capsys):
    new = "library/tests/test_conv_brand_new.py"
    # A file a pending record names is registered elsewhere (or later).
    pending = "library/tests/test_conv_pinned_reference.py"
    status, _ = _empty_run(tmp_path, monkeypatch, "--list", conv=(new, pending))
    shown = capsys.readouterr().out
    assert status == 0
    assert f"!!! {new}: selected by no entry: add it to an entry in " in shown
    assert f"!!! {pending}" not in shown
    status, summary = _empty_run(tmp_path / "run2", monkeypatch, conv=(new, pending))
    assert (status, summary["verdict"]) == (0, "GREEN with warnings")
    assert summary["unregistered_files"] == [new]
    text = (tmp_path / "run2" / "run" / "attestation.md").read_text()
    assert f"selected by no entry: add it to an entry in `library/tests/" in text
    assert f"  - `{new}`" in text


def test_smoke_says_it_counts_no_launched_instances(tmp_path, monkeypatch):
    # What the records would give: nothing a smoke run launched by itself.
    zero = {"gfx950": {"fwd": [0, 466]}}
    _, summary = _empty_run(tmp_path, monkeypatch, size="smoke", launched=zero)
    assert summary["instances_launched"] is None
    text = (tmp_path / "run" / "attestation.md").read_text()
    assert "launched individually: not counted: smoke runs no per-instance" in text
    assert "0/" not in text


def test_many_failures_are_grouped_by_file_with_counts_first():
    failures = [
        {"node_id": f"library/tests/test_{f}.py::t[{i}]", "state": "failed"}
        for f, n in (("a", 30), ("b", 2)) + tuple((f"c{k}", 1) for k in range(20))
        for i in range(n)
    ]
    failures[0] = {**failures[0], "state": "error"}
    text = attestation(_summary(failures=failures))
    lines = text.splitlines()
    head = lines.index("- failures (52) in 22 test file(s):")
    assert lines[head + 1] == "  - 30 x `library/tests/test_a.py` (failed 29, error 1)"
    assert lines[head + 2] == "  - 2 x `library/tests/test_b.py` (failed 2)"
    assert "  - ... 7 more in 7 other file(s), in summary.json" in lines
    examples = lines.index("- example failures:")
    assert lines[examples + 1] == "  - `library/tests/test_a.py::t[0]` (error)"
    assert sum(line.startswith("  - `library") for line in lines) == 10
