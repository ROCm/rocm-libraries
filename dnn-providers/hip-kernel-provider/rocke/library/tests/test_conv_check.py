# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host checks of ``tests/conv_check.py``'s planning and reporting: which
tests a registration selects for each size, that a test two entries select
runs once, how skips are classed, the attestation text and the ``--changed``
mapping. No GPU, no build, no pytest subprocess."""

from __future__ import annotations

import re
import shutil
import subprocess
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
from tests._conv_check_report import (
    Outcome,
    SkipClass,
    attestation,
    classify_skip,
    file_flags,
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


def test_changed_files_map_through_import_closures():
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


def test_changed_paths_of_a_synthetic_tree(tmp_path):
    if shutil.which("git") is None:
        skip_until(BUILD_VARIANT, reason="git is not installed")
    rocke = tmp_path / "repo" / "rocke"
    (rocke / "library").mkdir(parents=True)
    (tmp_path / "repo" / "other.txt").write_text("x")
    (rocke / "library" / "a.py").write_text("a = 1\n")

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
