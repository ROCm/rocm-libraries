# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The CI forecast reads the time check's failures, tells the branch's from the
base's, and writes the fixes in the time check's own format.

``rocke/tools/ci_forecast.py`` runs ``check_entry_times.py check`` and parses
its ``FAIL`` lines, so the cases that parse take those lines from the check's
own functions: a change to a message fails here, not in a forecast that
silently reads it as an unknown finding. Everything else is pure host logic on
synthetic data.
"""

from __future__ import annotations

import datetime
import json
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
from rocke.assets import platform_root
from rocke.tests.ci_shard import ACTIVATION_FLAG, ShardKeyListing
from rocke.tests.lanes import SOURCE_TREE, skip_until
from rocke.tests.source_modules import load_entry_time_check, load_module_from_path

TOOLS = Path(__file__).resolve().parent
check = load_entry_time_check(TOOLS)
_FORECAST_PATHS = (
    platform_root().parent / "tools" / "ci_forecast.py",
    TOOLS / "ci_forecast.py",
)
_FORECAST = next((path for path in _FORECAST_PATHS if path.is_file()), None)
if check is None or _FORECAST is None:
    skip_until(
        SOURCE_TREE,
        reason="rocke/tools/ci_forecast.py is absent from this platform-only tree",
    )
forecast = load_module_from_path("ci_forecast", _FORECAST)

_, STANDARD = check.CI_TIERS
SPLIT = [
    "python",
    "-m",
    "pytest",
    "-p",
    "rocke.tests.ctest_shard",
    ACTIVATION_FLAG,
    "tests",
]


def _entry(name: str, labels=("standard",), command=None, **properties):
    listed = [{"name": "LABELS", "value": list(labels)}]
    listed += [{"name": key, "value": value} for key, value in properties.items()]
    return {"name": name, "command": command or SPLIT, "properties": listed}


def _fail_lines() -> list[str]:
    """One ``FAIL`` line of each kind, as ``check`` prints it, made by the
    check's own functions."""
    entries = check.registered_entries(
        [
            _entry("rocke_grown"),
            _entry("rocke_slow", TIMEOUT=5000.0),
            _entry("rocke_untimed"),
        ]
    )
    column = {
        "linux": {
            "sources": {"test data": ["rocke_grown", "rocke_slow"]},
            "seconds": {"rocke_grown": 100.0, "rocke_slow": 2400.0},
            "test_counts": {"rocke_grown": 3},
        }
    }
    keys = {"rocke_grown": ShardKeyListing({f"t{i}": f"t{i}" for i in range(5)})}
    verdicts = check.evaluate_tiers(entries, column, keys, tiers=[STANDARD])
    breaches = check.tier_breaches(entries, column, verdicts, tiers=[STANDARD])
    breaches += check.grown_entry_breaches(keys, column)
    return [f"{number}: FAIL {breach}" for number, breach in enumerate(breaches, 1)]


def test_every_fail_line_of_the_check_parses_into_a_typed_finding() -> None:
    output = forecast.parse_check_output(
        "113: linux standard (4 shard(s)): 1 / 2 / 3 / 4 s per shard, ...\n"
        + "\n".join(_fail_lines())
    )
    kinds = {finding.kind for finding in output.findings}
    assert "other" not in kinds, [f.text for f in output.findings if f.kind == "other"]
    assert {
        "grown_entry",
        "untimed_entry",
        "timeout_over_cap",
        "entry_over_budget",
        "shard_over_limit",
    } <= kinds
    [grown] = [f for f in output.findings if f.kind == "grown_entry"]
    assert (grown.column, grown.entry, grown.collected, grown.recorded) == (
        "linux",
        "rocke_grown",
        5,
        3,
    )
    shard = next(f for f in output.findings if f.kind == "shard_over_limit")
    assert shard.shard == 1 and shard.seconds > STANDARD.budget_seconds
    assert len(output.projections) == 1


def test_an_unknown_fail_line_is_kept_as_its_own_finding() -> None:
    [finding] = forecast.parse_check_output("FAIL something new\n").findings
    assert (finding.kind, finding.text) == ("other", "something new")


def _grown(collected: int, recorded: int = 10, entry: str = "rocke_a"):
    return forecast.Finding(
        "grown_entry",
        f"grown_entry:linux:{entry}",
        "t",
        column="linux",
        entry=entry,
        collected=collected,
        recorded=recorded,
    )


def _shard(seconds: float):
    return forecast.Finding(
        "shard_over_limit",
        "shard_over_limit:linux:standard:1",
        "t",
        column="linux",
        tier="standard",
        shard=1,
        seconds=seconds,
    )


def _origins(classified) -> list[str]:
    return [item.origin for item in classified]


def test_without_a_change_every_finding_is_the_bases() -> None:
    classified = forecast.classify([_grown(12), _shard(600)], [], "same")
    assert _origins(classified) == ["base", "base"]


def test_a_base_install_judges_by_how_bad_the_base_is() -> None:
    base = [_grown(12), _shard(560)]
    head = [_grown(12), _grown(14, entry="rocke_b"), _shard(560), _shard(580)]
    assert _origins(forecast.classify(head[:3], base, "base-install")) == [
        "base",
        "introduced",
        "base",
    ]
    assert _origins(forecast.classify([_grown(13)], base, "base-install")) == [
        "introduced"
    ]
    # A shard over its limit on the base stays the base's when the head is
    # slower still; the reason gives the difference.
    (worse,) = forecast.classify([head[3]], base, "base-install")
    assert worse.origin == "base" and "+20.0 s" in worse.basis


def test_the_approximation_judges_an_entry_by_what_the_change_touches() -> None:
    touched = {"rocke_b": "the change edits its test file test_b.py"}
    head = [_grown(12), _grown(12, entry="rocke_b"), _shard(560)]
    classified = forecast.classify(head, [_shard(560)], "approximate", touched)
    assert _origins(classified) == ["base", "introduced", "base"]
    assert "test_b.py" in classified[1].basis
    assert _origins(forecast.classify([_shard(570)], [_shard(560)], "approximate")) == [
        "base"
    ]
    assert _origins(forecast.classify([_shard(570)], [], "approximate")) == [
        "introduced"
    ]
    with pytest.raises(ValueError, match="mode="):
        forecast.classify([], [], "guess")


def test_the_scale_fix_writes_what_the_check_then_accepts() -> None:
    times = {
        "linux": {
            "sources": {"CI run 1": ["rocke_a", "rocke_b"]},
            "seconds": {"rocke_a": 10.0, "rocke_b": 3.0},
            "test_counts": {"rocke_a": 100, "rocke_b": 7},
            "tests_measured": ["rocke_a", "rocke_b"],
        },
        "windows": {"sources": {"w": ["rocke_a"]}, "seconds": {"rocke_a": 9.0}},
    }
    source = forecast.scale_source("linux", "abc1234", datetime.date(2026, 1, 2))
    scaled = forecast.scaled_entry_times(
        times, "linux", {"rocke_a": (100, 150)}, source, check.recorded_sources
    )
    linux = scaled["linux"]
    assert linux["seconds"] == {"rocke_a": 15.0, "rocke_b": 3.0}
    assert linux["test_counts"] == {"rocke_a": 150, "rocke_b": 7}
    assert linux["sources"] == {"CI run 1": ["rocke_b"], source: ["rocke_a"]}
    assert linux["tests_measured"] == ["rocke_b"]
    assert "estimate, not a measurement" in source
    assert scaled["windows"] == times["windows"]
    assert times["linux"]["seconds"]["rocke_a"] == 10.0
    assert check.source_breaches("linux", linux) == []
    keys = {"rocke_a": ShardKeyListing({f"t{i}": "k" for i in range(150)})}
    assert check.grown_entry_breaches(keys, {"linux": linux}) == []
    with pytest.raises(ValueError, match="selects more tests"):
        forecast.scaled_entry_times(
            times, "linux", {"rocke_b": (7, 7)}, source, check.recorded_sources
        )


def test_the_fix_list_names_each_command_once() -> None:
    findings = [_grown(12), _grown(13, entry="rocke_b"), _shard(600)]
    lines = forecast.fix_list(findings, "tools/ci_forecast.py", "INSTALL", True)
    assert lines[0] == (
        "estimate now: python tools/ci_forecast.py --install INSTALL --fix scale "
        "--include-base --entry rocke_a --entry rocke_b"
    )
    assert any(
        "record-ci --pr <number> --entry rocke_a --entry rocke_b" in line
        for line in lines
    )
    assert sum("cheaper" in line for line in lines) == 1
    assert "--include-base" not in forecast.fix_list(findings, "t", "I", False)[0]


def test_a_registration_change_touches_only_the_entry_it_names() -> None:
    lines = ["  NAME rocke_pytest_other_x", "add_test(rocke_pytest_other python)"]
    found = forecast.entry_names_in_lines(
        ["rocke_pytest_other", "rocke_pytest", "rocke_pytest_other_x"], lines
    )
    assert sorted(found) == ["rocke_pytest_other", "rocke_pytest_other_x"]


def test_an_installed_test_file_maps_back_to_its_source(tmp_path) -> None:
    library = tmp_path / "library" / "tests" / "test_a.py"
    platform = tmp_path / "platform" / "tests" / "tools" / "test_b.py"
    for path in (library, platform):
        path.parent.mkdir(parents=True)
        path.write_text("")
    assert (
        forecast.installed_to_source("tests/library/tests/test_a.py", tmp_path)
        == library
    )
    assert forecast.installed_to_source("tests/tools/test_b.py", tmp_path) == platform
    assert forecast.installed_to_source("tests/tools/test_c.py", tmp_path) is None


def test_a_test_file_moved_into_an_entry_touches_the_entry(tmp_path) -> None:
    # The change moves test_moved.py into the entry's list: the changed line
    # names the file, the file itself is unchanged.
    install, rocke = tmp_path / "install", tmp_path / "rocke"
    for path in (
        install / "tests" / "library" / "tests" / "test_moved.py",
        rocke / "library" / "tests" / "test_moved.py",
    ):
        path.parent.mkdir(parents=True)
        path.write_text("def test_a():\n    pass\n")
    entry = {
        "name": "rocke_a",
        "command": ["python", "-m", "pytest", "tests/library/tests/test_moved.py"],
        "properties": [{"name": "WORKING_DIRECTORY", "value": str(install)}],
    }
    touched = forecast.touched_entries(
        [entry], ["rocke_a"], [rocke / "x.cmake"], ['    "test_moved.py"'], rocke
    )
    assert "test_moved.py" in touched["rocke_a"]
    assert _origins(
        forecast.classify([_grown(12)], [_grown(12)], "approximate", touched)
    ) == ["introduced"]
    assert (
        forecast.touched_entries(
            [entry], ["rocke_a"], [rocke / "x.cmake"], ['    "test_other.py"'], rocke
        )
        == {}
    )


def test_closures_are_computed_by_spawned_workers_too(tmp_path, monkeypatch) -> None:
    # Windows and macOS spawn the closure workers, which import this tool by
    # name; the test loads it by path, so only the tool's own care makes that
    # import work. Linux forks by default: spawn is asked for here.
    import multiprocessing

    monkeypatch.setattr(
        forecast, "_WORKER_CONTEXT", multiprocessing.get_context("spawn")
    )
    scripts = []
    for name in ("test_a.py", "test_b.py"):
        script = tmp_path / name
        script.write_text("import json\n\n\ndef test_x():\n    pass\n")
        scripts.append(str(script))
    # No serial fallback: the pool itself must do it.
    closures = forecast._closures_of(scripts, serial_fallback=False)
    assert closures == [forecast._closure_files(script) for script in scripts]
    assert all(closures)


def test_an_untimed_entry_the_base_never_names_is_the_changes() -> None:
    # A new platform pytest group registers rocke_pytest_<group>, a name no
    # changed line spells: it is new because the base never names it.
    listed = subprocess.run(
        ["git", "-C", str(forecast.ROCKE_DIR), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0 or not (forecast.ROCKE_DIR / "platform").is_dir():
        # An installed copy of the tool may still sit inside a checkout (a build
        # tree under the repository): its own tree is not the tracked rocKE one.
        skip_until(SOURCE_TREE, reason="the forecast's tree is not a rocKE checkout")
    repo = Path(listed.stdout.strip())
    # Built here, so this file (in the tree at HEAD) never spells it.
    absent = "rocke_pytest_" + "no_such_group"
    found = forecast.new_entries(repo, "HEAD", ["rocke_pytest_core", absent])
    assert list(found) == [absent]
    untimed = forecast.Finding(
        "untimed_entry",
        f"untimed_entry:linux:{absent}",
        "t",
        column="linux",
        entry=absent,
    )
    assert _origins(forecast.classify([untimed], [untimed], "approximate", found)) == [
        "introduced"
    ]


def test_an_install_of_another_tree_is_found_out(tmp_path) -> None:
    # A stale install would be judged as the branch's: its old test counts
    # hide what the branch grew.
    installed = {
        "tests/library/tests/test_a.py": b"a",
        "tests/tools/test_b.py": b"b",
        "rocke/runtime/x.py": b"x",
        "tests/generated.py": b"g",  # no source: not judged
    }
    for relative, data in installed.items():
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes(data)
    tree = {
        "library/tests/test_a.py": b"a",
        "platform/tests/tools/test_b.py": b"b",
        "platform/python/rocke/runtime/x.py": b"x",
    }
    assert forecast.stale_install(tmp_path, tree.get) == []
    assert forecast.stale_install(
        tmp_path, {**tree, "platform/python/rocke/runtime/x.py": b"y"}.get
    ) == ["rocke/runtime/x.py differs from the source tree"]
    assert forecast.stale_install(
        tmp_path, tree.get, added=["library/tests/test_new.py", "library/data.json"]
    ) == ["library/tests/test_new.py of the source tree is not in the install"]
    assert forecast.stale_install(
        tmp_path, tree.get, removed=["platform/tests/tools/test_b.py"]
    ) == ["tests/tools/test_b.py is in the install, not in the source tree"]


def test_ctest_failures_and_ci_shard_jobs_are_read_from_their_listings() -> None:
    output = (
        "90% tests passed, 2 tests failed out of 20\n\n"
        "The following tests FAILED:\n"
        "\t 12 - rocke_a (Failed)                  standard\n"
        "\t 14 - rocke_b (Timeout)\n"
        "Errors while running CTest\n"
    )
    assert forecast.failed_ctest_entries(output) == {
        "rocke_a": "Failed",
        "rocke_b": "Timeout",
    }
    prefix = "Test hipkernelprovider / Test hipkernelprovider"
    jobs = [
        {
            "databaseId": 1,
            "conclusion": "failure",
            "name": f"Linux::release / Test gfx94X-dcgpu / {prefix} (shard 2/4) (gfx94X-dcgpu)",
        },
        {
            "databaseId": 2,
            "conclusion": "success",
            "name": f"Linux::release / Test gfx950-dcgpu / {prefix} (shard 1/4) (gfx950-dcgpu)",
        },
        {
            "databaseId": 3,
            "conclusion": "cancelled",
            "name": f"Windows::release / Test gfx110X-all / {prefix} (shard 1/4) (gfx110X-all)",
        },
        {
            "databaseId": 4,
            "conclusion": "success",
            "name": f"Windows::release / Test gfx110X-all / {prefix} (shard 3/4) (gfx110X-all)",
        },
    ]
    assert [(j.job, j.column, j.index) for j in forecast.shard_jobs(7, jobs)] == [
        (1, "linux", 2),
        (4, "windows", 3),
    ]


def test_the_report_has_its_three_sections_and_the_json_its_fields(tmp_path) -> None:
    classified = forecast.classify([_grown(12)], [], "same")
    text = forecast.render_report(classified, ["Windows"], ["head"], "t.py", "I")
    assert "== Introduced by this branch: 0" in text
    assert "== Already on the base: 1" in text
    assert "== Cannot forecast\n- Windows" in text
    record = forecast._finding_record(classified[0], "t.py", "I")
    assert json.loads(json.dumps(record))["origin"] == "base"


def test_only_a_registration_file_registers_an_entry() -> None:
    diff = (
        "diff --git a/r/tests/ctest_lists.cmake b/r/tests/ctest_lists.cmake\n"
        "--- a/r/tests/ctest_lists.cmake\n+++ b/r/tests/ctest_lists.cmake\n"
        "@@ -1 +1 @@\n-  NAME rocke_a\n+  NAME rocke_b\n"
        "diff --git a/r/tests/test_x.py b/r/tests/test_x.py\n"
        "+++ b/r/tests/test_x.py\n@@ -0,0 +1 @@\n+ENTRY = 'rocke_c'\n"
    )
    assert forecast.registration_lines(diff) == ["  NAME rocke_a", "  NAME rocke_b"]


def test_a_ci_log_keeps_the_lines_the_record_reads() -> None:
    stamp = "2026-01-01T00:00:00.0000000Z "
    lines = [
        "        Start   2: hip_kernel_provider_tests_standard_suite",
        "2: [ RUN      ] Suite.Case",
        "        Start 113: rocke_pytest_other",
        "113: ===== 3 passed in 1.00s =====",
        "  1/329 Test   #2: hip_kernel_provider_tests_standard_suite ...   Passed   1.00 sec",
        "unrelated step output",
    ]
    kept = forecast.RockeLogFilter()
    assert [kept.keeps(stamp + line) for line in lines] == [
        True,
        False,
        True,
        True,
        True,
        False,
    ]
    assert forecast.RockeLogFilter(["113"]).keeps(lines[3])


def _git_repo(tmp_path: Path) -> Path:
    """A clone-like repo: main (one commit) and feature (one more) on the
    remote origin, feature checked out and tracking its own remote copy (as
    after ``git push -u``)."""
    if shutil.which("git") is None:
        skip_until(SOURCE_TREE, reason="git is not installed")
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *arguments],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q", "-b", "main")
    git("commit", "-q", "--allow-empty", "-m", "base")
    git("checkout", "-q", "-b", "feature")
    git("commit", "-q", "--allow-empty", "-m", "change")
    git("remote", "add", "origin", str(repo))
    git("update-ref", "refs/remotes/origin/main", "main")
    git("update-ref", "refs/remotes/origin/feature", "feature")
    git("config", "branch.feature.remote", "origin")
    git("config", "branch.feature.merge", "refs/heads/feature")
    return repo


def _fake_gh(tmp_path: Path, output: str, status: int = 0) -> list[str]:
    script = tmp_path / "fake_gh.py"
    script.write_text(
        f"import sys\nsys.stdout.write({output!r})\nsys.exit({status})\n",
        encoding="utf-8",
    )
    return [sys.executable, str(script)]


def test_the_base_is_never_the_branchs_own_remote_copy(tmp_path) -> None:
    repo = _git_repo(tmp_path)
    main = subprocess.run(
        ["git", "rev-parse", "main"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    # --base wins over everything.
    gh = _fake_gh(tmp_path, json.dumps({"baseRefName": "x", "state": "OPEN"}))
    assert forecast.resolve_base(repo, "origin/main", gh) == (
        main,
        "origin/main",
        "--base",
    )
    # The open pull request's base branch, on the branch's remote.
    gh = _fake_gh(
        tmp_path, json.dumps({"baseRefName": "main", "number": 7, "state": "OPEN"})
    )
    sha, ref, how = forecast.resolve_base(repo, None, gh)
    assert (sha, ref) == (main, "origin/main") and "#7" in how
    # A pull request base this clone has not fetched is refused.
    gh = _fake_gh(
        tmp_path, json.dumps({"baseRefName": "gone", "number": 7, "state": "OPEN"})
    )
    with pytest.raises(RuntimeError, match="not in this clone"):
        forecast.resolve_base(repo, None, gh)
    # No gh, no pull request, a closed one: the upstream is the branch's own
    # copy, so the forecast asks for --base instead of comparing with it.
    closed = json.dumps({"baseRefName": "main", "number": 7, "state": "MERGED"})
    for gh in (
        None,
        _fake_gh(tmp_path, "no pull request", 1),
        _fake_gh(tmp_path, closed),
    ):
        with pytest.raises(RuntimeError, match="own copy on its remote.*--base"):
            forecast.resolve_base(repo, None, gh)
    # An upstream that is another branch is the base.
    subprocess.run(
        ["git", "config", "branch.feature.merge", "refs/heads/main"],
        cwd=repo,
        check=True,
    )
    assert forecast.resolve_base(repo, None, None) == (
        main,
        "origin/main",
        "the upstream branch",
    )


def test_a_job_without_a_log_is_reported_as_such(tmp_path, monkeypatch) -> None:
    def missing(url: str) -> int:
        raise urllib.error.HTTPError(
            url, 404, "The specified blob does not exist.", None, None
        )

    monkeypatch.setattr(forecast, "_log_url", lambda job, repo, token: "u")
    monkeypatch.setattr(forecast, "_log_size", missing)
    job = forecast.ShardJob(1, 2, "linux", 1, 4, "failure")
    with pytest.raises(forecast.LogAbsent, match="job 2 has no log"):
        forecast._download(job, "o/r", tmp_path, "token")
    assert list(tmp_path.iterdir()) == []  # no empty .parts directory left


def test_an_interrupted_forecast_removes_its_scratch_directory(
    tmp_path, monkeypatch
) -> None:
    scratch = tmp_path / "scratch"

    def interrupted(arguments, created):
        scratch.mkdir()
        created.append(scratch)
        raise KeyboardInterrupt

    monkeypatch.setattr(forecast, "_forecast", interrupted)
    with pytest.raises(KeyboardInterrupt):
        forecast.forecast(None)
    assert not scratch.exists()


def test_a_shard_over_its_limit_on_the_base_is_the_bases_at_the_boundary() -> None:
    # Budget 540 s: the base projects 540.4 s (printed 540), the head 540.8 s
    # (printed 541). Both are over, so the finding is the base's.
    (judged,) = forecast.classify([_shard(540.8)], [_shard(540.4)], "base-install")
    assert judged.origin == "base"
    assert "540.8 s, +0.4 s" in judged.basis
    # As the check prints them, in whole seconds: 541 against 540.
    assert _origins(
        forecast.classify([_shard(541)], [_shard(540)], "base-install")
    ) == ["base"]
    # The same shard within its limit on the base (no base finding): the
    # branch put it over.
    (judged,) = forecast.classify([_shard(540.8)], [], "base-install")
    assert judged.origin == "introduced"


def test_the_help_and_the_parser_agree_on_the_commands(capsys) -> None:
    # Each command line the module docstring and --help show parses.
    for argv in (
        ["--install", "P"],
        ["forecast", "--install", "P", "--base", "R", "--fix", "scale"],
        ["record-ci", "--pr", "1", "--entry", "rocke_a"],
    ):
        expected = "record-ci" if argv[0] == "record-ci" else "forecast"
        assert forecast.parse_arguments(argv).command == expected
    for argv in (["--help"], ["forecast", "--help"]):
        with pytest.raises(SystemExit) as stopped:
            forecast.parse_arguments(argv)
        assert stopped.value.code == 0
    shown = capsys.readouterr().out
    # The top-level help lists both commands; the forecast's help names the
    # command its usage line shows, which then parses.
    assert "{forecast,record-ci}" in shown
    assert "usage: ci_forecast.py forecast" in shown
