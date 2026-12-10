# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/ci_checks.py: a PR against the test reports of its head's CI, each check a rule for a class of bug. Every
case below is invented: a PR and its CI logs the rule must flag, and one beside it that it must leave alone. GitHub is
a fake behind gh.rest and gh.raw."""

import pathlib
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from rkmon_lib import (  # noqa: E402
    ci_checks,
    clashes,
    gh,
    known_infra,
    peer_checks as pc,
    pr_lines,
)
from test_peer_checks import K, lines, pr_repo  # noqa: E402

SLUG = "o/r"
LINUX = "Linux::release / Test widgets (shard 1/1)"
WINDOWS = "Windows::release / Test widgets (shard 1/1)"
JOBS = r"\bTest widgets\b"


class FakeGitHub:
    """The reads the CI checks make: the check runs at a commit, and job logs."""

    def __init__(self):
        self.runs: list[dict] = []
        self.logs: dict[int, str] = {}
        self.calls: list[str] = []

    def add(self, name: str, log: str | None, status="completed", conclusion="success"):
        job = 100 + len(self.runs)
        self.runs.append(
            {
                "name": name,
                "status": status,
                "conclusion": conclusion if status == "completed" else "-",
                "started": f"2026-11-10T01:00:{len(self.runs):02d}Z",
                "completed": "2026-11-10T02:00:00Z" if status == "completed" else "",
                "url": f"https://github.com/{SLUG}/actions/runs/1/job/{job}",
            }
        )
        if log is not None:
            self.logs[job] = log

    def rest(self, path, jq=None, paginate=False, timeout=120):
        self.calls.append(path)
        if path.startswith(f"repos/{SLUG}/commits/") and "/check-runs" in path:
            return list(self.runs)
        raise gh.GhError(f"not faked: {path}")

    def raw(self, path, timeout=120):
        self.calls.append(path)
        job = int(path.split("/jobs/")[1].split("/")[0])
        if job in self.logs:
            return self.logs[job]
        raise gh.GhError("HTTP 404: log gone")


def log(*rows: str) -> str:
    """A CI job's log: each row with a runner's timestamp."""
    return "".join(
        f"2026-11-10T01:00:{i % 60:02d}.1234567Z {r}\n" for i, r in enumerate(rows)
    )


def run_ci(check: str, base: dict, head: dict, fake: FakeGitHub, values: dict) -> dict:
    """pc.run(CHECK) on a PR repo built by pr_repo, its CI read from FAKE."""
    with tempfile.TemporaryDirectory() as d, mock.patch.object(
        gh, "rest", fake.rest
    ), mock.patch.object(gh, "raw", fake.raw):
        sha = pr_repo(d, base, head)
        return pc.run(
            check,
            types.SimpleNamespace(
                repo=d,
                head=sha,
                base="develop",
                rocke_path=K,
                values=values,
                slug=SLUG,
            ),
        )


def found(res: dict) -> list[tuple[str, str]]:
    assert res["error"] is None, res["error"]
    return [(x["at"], x["what"]) for x in res["items"]]


class TestReadLog(unittest.TestCase):
    def test_results_reasons_summaries_and_ctest_lines_in_every_form_a_job_prints(self):
        rep = ci_checks.read_log(
            "\ufeff"
            + log(
                "7: Test command: /venv/bin/python -m pytest --share ./tests",
                r"7: tests\unit\test_dial.py::test_turns[a] PASSED [ 10%]",
                "7: [w1] tests/unit/test_dial.py::TestFace::test_marks[b] SUBPASSED(step=1) [ 20%]",
                "7: tests/unit/test_dial.py::TestFace::test_marks[c] SKIPPED [ 30%]",
                "7: tests/unit/test_other.py::test_elsewhere SKIPPED [ 40%]",
                "7: FAILED tests/unit/test_dial.py::test_spins - AssertionError",
                "7: [w0] SKIPPED [2] tests/unit/test_dial.py:14: no dial driver",
                "7: SKIPPED [1] tests/helpers.py:3: no gauge",
                "7: ==== 1 passed, 1 failed, 2 skipped, 5 deselected, 3 subtests passed in 0.52s ====",
                "  1/2 Test  #7: dial_suite .....................   Passed    4.25 sec",
                "  2/2 Test  #8: gauge_suite ....................***Failed    1.50 sec",
                "tests/unit/test_dial.py::test_alone PASSED [100%]",
            ),
            frozenset({"test_dial.py"}),
        )
        self.assertEqual(
            rep.results,
            {
                ("tests/unit/test_dial.py", "test_turns"): {"PASSED"},
                ("tests/unit/test_dial.py", "TestFace::test_marks"): {
                    "SUBPASSED",
                    "SKIPPED",
                },
                ("tests/unit/test_dial.py", "test_spins"): {"FAILED"},
                ("tests/unit/test_dial.py", "test_alone"): {"PASSED"},
            },
        )
        # Each skip reason with its entry and its count, of every file; each file with the entries that report it.
        self.assertEqual(
            rep.reasons,
            [
                ("tests/unit/test_dial.py", 14, "no dial driver", 7, 2),
                ("tests/helpers.py", 3, "no gauge", 7, 1),
            ],
        )
        self.assertEqual(rep.entries_of, {"tests/unit/test_dial.py": {7, None}})
        self.assertEqual(
            rep.counts, {7: {"passed": 1, "failed": 1, "skipped": 2, "deselected": 5}}
        )
        self.assertEqual(
            rep.entries,
            {7: ("dial_suite", "Passed", 4.25), 8: ("gauge_suite", "Failed", 1.5)},
        )
        self.assertEqual(
            rep.commands, {7: "/venv/bin/python -m pytest --share ./tests"}
        )

    def test_no_test_file_named_reads_no_result(self):
        rep = ci_checks.read_log(log("3: tests/test_a.py::test_x SKIPPED [ 50%]"))
        self.assertEqual((rep.results, rep.reasons), ({}, []))


DIAL_BASE = lines(
    "import pytest",
    "",
    "",
    "def test_turns():",
    "    assert 1 + 1 == 2",
)
DIAL_HEAD = lines(
    "import pytest",
    "",
    "",
    "def test_turns():",
    "    assert 1 + 1 == 2",
    "",
    "",
    "def test_reads_the_driver():",
    '    driver = pytest.importorskip("dial_driver")',
    "    assert driver.ready()",
    "",
    "",
    "def test_counts_marks():",
    "    assert len([1, 2]) == 2",
)


class TestSkippedTests(unittest.TestCase):
    BASE = {f"{K}/tests/unit/test_dial.py": DIAL_BASE}
    HEAD = {f"{K}/tests/unit/test_dial.py": DIAL_HEAD}

    def fake(self, linux: list[str], windows: list[str]) -> FakeGitHub:
        fake = FakeGitHub()
        fake.add(LINUX, log(*linux))
        fake.add(WINDOWS, log(*windows))
        fake.add("Linux::release / Build widgets", None)
        return fake

    def test_a_test_the_pr_adds_that_every_job_collecting_it_skips(self):
        fake = self.fake(
            [
                "4: tests/unit/test_dial.py::test_turns PASSED [ 30%]",
                "4: tests/unit/test_dial.py::test_reads_the_driver SKIPPED [ 60%]",
                "4: tests/unit/test_dial.py::test_counts_marks PASSED [ 90%]",
                "4: SKIPPED [1] tests/unit/test_dial.py:9: could not import 'dial_driver': No module named 'dial_driver'",
            ],
            [
                r"5: tests\unit\test_dial.py::test_reads_the_driver SKIPPED [ 50%]",
                r"5: SKIPPED [1] tests\unit\test_dial.py:9: could not import 'dial_driver': No module named 'dial_driver'",
            ],
        )
        res = run_ci(
            "ciskips", self.BASE, self.HEAD, fake, {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tests/unit/test_dial.py:8",
                    "1 test the PR adds or changes skips in every CI job that runs its file: `test_reads_the_driver` "
                    "(added); skip reason: could not import 'dial_driver': No module named 'dial_driver'",
                )
            ],
        )
        self.assertNotIn(
            f"repos/{SLUG}/actions/jobs/102/logs", fake.calls
        )  # the build job is not a test job

    def test_a_test_one_job_runs_is_checked_by_ci(self):
        fake = self.fake(
            ["4: tests/unit/test_dial.py::test_reads_the_driver PASSED [ 60%]"],
            [r"5: tests\unit\test_dial.py::test_reads_the_driver SKIPPED [ 50%]"],
        )
        res = run_ci(
            "ciskips", self.BASE, self.HEAD, fake, {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(found(res), [])

    def test_a_test_one_job_runs_from_an_installed_copy_is_checked_by_ci(self):
        windows = [r"5: tests\unit\test_dial.py::test_reads_the_driver SKIPPED [ 50%]"]
        source = [
            "6: tests/unit/test_dial.py::test_reads_the_driver SKIPPED [ 60%]",
            "6: SKIPPED [1] tests/unit/test_dial.py:9: needs the lab's board",
        ]
        installed = "4: suite/dial/test_dial.py::test_reads_the_driver PASSED [ 20%]"
        res = run_ci(
            "ciskips",
            self.BASE,
            self.HEAD,
            self.fake([installed, *source], windows),
            {"ci_tests": {"jobs": JOBS}},
        )
        self.assertEqual(found(res), [])
        # A namesake that reports no test of the file is another file.
        namesake = "4: suite/dial/test_dial.py::test_spins PASSED [ 20%]"
        res = run_ci(
            "ciskips",
            self.BASE,
            self.HEAD,
            self.fake([namesake, *source], windows),
            {"ci_tests": {"jobs": JOBS}},
        )
        self.assertEqual(
            [at for at, _what in found(res)], ["tests/unit/test_dial.py:8"]
        )

    def test_a_skipped_test_the_pr_leaves_alone_is_not_its_own(self):
        fake = self.fake(["4: tests/unit/test_dial.py::test_turns SKIPPED [ 30%]"], [])
        res = run_ci(
            "ciskips", self.BASE, self.HEAD, fake, {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(found(res), [])

    def test_a_skip_from_a_helper_of_the_file_and_a_method_s_parameters_over_shards(
        self,
    ):
        base = {f"{K}/tests/unit/test_face.py": lines("X = 1")}
        head = {
            f"{K}/tests/unit/test_face.py": lines(
                "import pytest",
                "",
                "",
                "def _needs_driver():",
                '    pytest.skip("no face driver")',
                "",
                "",
                "class TestFace:",
                '    @pytest.mark.parametrize("n", [1, 2])',
                "    def test_marks(self, n):",
                "        _needs_driver()",
            )
        }
        fake = self.fake(
            [
                "4: tests/unit/test_face.py::TestFace::test_marks[1] SKIPPED [ 50%]",
                "4: SKIPPED [1] tests/unit/test_face.py:5: no face driver",
            ],
            [
                r"5: tests\unit\test_face.py::TestFace::test_marks[2] SKIPPED [ 50%]",
                r"5: SKIPPED [1] tests\unit\test_face.py:5: no face driver",
            ],
        )
        res = run_ci("ciskips", base, head, fake, {"ci_tests": {"jobs": JOBS}})
        self.assertEqual(
            found(res),
            [
                (
                    "tests/unit/test_face.py:9",
                    "1 test the PR adds or changes skips in every CI job that runs its file: `TestFace::test_marks` "
                    "(added); skip reason: no face driver",
                )
            ],
        )

    def test_skips_by_design_are_left_out_and_each_test_has_its_own_reasons(self):
        head = {
            f"{K}/tests/unit/test_dial.py": lines(
                "import pytest",
                "",
                "",
                "def test_turns():",
                "    assert 1 + 1 == 2",
                "",
                "",
                '@pytest.mark.skip(reason="waits for lab: the lab job runs it")',
                "def test_in_the_lab():",
                "    assert True",
                "",
                "",
                "def test_reads_the_driver():",
                '    pytest.skip("no dial driver")',
            )
        }
        logs = [
            "4: tests/unit/test_dial.py::test_turns PASSED [ 30%]",
            "4: tests/unit/test_dial.py::test_in_the_lab SKIPPED [ 60%]",
            "4: tests/unit/test_dial.py::test_reads_the_driver SKIPPED [ 90%]",
            "4: SKIPPED [1] tests/unit/test_dial.py:8: waits for lab: the lab job runs it",
            "4: SKIPPED [1] tests/unit/test_dial.py:14: no dial driver",
        ]
        res = run_ci(
            "ciskips",
            self.BASE,
            head,
            self.fake(logs, []),
            {"ci_tests": {"jobs": JOBS, "skips_by_design": "^waits for lab:"}},
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tests/unit/test_dial.py:13",
                    "1 test the PR adds or changes skips in every CI job that runs its file: "
                    "`test_reads_the_driver` (added); skip reason: no dial driver",
                )
            ],
        )
        res = run_ci(
            "ciskips",
            self.BASE,
            head,
            self.fake(logs, []),
            {"ci_tests": {"jobs": JOBS}},
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tests/unit/test_dial.py:8",
                    "2 tests the PR adds or changes skip in every CI job that runs their file: "
                    "`test_in_the_lab` (added), `test_reads_the_driver` (added); "
                    "skip reasons: no dial driver; waits for lab: the lab job runs it",
                )
            ],
        )

    def test_a_test_with_no_skip_reason_in_its_file_has_its_entry_s_reasons(self):
        head = {
            f"{K}/tests/unit/test_dial.py": lines(
                "from tests.lab import needs_lab",
                "",
                "",
                "def test_turns():",
                "    assert 1 + 1 == 2",
                "",
                "",
                "def test_reads_the_driver():",
                "    needs_lab()",
            )
        }
        values = {"ci_tests": {"jobs": JOBS, "skips_by_design": "^waits for lab:"}}
        result = "4: tests/unit/test_dial.py::test_reads_the_driver SKIPPED [ 60%]"
        lab = "4: SKIPPED [3] tests/lab.py:101: waits for lab: no lab on this runner"
        res = run_ci("ciskips", self.BASE, head, self.fake([result, lab], []), values)
        self.assertEqual(found(res), [])
        other = "4: SKIPPED [1] tests/lab.py:120: no lab driver"
        res = run_ci(
            "ciskips", self.BASE, head, self.fake([result, lab, other], []), values
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tests/unit/test_dial.py:8",
                    "1 test the PR adds or changes skips in every CI job that runs its file: "
                    "`test_reads_the_driver` (added); the logs give no skip reason in the file",
                )
            ],
        )

    def test_a_file_ci_skips_before_collecting_its_tests(self):
        base = {f"{K}/tests/unit/test_face.py": lines("X = 1")}
        head = {
            f"{K}/tests/unit/test_face.py": lines(
                "import pytest",
                "",
                'face = pytest.importorskip("face_driver")',
                "",
                "",
                "def test_turns():",
                "    assert face.turns()",
            )
        }
        why = "could not import 'face_driver': No module named 'face_driver'"
        fake = self.fake(
            [f"4: SKIPPED [1] tests/unit/test_face.py:3: {why}"],
            [rf"5: SKIPPED [1] tests\unit\test_face.py:3: {why}"],
        )
        res = run_ci("ciskips", base, head, fake, {"ci_tests": {"jobs": JOBS}})
        self.assertEqual(
            found(res),
            [
                (
                    "tests/unit/test_face.py:6",
                    "1 test the PR adds or changes skips in every CI job that runs its file: "
                    f"`test_turns` (added); skip reason: {why}",
                )
            ],
        )
        # A file no job's log names is not one CI runs: this check leaves it alone.
        res = run_ci(
            "ciskips", base, head, self.fake([], []), {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(found(res), [])

    def test_no_test_and_no_cmake_line_reads_no_ci(self):
        fake = self.fake([], [])
        res = run_ci(
            "ciskips",
            {f"{K}/src/dial.py": "X = 1\n"},
            {f"{K}/src/dial.py": "X = 2\n"},
            fake,
            {"ci_tests": {"jobs": JOBS}},
        )
        self.assertEqual((found(res), fake.calls), ([], []))


class TestNotRun(unittest.TestCase):
    BASE = TestSkippedTests.BASE
    HEAD = TestSkippedTests.HEAD

    def error(self, fake: FakeGitHub) -> str:
        res = run_ci(
            "ciskips", self.BASE, self.HEAD, fake, {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(res["items"], [])
        return res["error"]

    def test_while_a_test_job_has_not_finished(self):
        fake = FakeGitHub()
        fake.add(
            LINUX, log("4: tests/unit/test_dial.py::test_reads_the_driver SKIPPED")
        )
        fake.add(WINDOWS, None, status="in_progress")
        self.assertRegex(
            self.error(fake), r"^1 of the 2 CI test jobs at \w{10} have not finished$"
        )

    def test_when_no_test_job_ran_or_none_is_there(self):
        fake = FakeGitHub()
        fake.add(LINUX, None, conclusion="skipped")
        self.assertRegex(self.error(fake), r"^no CI test job ran at ")
        fake = FakeGitHub()
        fake.add("Linux::release / Build widgets", None)
        self.assertRegex(self.error(fake), r"^no CI test job at \w{10} \(ci_tests\)$")

    def test_when_a_log_is_not_read(self):
        fake = FakeGitHub()
        fake.add(LINUX, None)
        self.assertRegex(
            self.error(fake), rf"^the log of {re.escape(LINUX)} was not read: HTTP 404"
        )

    def test_without_the_repository(self):
        with tempfile.TemporaryDirectory() as d:
            sha = pr_repo(d, self.BASE, self.HEAD)
            res = pc.run(
                "ciskips",
                types.SimpleNamespace(
                    repo=d,
                    head=sha,
                    base="develop",
                    rocke_path=K,
                    values={"ci_tests": {"jobs": JOBS}},
                ),
            )
        self.assertEqual(res["error"], "no repository given (--slug)")

    def test_when_ci_tests_names_no_jobs(self):
        fake = FakeGitHub()
        res = run_ci(
            "ciskips",
            self.BASE,
            self.HEAD,
            fake,
            {"ci_tests": {"skips_by_design": "^waits for lab:"}},
        )
        self.assertEqual(
            (res["items"], res["error"], fake.calls), ([], "ci_tests has no jobs", [])
        )


class TestSkippedEntries(unittest.TestCase):
    BASE = {
        f"{K}/tests/CMakeLists.txt": lines("add_widget_suite(dial_suite tests/unit)")
    }
    HEAD = {
        f"{K}/tests/CMakeLists.txt": lines(
            "add_widget_suite(dial_suite tests/unit)",
            "# gauge_suite runs in the nightly lane",
            "add_widget_suite(face_suite tests/face)",
            "add_widget_suite(hand_suite tests/hand)",
            "add_widget_suite(knob_suite tests/knob)",
            "set_widget_timeout(dial_suite 600)",
        )
    }

    def test_an_entry_the_pr_adds_that_skips_more_than_it_runs_or_runs_nothing(self):
        # dial_suite, which the merge base has, skips as much, but the PR only names it.
        fake = FakeGitHub()
        fake.add(
            LINUX,
            log(
                "3: ======= 263 skipped in 2.10s =======",
                "  1/4 Test  #3: face_suite ......   Passed    2.30 sec",
                "4: ======= 40 passed, 2 skipped in 9.00s =======",
                "  2/4 Test  #4: hand_suite ......   Passed    9.10 sec",
                "5: ======= 1 passed, 300 skipped in 3.00s =======",
                "  3/4 Test  #5: dial_suite ......   Passed    3.10 sec",
                "6: ======= 9 deselected in 0.20s =======",
                "  4/4 Test  #6: gauge_suite .....   Passed    0.30 sec",
                "7: ======= 12 deselected in 0.20s =======",
                "  5/5 Test  #7: knob_suite ......   Passed    0.40 sec",
            ),
        )
        fake.add(
            WINDOWS,
            log(
                "8: ======= 10 passed, 250 skipped in 2.00s =======",
                "  1/1 Test  #8: face_suite ......   Passed    2.40 sec",
            ),
        )
        res = run_ci(
            "ciskips", self.BASE, self.HEAD, fake, {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tests/CMakeLists.txt:3",
                    "CTest entry `face_suite` skips 513 of the 523 tests it runs in 2 CI jobs",
                ),
                (
                    "tests/CMakeLists.txt:5",
                    "CTest entry `knob_suite` runs no test in 1 CI job",
                ),
            ],
        )

    def test_the_skips_by_design_of_an_entry_the_pr_adds(self):
        fake = FakeGitHub()
        fake.add(
            LINUX,
            log(
                "3: SKIPPED [200] tests/face/test_face.py:5: waits for lab: the lab job runs it",
                "3: SKIPPED [63] tests/face/test_face.py:9: no face driver",
                "3: ======= 2 passed, 263 skipped in 2.10s =======",
                "  1/2 Test  #3: face_suite ......   Passed    2.30 sec",
                "4: SKIPPED [300] tests/hand/test_hand.py:5: waits for lab: the lab job runs it",
                "4: ======= 300 skipped in 3.00s =======",
                "  2/2 Test  #4: hand_suite ......   Passed    3.10 sec",
            ),
        )
        face = (
            "tests/CMakeLists.txt:3",
            "CTest entry `face_suite` skips 263 of the 265 tests it runs in 1 CI job",
        )
        hand = (
            "tests/CMakeLists.txt:4",
            "CTest entry `hand_suite` skips 300 of the 300 tests it runs in 1 CI job",
        )
        res = run_ci(
            "ciskips",
            self.BASE,
            self.HEAD,
            fake,
            {"ci_tests": {"jobs": JOBS, "skips_by_design": "^waits for lab:"}},
        )
        self.assertEqual(
            found(res), [(face[0], face[1] + " (200 of the skips by design)")]
        )
        res = run_ci(
            "ciskips", self.BASE, self.HEAD, fake, {"ci_tests": {"jobs": JOBS}}
        )
        self.assertEqual(found(res), [face, hand])


TIMES = {
    "file": "tools/times.json",
    "changed": r"^tools/plan_shards\.py$",
    "times": "seconds",
    "systems": {"linux": "^Linux::", "windows": "^Windows::"},
    "entries": "^rk_",
    "split": r"--share\b",
}
DATA = lines(
    "{",
    '  "linux": {',
    '    "seconds": {',
    '      "rk_alpha": 50.0,',
    '      "rk_beta": 10.0,',
    '      "rk_gamma": 7.0,',
    '      "rk_eta": 4.0',
    "    }",
    "  }",
    "}",
)


def shard(n: int, alpha: float, beta: float, eta: str = "   Passed") -> str:
    """A Linux shard's log: rk_alpha runs a share (its command has the split flag), rk_beta and rk_eta run whole."""
    return log(
        "1: Test command: /venv/bin/python -m pytest --share ./tests/alpha",
        f"  1/5 Test  #1: rk_alpha ......   Passed   {alpha:.2f} sec",
        "2: Test command: /venv/bin/python ./tools/beta.py",
        f"  2/5 Test  #2: rk_beta .......   Passed   {beta:.2f} sec",
        f"  3/5 Test  #3: rk_delta ......   Passed   {n + 2.0:.2f} sec",
        "  4/5 Test  #4: other_suite ...   Passed    1.00 sec",
        f"  5/5 Test  #5: rk_eta ........{eta}   30.00 sec",
    )


class TestEntryTimes(unittest.TestCase):
    def fake(self) -> FakeGitHub:
        fake = FakeGitHub()
        fake.add("Linux::release / Test widgets (shard 1/2)", shard(1, 30.0, 10.0))
        fake.add(
            "Linux::release / Test widgets (shard 2/2)",
            shard(2, 32.0, 11.0, "***Failed"),
        )
        return fake

    def test_entries_over_their_time_recorded_and_never_run_and_run_unrecorded(self):
        res = run_ci(
            "citimes",
            {f"{K}/tools/times.json": "{}\n"},
            {f"{K}/tools/times.json": DATA},
            self.fake(),
            {"ci_tests": {"jobs": JOBS}, "entry_times": TIMES},
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tools/times.json:4",
                    "linux: `rk_alpha` took 62 s in CI against its recorded 50 s (+24%)",
                ),
                (
                    "tools/times.json:3",
                    "linux: `rk_delta` ran in CI (4 s) with no recorded time",
                ),
                (
                    "tools/times.json:6",
                    "linux: `rk_gamma` has a recorded time, but no linux CI test job ran it",
                ),
            ],
        )

    def test_a_system_whose_jobs_run_none_of_its_recorded_entries_is_one_item(self):
        fake = FakeGitHub()
        fake.add(LINUX, log("  1/1 Test  #1: other_suite ...   Passed    1.00 sec"))
        res = run_ci(
            "citimes",
            {f"{K}/tools/times.json": "{}\n"},
            {f"{K}/tools/times.json": DATA},
            fake,
            {"ci_tests": {"jobs": JOBS}, "entry_times": TIMES},
        )
        self.assertEqual(
            found(res),
            [
                (
                    "tools/times.json:3",
                    "linux: no linux CI test job ran any of the 4 entries the data records",
                )
            ],
        )

    def test_a_change_to_a_tool_of_the_data_is_checked_and_any_other_is_not(self):
        values = {"ci_tests": {"jobs": JOBS}, "entry_times": TIMES}
        tool = {f"{K}/tools/times.json": DATA, f"{K}/tools/plan_shards.py": "X = 1\n"}
        res = run_ci(
            "citimes",
            tool,
            {**tool, f"{K}/tools/plan_shards.py": "X = 2\n"},
            self.fake(),
            values,
        )
        self.assertEqual(len(found(res)), 3)
        fake = self.fake()
        res = run_ci(
            "citimes",
            tool,
            {**tool, f"{K}/tools/other.py": "X = 2\n"},
            fake,
            values,
        )
        self.assertEqual((found(res), fake.calls), ([], []))

    def test_data_that_is_not_json(self):
        res = run_ci(
            "citimes",
            {f"{K}/tools/times.json": "{}\n"},
            {f"{K}/tools/times.json": "{ not json\n"},
            self.fake(),
            {"ci_tests": {"jobs": JOBS}, "entry_times": TIMES},
        )
        self.assertEqual(len(found(res)), 1)
        self.assertRegex(res["items"][0]["what"], r"^the entry-time data is not JSON: ")


class TestRegistered(unittest.TestCase):
    def test_the_family_s_checks_are_leads_that_read_the_repository(self):
        # Leads: the checks often run before CI's test jobs finish, and a flag that reads NOT RUN then would send each
        # merge-only head to verification.
        for check in ("ciskips", "citimes"):
            with self.subTest(check=check):
                self.assertIn(check, pc.LINE_CHECKS)
                self.assertEqual(pc.NEEDS[check], ("slug", "job_logs"))
                self.assertIn(check, pc.VALUES_ONLY)
                self.assertTrue(pc.CHECKS[check][3])
                self.assertTrue(pc.CHECKS[check][2].startswith("Lead, never a flag: "))

    def test_blank_values_pass_with_nothing_to_check(self):
        res = run_ci(
            "ciskips",
            TestSkippedTests.BASE,
            TestSkippedTests.HEAD,
            FakeGitHub(),
            {"ci_tests": {}},
        )
        self.assertEqual((res["items"], res["unset"]), ([], ["peer_checks.ci_tests"]))


class TestOneHome(unittest.TestCase):
    def test_a_cmake_file_a_name_in_code_and_a_log_s_timestamp_have_one_home(self):
        """pr_lines holds a CMake file's pattern and a name in code, which the CI checks, the clash engine and the
        peer checks read there; ci_runs holds a log line's timestamp, which known_infra does not copy.
        """
        self.assertIs(ci_checks.CMAKE_FILE, pr_lines.CMAKE_FILE)
        self.assertIs(clashes.CMAKE_FILE, pr_lines.CMAKE_FILE)
        self.assertIs(clashes.IDENT, pr_lines.IDENT)
        self.assertIs(pc.IDENT, pr_lines.IDENT)
        self.assertFalse(hasattr(known_infra, "TIMESTAMP"))


if __name__ == "__main__":
    unittest.main()
