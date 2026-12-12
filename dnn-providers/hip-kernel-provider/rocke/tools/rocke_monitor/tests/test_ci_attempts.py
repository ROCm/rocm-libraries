# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""tools/ci_attempts.py: a re-run hides its earlier attempt's failed jobs from the check-run view (failures in
attempt 1 behind a hand re-run still make the head red, never infra; L-108)."""

import contextlib
import io
import pathlib
import sys
import unittest
from unittest import mock

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "ci_attempts.py"
sys.path.insert(0, str(TOOL.parent))
sys.path.insert(0, str(TOOL.parent.parent))
import ci_attempts  # noqa: E402
from rkmon_lib import gh  # noqa: E402

RUNS = "repos/o/r/actions/runs?head_sha=d3d5e177b7&per_page=100"
JOBS = "repos/o/r/actions/runs/41659828671/jobs?filter=all&per_page=50"

RUN = {"id": 41659828671, "name": "TheRock Multi-Arch CI", "run_attempt": 2}
SHARD1 = "Windows::release / Test gfx110X-all / Test hipkernelprovider (shard 1/2) (gfx110X-all)"
SHARD2 = "Windows::release / Test gfx110X-all / Test hipkernelprovider (shard 2/2) (gfx110X-all)"
MATHLIBS = "Linux::release / Build Multi-Arch Stages / math-libs (gfx125X-dcgpu) / Stage - Math Libs (gfx125X-dcgpu)"


def job(name, attempt, conclusion=None, status="completed"):
    return {
        "name": name,
        "run_attempt": attempt,
        "conclusion": conclusion,
        "status": status,
    }


class TestEarlierFailures(unittest.TestCase):
    def test_attempt_one_failures_show_with_their_rerun_state(self):
        jobs = [
            job(SHARD1, 1, "failure"),
            job(SHARD2, 1, "failure"),
            job("pre-commit", 1, "success"),
            job(SHARD1, 2, status="in_progress"),
            job(SHARD2, 2, status="queued"),
            job(MATHLIBS, 2, "failure"),
        ]
        out = ci_attempts.earlier_failures(RUN, jobs)
        self.assertEqual(
            out,
            [
                f"FAILED in attempt 1 of 2 (TheRock Multi-Arch CI): {SHARD1}; attempt 2: in_progress",
                f"FAILED in attempt 1 of 2 (TheRock Multi-Arch CI): {SHARD2}; attempt 2: queued",
            ],
        )

    def test_the_latest_attempts_own_failures_are_not_repeated(self):
        """The check-run view already lists the latest attempt; only what it hides is printed."""
        self.assertEqual(
            ci_attempts.earlier_failures(RUN, [job(MATHLIBS, 2, "failure")]), []
        )

    def test_a_failure_the_rerun_passed_says_so(self):
        """A job that passed only on a re-run is a flake, tagged so; one still failing is not."""
        out = ci_attempts.earlier_failures(
            RUN, [job(SHARD1, 1, "timed_out"), job(SHARD1, 2, "success")]
        )
        self.assertEqual(
            out,
            [
                f"FAILED in attempt 1 of 2 (TheRock Multi-Arch CI): {SHARD1}; attempt 2: success; "
                "FLAKE: passed only on a re-run"
            ],
        )
        out = ci_attempts.earlier_failures(
            RUN, [job(SHARD1, 1, "failure"), job(SHARD1, 2, "failure")]
        )
        self.assertNotIn("FLAKE", out[0])

    def test_a_job_missing_from_the_latest_attempt_says_absent(self):
        out = ci_attempts.earlier_failures(RUN, [job(SHARD1, 1, "failure")])
        self.assertTrue(
            out[0].endswith("attempt 2: absent (not re-run, or not started yet)"), out
        )


class TestPaging(unittest.TestCase):
    def test_every_page_s_jobs_of_every_attempt(self):
        """The jobs of every attempt (filter=all), every page: gh's pages, one list."""
        pages = [
            {
                "total_count": 51,
                "jobs": [job(f"j{i}", 1, "success") for i in range(50)],
            },
            {"total_count": 51, "jobs": [job("j50", 1, "failure")]},
        ]
        asked = []

        def rest(path, jq=None, paginate=False, timeout=120):
            asked.append((path, jq, paginate))
            return pages

        with mock.patch.object(gh, "rest", rest):
            jobs = ci_attempts.ci_runs.run_jobs("o/r", 41659828671)
        self.assertEqual(len(jobs), 51)
        self.assertEqual(asked, [(JOBS, None, True)])


class TestMain(unittest.TestCase):
    def run_main(self, answers, argv=("d3d5e177b7", "o/r")):
        """The tool with GitHub's answers ANSWERS (path -> answer, an exception for a read that fails; a path it
        does not hold fails the test): its exit code and its lines."""
        buf = io.StringIO()

        def rest(path, jq=None, paginate=False, timeout=120):
            if path not in answers:
                self.fail(f"read: {path}")
            if isinstance(answers[path], Exception):
                raise answers[path]
            return answers[path]

        with mock.patch.object(gh, "rest", rest), contextlib.redirect_stdout(
            buf
        ), contextlib.redirect_stderr(io.StringIO()):
            rc = ci_attempts.main(["ci_attempts.py", *argv])
        return rc, buf.getvalue()

    def test_the_repository_is_the_one_given(self):
        """The runs are read in the repository the caller names (the checks pass the configuration's); the tool
        names none of its own, and without one it says how to run it."""
        self.assertEqual(self.run_main({RUNS: {"workflow_runs": []}}), (0, ""))
        self.assertEqual(
            self.run_main({}, ("d3d5e177b7",)),
            (2, "usage: python -I ci_attempts.py SHA OWNER/REPO\n"),
        )

    def test_runs_without_a_rerun_print_nothing(self):
        # a run with one attempt needs no job list: the fake fails on any other read
        one = dict(RUN, run_attempt=1)
        self.assertEqual(self.run_main({RUNS: {"workflow_runs": [one]}}), (0, ""))

    def test_a_rerun_prints_its_hidden_failures(self):
        jobs = [job(SHARD1, 1, "failure"), job(SHARD1, 2, status="in_progress")]
        rc, out = self.run_main(
            {RUNS: {"workflow_runs": [RUN]}, JOBS: [{"total_count": 2, "jobs": jobs}]}
        )
        self.assertEqual(rc, 0)
        self.assertIn(
            f"FAILED in attempt 1 of 2 (TheRock Multi-Arch CI): {SHARD1}; attempt 2: in_progress",
            out,
        )

    def test_an_api_error_says_not_read_exit_1(self):
        rc, out = self.run_main({RUNS: gh.GhError("gh api: HTTP 502")})
        self.assertEqual(rc, 1)
        self.assertIn("not read (GitHub API error)", out)

    def test_a_job_list_not_read_says_so_exit_1(self):
        self.assertEqual(
            self.run_main(
                {RUNS: {"workflow_runs": [RUN]}, JOBS: gh.GhError("gh api: HTTP 502")}
            ),
            (
                1,
                "-- run 41659828671 (TheRock Multi-Arch CI): earlier attempts not read (GitHub API error)\n",
            ),
        )


if __name__ == "__main__":
    unittest.main()
