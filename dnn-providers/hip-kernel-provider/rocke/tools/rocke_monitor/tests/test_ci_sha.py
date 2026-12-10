# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""tools/ci_sha.py: at a commit, the runs of the watched workflows and the logs of their jobs that test the watched
folder, as the configuration names them (develop_watched_workflows, develop_rocke_job_pattern); the tool names none of
its own. A job that passed is named, its log never downloaded; a finished job's log is kept (rkmon_lib/job_logs.py) and
not downloaded again. GitHub's answers are faked, and a log download that should not happen fails the test; no
network."""

import contextlib
import io
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "ci_sha.py"
sys.path.insert(0, str(TOOL.parent))
import ci_sha  # noqa: E402
from rkmon_lib import config  # noqa: E402


def run(rid: int, conclusion: str, name: str = "Build and test") -> dict:
    return {
        "id": rid,
        "name": name,
        "status": "completed",
        "conclusion": conclusion,
        "created_at": "2026-11-01T00:00:00Z",
    }


def job(jid: int, conclusion: str, attempt: int, name: str) -> dict:
    return {
        "id": jid,
        "status": "completed",
        "conclusion": conclusion,
        "run_attempt": attempt,
        "name": name,
    }


RUNS = {
    "workflow_runs": [
        run(11, "failure"),
        run(12, "cancelled"),
        run(13, "success", "Lint"),
    ]
}
# gh's pages of run 11's jobs
JOBS = [
    {
        "jobs": [
            job(101, "failure", 1, "Linux / unit tests (shard 1)"),
            job(102, "failure", 1, "Linux / build"),
            job(103, "failure", 2, "Windows / Unit Tests (shard 2)"),
        ]
    },
    {
        "jobs": [
            job(104, "success", 1, "Linux / unit tests (shard 3)"),
            job(105, "skipped", 1, "Linux / unit tests (shard 4)"),
        ]
    },
]
LOG = "2026-11-01T00:00:00Z FAILED tests/test_a.py::test_x\nok\n"
NO_LOG = ("104", "105")  # passed or skipped: their logs are never downloaded


class TestConfigured(unittest.TestCase):
    def run_tool(
        self, job_pattern: str, cache=None, jobs=JOBS
    ) -> tuple[list, list, int]:
        """The tool at a commit, with a configuration that watches "Build and test" and takes JOB_PATTERN for the
        jobs that test the folder, its cache folder CACHE (None: none), run 11's job pages JOBS: (the GETs it made,
        the lines it said, its exit code).
        """
        asked, said = [], []

        def rest(path, jq=None, paginate=False, timeout=120):
            asked.append(path)
            if path == f"repos/o/r/actions/runs?head_sha={'a' * 40}&per_page=100":
                return RUNS
            if path == "repos/o/r/actions/runs/11/jobs?filter=all&per_page=50":
                return jobs
            self.fail(f"read: {path}")

        def raw(url, timeout=120):
            asked.append(url)
            if any(f"/jobs/{job}/" in url for job in NO_LOG):
                self.fail(f"the log of a job that passed was downloaded: {url}")
            return LOG

        cfg = {
            "repo": "o/r",
            "develop_watched_workflows": ["Build and test"],
            "develop_rocke_job_pattern": job_pattern,
            "paths": {"cache": cache} if cache else {},
        }
        with mock.patch.object(
            ci_sha.store, "load_config", return_value=cfg
        ), mock.patch.object(ci_sha.gh, "configure"), mock.patch.multiple(
            ci_sha.gh, rest=rest, raw=raw
        ), mock.patch.object(
            ci_sha, "say", said.append
        ):
            code = ci_sha.main(["ci_sha.py", "a" * 40, "FAILED "])
        return asked, said, code

    def test_the_runs_and_the_jobs_are_those_the_configuration_names(self):
        """The watched workflow's runs are listed and the one not cancelled is read; of its jobs, those the job
        pattern matches without regard to case, whose logs are grepped."""
        asked, said, code = self.run_tool("unit")
        self.assertEqual(code, 0)
        self.assertEqual(
            [line for line in said if b"\tcompleted\t" in line],
            [
                b"11\tBuild and test\tcompleted\tfailure\t2026-11-01T00:00:00Z",
                b"12\tBuild and test\tcompleted\tcancelled\t2026-11-01T00:00:00Z",
            ],
        )
        self.assertEqual(
            [a for a in asked if "/jobs?" in a],
            ["repos/o/r/actions/runs/11/jobs?filter=all&per_page=50"],
        )
        self.assertEqual(
            [a for a in asked if "/actions/jobs/" in a],
            ["repos/o/r/actions/jobs/101/logs", "repos/o/r/actions/jobs/103/logs"],
        )
        self.assertEqual(said.count(b"     FAILED tests/test_a.py::test_x"), 2, said)
        self.assertIn(
            b"-- job 103: Windows / Unit Tests (shard 2) [failure, attempt 2] (2 lines); ctest label: ",
            said,
        )
        self.assertIn(
            b"-- run 11: 1 success, logs not read: Linux / unit tests (shard 3)", said
        )
        self.assertIn(
            b"-- run 11: 1 skipped, logs not read: Linux / unit tests (shard 4)", said
        )

    def test_a_blank_job_pattern_reads_every_job_of_the_watched_runs(self):
        asked, said, code = self.run_tool("")
        self.assertEqual(
            [a for a in asked if "/actions/jobs/" in a],
            [f"repos/o/r/actions/jobs/{job}/logs" for job in (101, 102, 103)],
        )

    def test_a_finished_job_s_log_is_downloaded_once(self):
        with tempfile.TemporaryDirectory() as d:
            first, _, _ = self.run_tool("unit", d)
            again, said, code = self.run_tool("unit", d)
        self.assertEqual(len([a for a in first if a.endswith("/logs")]), 2)
        self.assertEqual([a for a in again if a.endswith("/logs")], [])
        self.assertEqual(
            (code, said.count(b"     FAILED tests/test_a.py::test_x")), (0, 2)
        )

    def test_a_log_read_just_after_its_job_ended_is_downloaded_again(self):
        """Within job_logs.SETTLE_MIN minutes of a job's completed_at GitHub may still be writing its log: it is not
        kept."""
        just = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        fresh = [
            {"jobs": [{**j, "completed_at": just} for j in page["jobs"]]}
            for page in JOBS
        ]
        with tempfile.TemporaryDirectory() as d:
            self.run_tool("unit", d, fresh)
            again, _, _ = self.run_tool("unit", d, fresh)
        self.assertEqual(len([a for a in again if a.endswith("/logs")]), 2)

    def test_it_refuses_when_the_configuration_cannot_be_read(self):
        out = io.StringIO()
        with mock.patch.object(
            ci_sha.store,
            "load_config",
            side_effect=config.NoConfiguration("no configuration at /x/config.json"),
        ), contextlib.redirect_stdout(out):
            self.assertEqual(ci_sha.main(["ci_sha.py", "a" * 40, "x"]), 4)
        self.assertTrue(out.getvalue().startswith("REFUSED"), out.getvalue())


if __name__ == "__main__":
    unittest.main()
