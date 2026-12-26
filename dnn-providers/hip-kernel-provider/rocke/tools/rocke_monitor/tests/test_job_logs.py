# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/job_logs.py: a finished job's log is downloaded once and read from disk after; a job still running is
never kept; with no word on whether a job ended, GitHub is asked before the download; a kept copy that cannot be read
is downloaded again; with no folder nothing is kept. Each download stub fails when a download that should not happen
does."""

import datetime as dt
import gzip
import pathlib
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import gh, job_logs, paths  # noqa: E402

LOG = "2026-12-01T00:00:00Z FAILED tests/test_a.py::test_x\n"
URL = "repos/o/r/actions/jobs/7/logs"


class Downloads:
    """A download stub: LOG for URL, at most ALLOWED times; another download fails the test."""

    def __init__(self, test: unittest.TestCase, allowed: int):
        self.test, self.allowed, self.calls = test, allowed, []

    def __call__(self, url: str) -> str:
        self.calls.append(url)
        if len(self.calls) > self.allowed:
            self.test.fail(f"downloaded again: {url}")
        return LOG


class TestText(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.where = pathlib.Path(self.d.name, "job_logs")

    def test_a_finished_job_is_downloaded_once(self):
        once = Downloads(self, 1)
        self.assertEqual(job_logs.text("o/r", 7, True, self.where, once), LOG)
        self.assertEqual(job_logs.text("o/r", 7, True, self.where, once), LOG)
        self.assertEqual(once.calls, [URL])
        kept = job_logs.path(self.where, 7)
        self.assertEqual(gzip.decompress(kept.read_bytes()).decode(), LOG)
        perms = paths.worker_module("perms")
        self.assertEqual(stat.S_IMODE(kept.stat().st_mode), perms.SHARED_FILE_MODE)

    def test_a_running_job_is_never_kept(self):
        twice = Downloads(self, 2)
        for _ in (1, 2):
            self.assertEqual(job_logs.text("o/r", 7, False, self.where, twice), LOG)
        self.assertEqual(len(twice.calls), 2)
        self.assertFalse(job_logs.path(self.where, 7).exists())

    def test_with_no_word_github_is_asked_first(self):
        order = []

        def rest(path, jq=None):
            order.append(("status", path, jq))
            return status

        def download(url):
            order.append(("log", url))
            return LOG

        now = dt.datetime.now(dt.timezone.utc)
        just = (now - dt.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        settled = (now - dt.timedelta(minutes=job_logs.SETTLE_MIN + 1)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        with mock.patch.object(job_logs.gh, "rest", rest):
            for status in (
                {"status": "in_progress", "completed_at": None},
                {"status": "completed", "completed_at": just},
            ):
                job_logs.text("o/r", 7, None, self.where, download)
                self.assertFalse(job_logs.path(self.where, 7).exists(), status)
            status = {"status": "completed", "completed_at": settled}
            job_logs.text("o/r", 7, None, self.where, download)
        self.assertTrue(job_logs.path(self.where, 7).is_file())
        self.assertEqual(
            order,
            [("status", "repos/o/r/actions/jobs/7", job_logs.ENDED_JQ), ("log", URL)]
            * 3,
        )

    def test_a_status_not_read_keeps_nothing(self):
        with mock.patch.object(job_logs.gh, "rest", side_effect=gh.GhError("HTTP 502")):
            job_logs.text("o/r", 7, None, self.where, Downloads(self, 1))
        self.assertFalse(job_logs.path(self.where, 7).exists())

    def test_a_kept_copy_that_cannot_be_read_is_downloaded_again(self):
        self.where.mkdir()
        job_logs.path(self.where, 7).write_bytes(b"not gzip")
        once = Downloads(self, 1)
        self.assertEqual(job_logs.text("o/r", 7, True, self.where, once), LOG)
        self.assertEqual(
            job_logs.text("o/r", 7, True, self.where, Downloads(self, 0)), LOG
        )

    def test_a_log_not_read_raises_and_keeps_nothing(self):
        def down(url):
            raise gh.GhError("HTTP 502")

        with self.assertRaises(gh.GhError):
            job_logs.text("o/r", 7, True, self.where, down)
        self.assertFalse(job_logs.path(self.where, 7).exists())

    def test_with_no_folder_nothing_is_kept(self):
        twice = Downloads(self, 2)
        job_logs.text("o/r", 7, True, None, twice)
        job_logs.text("o/r", 7, True, None, twice)
        self.assertEqual(len(twice.calls), 2)


class TestRead(unittest.TestCase):
    def test_the_monitor_s_cache_folder_and_gh(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"repo": "o/r", "paths": {"working_dir": d}}
            self.assertEqual(
                job_logs.folder(cfg), pathlib.Path(d, "cache", job_logs.FOLDER)
            )
            with mock.patch.object(job_logs.gh, "raw", Downloads(self, 1)):
                self.assertEqual(job_logs.read(cfg, 7, True), LOG)
                self.assertEqual(job_logs.read(cfg, 7, True), LOG)
            self.assertTrue(job_logs.path(job_logs.folder(cfg), 7).is_file())

    def test_no_cache_folder_configured(self):
        self.assertIsNone(job_logs.folder({"repo": "o/r"}))
        twice = Downloads(self, 2)
        with mock.patch.object(job_logs.gh, "raw", twice):
            job_logs.read({"repo": "o/r"}, 7, True)
            job_logs.read({"repo": "o/r"}, 7, True)
        self.assertEqual(len(twice.calls), 2)

    def test_finished(self):
        """Completed, and SETTLE_MIN minutes past its completed_at (GitHub may still be writing the log before)."""
        now = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.timezone.utc)
        done = {"status": "completed"}
        self.assertTrue(job_logs.finished(done, now))
        self.assertFalse(job_logs.finished({"status": "in_progress"}, now))
        self.assertFalse(job_logs.finished({}, now))
        for at, whole in (
            ("2026-12-01T11:54:59Z", True),
            ("2026-12-01T11:55:00Z", True),
            ("2026-12-01T11:55:01Z", False),
            ("2026-12-01T11:59:00Z", False),
            ("not a time", False),
        ):
            with self.subTest(at=at):
                self.assertEqual(
                    job_logs.finished({**done, "completed_at": at}, now), whole
                )


if __name__ == "__main__":
    unittest.main()
