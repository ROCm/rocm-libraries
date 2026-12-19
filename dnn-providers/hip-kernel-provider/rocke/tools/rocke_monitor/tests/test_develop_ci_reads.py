# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/snapshot.py develop CI reads: a finished run attempt's jobs are read once and kept in the state, and go
when their run leaves the develop window, and read again when the attempt's conclusion is not the kept one; a commit
with no watched run NO_RUN_SETTLE_H after the monitor first saw it with none has no CI and settles, whatever its commit
date; the change fingerprint and the poll share one read of each commit's runs in a tick. GitHub is a stub that fails
the test on a read that should not happen; no network."""

import pathlib
import sys
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rkmon_lib import gh, gh_reads, gitops, snapshot  # noqa: E402
from rkmon_lib.store import empty_state  # noqa: E402

CFG = {
    "repo": "o/r",
    "base_branch": "develop",
    "develop_watched_workflows": ["CI"],
    "develop_rocke_job_pattern": "unit",
    "paths": {"repo": "/nonexistent"},
}
A, B = "a" * 40, "b" * 40


class GitHub:
    """Develop's runs by commit (a commit with none has no watched run) and each attempt's jobs; a path read more
    often than it may be fails the test."""

    def __init__(self, test):
        self.test = test
        self.runs = {A: [self.run(7, 1, "failure")], B: []}
        self.read: list[str] = []

    @staticmethod
    def run(rid, attempt, conclusion, status="completed"):
        return {
            "id": rid,
            "name": "CI",
            "status": status,
            "conclusion": conclusion,
            "run_attempt": attempt,
        }

    def rest(self, path, jq=None, paginate=False, timeout=120):
        if path in self.read:
            self.test.fail(f"read again: {path}")
        self.read.append(path)
        if "/actions/runs?" in path:
            sha = path.split("head_sha=")[1].split("&")[0]
            return {"workflow_runs": self.runs[sha]}
        if "/jobs?" in path:
            return [{"name": "unit (shard 1)", "test": "failure"}]
        self.test.fail(f"read: {path}")

    def graphql(self, query, timeout=120, attempts=3, **v):
        return {"repository": {"ref": {"name": "develop", "target": {"oid": A}}}}


class Base(unittest.TestCase):
    def setUp(self):
        self.gh = GitHub(self)
        for p in (
            mock.patch.object(gh, "rest", self.gh.rest),
            mock.patch.object(gh, "graphql", self.gh.graphql),
        ):
            p.start()
            self.addCleanup(p.stop)


class TestJobsKept(Base):
    def test_a_finished_attempt_s_jobs_are_read_once(self):
        kept = {}
        first = snapshot.develop_ci(CFG, A, kept)
        self.gh.read = [
            p for p in self.gh.read if "/jobs?" in p
        ]  # the runs are read each tick
        again = snapshot.develop_ci(CFG, A, kept)
        self.assertEqual(first["runs"], again["runs"])
        self.assertEqual(snapshot.ci_verdict(again), "red")
        self.assertEqual(list(kept), ["7:1"])
        # a new attempt is read
        self.gh.runs[A] = [self.gh.run(7, 2, "failure")]
        self.gh.read = []
        snapshot.develop_ci(CFG, A, kept)
        self.assertIn(
            "repos/o/r/actions/runs/7/attempts/2/jobs?per_page=50", self.gh.read
        )

    def test_a_kept_attempt_with_another_conclusion_is_read_again(self):
        """Kept jobs whose conclusion is not the attempt's now (a cancelled attempt GitHub finished as a failure) are
        read again, and the new ones kept."""
        kept = {"7:1": {"conclusion": "cancelled", "jobs": []}}
        ci = snapshot.develop_ci(CFG, A, kept)
        self.assertIn(
            "repos/o/r/actions/runs/7/attempts/1/jobs?per_page=50", self.gh.read
        )
        self.assertEqual(ci["runs"]["CI"]["rocke_failed"], ["unit (shard 1)"])
        self.assertEqual(kept["7:1"]["conclusion"], "failure")

    def test_a_running_attempt_is_not_kept(self):
        kept = {}
        self.gh.runs[A] = [self.gh.run(7, 1, "failure", status="in_progress")]
        snapshot.develop_ci(CFG, A, kept)
        self.assertEqual(kept, {})


def ago(hours: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - hours * 3600))


class TestNoRun(Base):
    def test_a_commit_with_no_run_settles_the_hours_after_it_was_first_seen_with_none(
        self,
    ):
        """The first read with no run starts the count (however old the commit); the next reads keep it; it settles
        once NO_RUN_SETTLE_H have passed since."""
        ci = snapshot.develop_ci(CFG, B, {})
        self.assertFalse(snapshot.ci_settled(ci))
        self.assertEqual(ci["no_run_since"], ci["checked_at"])
        for since, settled in (
            (ago(1), False),
            (ago(snapshot.NO_RUN_SETTLE_H + 0.1), True),
        ):
            with self.subTest(since=since):
                self.gh.read = []
                ci = snapshot.develop_ci(CFG, B, {}, {"no_run_since": since})
                self.assertEqual(ci["no_run_since"], since)
                self.assertEqual(snapshot.ci_settled(ci), settled)
                self.assertEqual(ci["runs"], {})

    def test_a_run_that_comes_late_is_read(self):
        """A commit first seen with no run that gets one later has its run read, never a stale no-CI."""
        ci = snapshot.develop_ci(CFG, B, {}, {"no_run_since": ago(1)})
        self.gh.runs[B] = [self.gh.run(8, 1, "failure")]
        self.gh.read = []
        ci = snapshot.develop_ci(CFG, B, {}, ci)
        self.assertNotIn("no_run_since", ci)
        self.assertEqual(snapshot.ci_verdict(ci), "red")


class TestSnapshot(Base):
    def test_the_fingerprint_and_the_poll_share_the_runs_and_old_jobs_go(self):
        st = empty_state()
        st["develop"]["sha"] = A
        st["develop"]["ci"] = {
            A: {"complete": False},
            B: {"complete": False, "no_run_since": ago(snapshot.NO_RUN_SETTLE_H + 1)},
        }
        st[snapshot.JOBS_KEPT] = {"99:1": {"conclusion": "failure", "jobs": []}}
        with mock.patch.object(
            gitops, "fetch_develop", return_value=A
        ), mock.patch.object(
            gitops, "first_parent_recent", return_value=[(A, "a"), (B, "b")]
        ), gh_reads.scope(
            gh_reads.Reads()
        ):
            snapshot._develop(CFG, st, None)
            snap = snapshot.develop_snapshot(CFG, st)
        runs = [p for p in self.gh.read if "/actions/runs?" in p]
        self.assertEqual(len(runs), 2)  # one per commit, for both readers
        self.assertTrue(
            snapshot.ci_settled(snap["ci"][B])
        )  # no run, long since first seen with none
        self.assertEqual(list(st[snapshot.JOBS_KEPT]), ["7:1"])


if __name__ == "__main__":
    unittest.main()
