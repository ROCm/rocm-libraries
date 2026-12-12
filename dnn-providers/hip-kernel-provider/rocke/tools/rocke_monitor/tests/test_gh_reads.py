# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/gh_reads.py: in a scope, each GitHub answer is read once and every reader gets its own copy; a read that
fails is not kept; threads that ask at once make one read; a folder shares the answers between processes, up to their
age; outside a scope, and with no folder named, each read is live. The tick's change fingerprint and its poll share
one read of develop's runs at a commit, and a checks job's CI tools share the runs and the jobs at the head. GitHub is
a stub that fails on a read that should not happen; no network."""

import argparse
import contextlib
import io
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import ci_attempts  # noqa: E402
import ci_sha  # noqa: E402
import rkmon  # noqa: E402
from rkmon_lib import gh, gh_reads, retention, snapshot  # noqa: E402
from rkmon_lib.store import Store, empty_state  # noqa: E402

PATH = "repos/o/r/pulls/7/reviews?per_page=100"


class Once:
    """gh.rest that answers each path once and fails the test on a second read of it (`repeat`: how many reads of a
    path may be made)."""

    def __init__(self, test, answers=None, repeat=1):
        self.test, self.answers, self.repeat = test, answers or {}, repeat
        self.read: list[str] = []
        self.lock = threading.Lock()

    def rest(self, path, jq=None, paginate=False, timeout=120):
        with self.lock:
            if self.read.count(path) >= self.repeat:
                self.test.fail(f"read again: {path}")
            self.read.append(path)
        self.test.assertIsNone(jq)  # the readers filter GitHub's answer themselves
        return self.answers.get(path, [{"id": 1, "state": "APPROVED"}])


class TestReads(unittest.TestCase):
    def test_in_a_scope_each_answer_is_read_once_and_each_reader_gets_its_own_copy(
        self,
    ):
        once = Once(self)
        with mock.patch.object(gh, "rest", once.rest), gh_reads.scope(
            gh_reads.Reads()
        ) as reads:
            first = gh_reads.rest(PATH, paginate=True)
            first[0]["state"] = "changed by its reader"
            again = gh_reads.rest(PATH, paginate=True)
        self.assertEqual(again, [{"id": 1, "state": "APPROVED"}])
        self.assertEqual((once.read, reads.live), ([PATH], 1))

    def test_outside_a_scope_each_read_is_live(self):
        once = Once(self, repeat=2)
        with mock.patch.object(gh, "rest", once.rest), mock.patch.dict(os.environ):
            os.environ.pop(gh_reads.ENV, None)
            gh_reads.rest(PATH)
            gh_reads.rest(PATH)
        self.assertEqual(once.read, [PATH, PATH])

    def test_a_read_that_fails_is_not_kept(self):
        calls = []

        def rest(path, jq=None, paginate=False, timeout=120):
            calls.append(path)
            if len(calls) == 1:
                raise gh.GhError("gh api: HTTP 502")
            return {"private": False}

        with mock.patch.object(gh, "rest", rest), gh_reads.scope(gh_reads.Reads()):
            with self.assertRaises(gh.GhError):
                gh_reads.rest("repos/o/r")
            self.assertEqual(gh_reads.rest("repos/o/r"), {"private": False})
            self.assertEqual(gh_reads.rest("repos/o/r"), {"private": False})
        self.assertEqual(len(calls), 2)

    def test_threads_that_ask_at_once_make_one_read(self):
        once = Once(self)
        slow = once.rest

        def rest(*a, **k):
            time.sleep(0.05)
            return slow(*a, **k)

        got = []
        with mock.patch.object(gh, "rest", rest), gh_reads.scope(gh_reads.Reads()):
            threads = [
                threading.Thread(target=lambda: got.append(gh_reads.rest(PATH)))
                for _ in range(8)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual((len(got), once.read), (8, [PATH]))

    def test_a_folder_shares_the_answers_up_to_their_age(self):
        with tempfile.TemporaryDirectory() as d:
            once = Once(self)
            with mock.patch.object(gh, "rest", once.rest):
                with gh_reads.scope(gh_reads.Reads(d)):
                    gh_reads.rest(PATH)
                with gh_reads.scope(gh_reads.Reads(d, max_age_s=60)):
                    self.assertEqual(
                        gh_reads.rest(PATH), [{"id": 1, "state": "APPROVED"}]
                    )
                # the folder the environment names serves the tools a job runs, outside a scope
                with mock.patch.dict(os.environ, {gh_reads.ENV: d}):
                    gh_reads.rest(PATH)
            self.assertEqual(once.read, [PATH])
            # an answer older than the reader's age is read again
            for f in pathlib.Path(d).iterdir():
                os.utime(f, (time.time() - 120, time.time() - 120))
            again = Once(self)
            with mock.patch.object(gh, "rest", again.rest), gh_reads.scope(
                gh_reads.Reads(d, max_age_s=60)
            ):
                gh_reads.rest(PATH)
            self.assertEqual(again.read, [PATH])

    def test_the_kept_folder_is_in_the_cache_and_trimmed_after_a_day(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"paths": {"cache": d}}
            self.assertEqual(gh_reads.folder(cfg), pathlib.Path(d, gh_reads.FOLDER))
            kept = {k.name: k for k in retention.KEPT}["kept GitHub answers"]
            self.assertEqual(kept.path(cfg, None), pathlib.Path(d, gh_reads.FOLDER))
            self.assertEqual(kept.max_age_h(cfg), gh_reads.KEEP_H)
        self.assertIsNone(gh_reads.folder({}))


class TestKeep(unittest.TestCase):
    def test_an_answer_keep_refuses_is_neither_kept_nor_written(self):
        with tempfile.TemporaryDirectory() as d:
            reads = gh_reads.Reads(d, keep=lambda answer: answer == "yes")
            for answer in ("no", "no", "yes", "yes"):
                with reads.slot(("GET", "x")) as s:
                    if not s.found:
                        s.value = answer
                if answer == "no":
                    self.assertEqual(list(pathlib.Path(d).iterdir()), [])
            self.assertEqual(reads.live, 3)  # "no" twice, then "yes" once
            self.assertEqual(len(list(pathlib.Path(d).iterdir())), 1)
            with gh_reads.Reads(d).slot(("GET", "x")) as s:
                self.assertEqual((s.found, s.value), (True, "yes"))


class TestVisibility(unittest.TestCase):
    def test_a_public_answer_is_read_once_a_day_any_other_each_time(self):
        """A "public" answer is kept; "private" is read again each time, even one kept from before, so a repository
        made public gets the public rules at once."""
        from rkmon_lib import facts

        with tempfile.TemporaryDirectory() as d:
            cfg = {"repo": "o/r", "paths": {"cache": d}}
            answers, read = [{"private": True}], []

            def rest(path, paginate=False):
                read.append(path)
                return answers[0]

            with gh_reads.scope(gh_reads.kept(cfg, gh_reads.DAY_S)):
                with mock.patch.object(gh, "rest", rest):
                    gh_reads.rest(
                        "repos/o/r"
                    )  # kept from before, with no test of the answer
            with mock.patch.object(gh, "rest", rest):
                self.assertEqual(facts.visibility(cfg), "private")
                self.assertEqual(facts.visibility(cfg), "private")
                self.assertEqual(len(read), 3)
                answers[0] = {"private": False}
                self.assertEqual(facts.visibility(cfg), "public")
                self.assertEqual(facts.visibility(cfg), "public")
            self.assertEqual(len(read), 4)


class TestTick(unittest.TestCase):
    def test_the_fingerprint_and_the_poll_share_develop_s_runs(self):
        """run_tick: the change fingerprint (idle.decide) and the poll (do_poll) read develop's runs at a commit once
        between them (snapshot.watched_runs)."""
        cfg = {
            "repo": "o/r",
            "base_branch": "develop",
            "develop_watched_workflows": ["CI"],
        }
        path = f"repos/o/r/actions/runs?branch=develop&event=push&head_sha={'a' * 40}&per_page=50"
        once = Once(
            self,
            {path: {"workflow_runs": [{"id": 7, "name": "CI", "status": "queued"}]}},
        )

        class Polled(Exception):
            pass

        def decide(cfg, st, store, full=False, parts=None):
            snapshot.watched_runs(cfg, "a" * 40, "develop")
            return argparse.Namespace(idle=False, reasons=["x"], secs={})

        def do_poll(cfg, store, st, seed=False):
            self.assertEqual(snapshot.watched_runs(cfg, "a" * 40)["CI"]["id"], 7)
            raise Polled

        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d) / "state")
            st = empty_state()
            st["enabled"] = True
            store.save(st)
            with mock.patch.object(gh, "rest", once.rest), mock.patch.object(
                rkmon.idle, "decide", decide
            ), mock.patch.object(rkmon, "do_poll", do_poll), mock.patch.object(
                rkmon, "tick_checks", lambda st, store: []
            ), mock.patch.object(
                rkmon.ghlogins, "tick_lines", lambda cfg, store: []
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                with self.assertRaises(Polled):
                    rkmon.run_tick(
                        argparse.Namespace(force=False, full=False),
                        cfg,
                        store,
                        time.monotonic(),
                    )
        self.assertEqual(once.read, [path])


class TestChecksJob(unittest.TestCase):
    def test_the_ci_tools_of_one_checks_job_share_the_runs_and_the_jobs(self):
        """ci_attempts.py and ci_sha.py in one checks job (its folder, RKMON_GH_READS) read the runs at the head and a
        run's jobs once between them."""
        head = "a" * 40
        runs = f"repos/o/r/actions/runs?head_sha={head}&per_page=100"
        jobs = "repos/o/r/actions/runs/11/jobs?filter=all&per_page=50"
        once = Once(
            self,
            {
                runs: {
                    "workflow_runs": [
                        {
                            "id": 11,
                            "name": "CI",
                            "status": "completed",
                            "conclusion": "failure",
                            "run_attempt": 2,
                            "created_at": "t",
                        }
                    ]
                },
                jobs: [
                    {
                        "jobs": [
                            {
                                "id": 101,
                                "name": "unit",
                                "status": "completed",
                                "conclusion": "success",
                                "run_attempt": 2,
                            }
                        ]
                    }
                ],
            },
        )
        cfg = {
            "repo": "o/r",
            "develop_watched_workflows": ["CI"],
            "develop_rocke_job_pattern": "",
            "paths": {},
        }
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(
            os.environ, {gh_reads.ENV: str(pathlib.Path(d, "gh_reads"))}
        ), mock.patch.object(gh, "rest", once.rest), mock.patch.object(
            ci_sha.store, "load_config", return_value=cfg
        ), mock.patch.object(
            ci_sha.gh, "configure"
        ), mock.patch.object(
            ci_sha, "say", lambda line: None
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            self.assertEqual(ci_attempts.main(["ci_attempts.py", head, "o/r"]), 0)
            gh_reads._FROM_ENV.clear()  # the next tool is a process of its own
            self.assertEqual(ci_sha.main(["ci_sha.py", head, "x"]), 0)
        self.assertEqual(once.read, [runs, jobs])


if __name__ == "__main__":
    unittest.main()
