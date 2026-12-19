# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The clone's daily upkeep (rkmon_lib/upkeep.py), on a real partial clone: after a light and a deep run the clone is
whole (fsck finds no broken link) and still fetches a missing blob on demand; garbage older than the grace goes and
fresh garbage stays; old temporary pack files go and fresh ones stay; no run ever calls `git multi-pack-index repack`
or `git maintenance`; a budget that runs out stops the step and the next one does not run. The tick starts one job a
day at the time in the zone, retries a busy lock, says a failed job once, and the free-disk floor trims the kept
folders.
"""

import contextlib
import datetime as dt
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import idle, retention, upkeep  # noqa: E402
from rkmon_lib.store import Store, empty_state  # noqa: E402

UTC = dt.timezone.utc
REAL_GIT = shutil.which("git")
ID = ["-c", "user.name=t", "-c", "user.email=t@localhost"]


def git(repo, *args, lazy=True, check=True):
    env = dict(os.environ) if lazy else dict(os.environ, GIT_NO_LAZY_FETCH="1")
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        env=env,
        check=check,
    )


def utc(text):
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M").replace(tzinfo=UTC)


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.d.name)
        self.cfg = {"paths": {"working_dir": str(self.root)}}
        self.store = Store(self.root / "state")

    def tearDown(self):
        self.d.cleanup()


class Clone(Base):
    """A partial clone (blobs on demand) of a small origin, as the monitor's clone is."""

    def setUp(self):
        super().setUp()
        self.cfg["upkeep"] = {
            "min_free_gb": 0
        }  # the repack runs whatever this disk has free
        src = self.root / "src"
        src.mkdir()
        git(src, "init", "-q", "-b", "develop")
        git(src, "config", "uploadpack.allowFilter", "true")
        git(src, "config", "uploadpack.allowAnySHA1InWant", "true")
        for i in range(30):
            (src / f"f{i}.txt").write_text(f"file {i}\n")
        git(src, "add", ".")
        git(src, *ID, "commit", "-qm", "one")
        for i in range(3):
            (src / f"f{i}.txt").write_text(f"file {i} again\n")
        git(src, *ID, "commit", "-qam", "two")
        self.repo = self.root / "repo"
        subprocess.run(
            [
                "git",
                "clone",
                "-q",
                "--filter=blob:none",
                "--no-checkout",
                f"file://{src}",
                str(self.repo),
            ],
            check=True,
        )
        git(self.repo, "config", "gc.auto", "0")
        for i in range(5, 12):  # blob reads on demand: each a promisor pack
            git(self.repo, "cat-file", "-p", f"origin/develop:f{i}.txt")
        self.pack = self.repo / ".git" / "objects" / "pack"

    def garbage(self, text, age_h=0.0):
        p = subprocess.run(
            ["git", "-C", str(self.repo), "hash-object", "-w", "--stdin"],
            input=text,
            capture_output=True,
            text=True,
        )
        sha = p.stdout.strip()
        if age_h:
            t = time.time() - age_h * 3600
            os.utime(self.repo / ".git" / "objects" / sha[:2] / sha[2:], (t, t))
        return sha

    def has(self, sha):
        return (
            git(self.repo, "cat-file", "-e", sha, lazy=False, check=False).returncode
            == 0
        )

    def assert_whole(self):
        fsck = git(
            self.repo,
            "fsck",
            "--connectivity-only",
            "--no-progress",
            lazy=False,
            check=False,
        )
        self.assertEqual(fsck.returncode, 0, fsck.stdout + fsck.stderr)
        self.assertNotIn("broken link", fsck.stdout + fsck.stderr)
        self.assertEqual(
            git(self.repo, "cat-file", "-p", "origin/develop:f20.txt").stdout,
            "file 20\n",
        )

    def run_upkeep(self, deep, **kw):
        return upkeep.run(
            self.cfg, empty_state(), self.store, deep=deep, budget_min=0, **kw
        )


class TestOnAPartialClone(Clone):
    def test_a_light_run_keeps_the_clone_whole_and_drops_only_old_garbage(self):
        old, fresh = self.garbage("old\n", age_h=48), self.garbage("fresh\n")
        o = self.run_upkeep(deep=False)
        self.assertTrue(o.ok, o.lines)
        self.assertIn("UPKEEP light run: packs", o.record["line"])
        self.assertNotIn("deep", o.record)
        self.assertFalse(self.has(old))
        self.assertTrue(self.has(fresh))
        self.assert_whole()
        self.assertTrue(list(self.pack.glob("*.promisor")))

    def test_a_deep_run_keeps_fresh_garbage_apart_and_the_clone_whole(self):
        fresh = self.garbage("fresh\n")
        o = self.run_upkeep(deep=True)
        self.assertTrue(o.ok, o.lines)
        self.assertIn("deep", o.record)
        self.assertTrue(self.has(fresh))
        self.assertTrue(list(self.pack.glob("*.mtimes")))  # the cruft pack
        self.assert_whole()
        o = self.run_upkeep(deep=False)  # a light run after a deep one
        self.assertTrue(o.ok, o.lines)
        self.assert_whole()

    def test_old_temporary_pack_files_go_and_fresh_ones_stay(self):
        old, fresh = self.pack / "tmp_pack_old", self.pack / ".tmp-1-pack-new"
        old.write_bytes(b"x")
        fresh.write_bytes(b"x")
        t = time.time() - (upkeep.TMP_AGE_H + 1) * 3600
        os.utime(old, (t, t))
        o = self.run_upkeep(deep=False)
        self.assertIn("UPKEEP removed 1 temporary pack files (0 MB)", o.lines)
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())

    def test_a_dry_run_changes_nothing(self):
        old = self.garbage("old\n", age_h=48)
        before = sorted(p.name for p in self.pack.iterdir())
        o = self.run_upkeep(deep=True, dry=True)
        self.assertIsNone(o.record)
        self.assertIn(
            "UPKEEP would run: git repack -d --cruft --cruft-expiration=24.hours.ago --write-midx",
            o.lines,
        )
        self.assertTrue(self.has(old))
        self.assertEqual(sorted(p.name for p in self.pack.iterdir()), before)


class TestStubbedGit(Clone):
    """A git on PATH before the real one: it records each call, refuses the commands that break a partial clone, and
    sleeps on the step named by SLEEP_ON."""

    def setUp(self):
        super().setUp()
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        self.calls = self.root / "calls"
        (bin_dir / "git").write_text(
            "#!/bin/bash\n"
            f'echo "$*" >> {self.calls}\n'
            'case " $* " in *" multi-pack-index repack"*|*" maintenance "*) echo "forbidden: $*" >&2; exit 99;; esac\n'
            'if [ -n "${SLEEP_ON:-}" ] && [[ " $* " == *" $SLEEP_ON "* ]]; then sleep 60; fi\n'
            f'exec {REAL_GIT} "$@"\n'
        )
        (bin_dir / "git").chmod(0o755)
        self.env = {"PATH": f"{bin_dir}:{os.environ['PATH']}"}

    def called(self):
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def test_no_run_calls_what_breaks_a_partial_clone(self):
        with mock.patch.dict(os.environ, self.env):
            for deep in (True, False):
                o = self.run_upkeep(deep=deep)
                self.assertTrue(o.ok, o.lines)
        self.assertTrue(
            any(" repack -d --cruft " in f" {c} " for c in self.called()), self.called()
        )
        for c in self.called():
            self.assertNotIn("multi-pack-index repack", c)
            self.assertNotIn("maintenance", c)

    def test_a_spent_budget_stops_the_step_and_the_next_does_not_run(self):
        with mock.patch.dict(os.environ, dict(self.env, SLEEP_ON="prune")):
            t0 = time.monotonic()
            o = upkeep.run(self.cfg, empty_state(), self.store, budget_min=1 / 60)
            took = time.monotonic() - t0
        self.assertLess(took, 30)
        self.assertIn(
            "UPKEEP light: git prune stopped: the 0.0166667 min budget ran out", o.lines
        )
        self.assertTrue(any(" prune " in f" {c} " for c in self.called()))
        self.assertFalse(
            any(" repack " in f" {c} " for c in self.called()), self.called()
        )
        self.assertTrue(o.ok)
        self.assertIn("cut short", o.record["line"])
        self.assertNotIn("deep", o.record)


class TestRun(Base):
    def test_no_clone_is_nothing_to_do(self):
        o = upkeep.run(self.cfg, empty_state(), self.store)
        self.assertEqual(
            o.lines, [f"UPKEEP no clone at {self.root / 'repo'}: nothing to do"]
        )

    def test_a_busy_lock_leaves_the_run_to_a_later_tick(self):
        (self.root / "repo").mkdir()
        git(self.root / "repo", "init", "-q")
        with mock.patch.object(upkeep.gitops, "clone_lock") as lock:
            lock.return_value.__enter__.return_value = False
            o = upkeep.run(self.cfg, empty_state(), self.store, lock_wait_s=0)
        self.assertIsNone(o.record)
        self.assertTrue(o.lines[-1].startswith("UPKEEP busy"))

    def test_a_lock_file_that_cannot_be_opened_fails_the_run(self):
        """Not "busy", which a later tick would try again each time: the run fails (the tick says UPKEEP_FAILED once,
        with its log), saying why."""
        git(self.root, "init", "-q", "repo")
        git_dir = self.root / "repo" / ".git"
        git_dir.chmod(0o555)
        self.addCleanup(lambda: git_dir.exists() and git_dir.chmod(0o755))
        o = upkeep.run(self.cfg, empty_state(), self.store, lock_wait_s=0)
        self.assertFalse(o.ok)
        self.assertEqual(
            o.lines[-1],
            f"UPKEEP failed: the clone's lock file {git_dir / 'rkmon-clone.lock'} cannot be opened: Permission denied; "
            "nothing ran",
        )
        self.assertEqual(o.record["line"], o.lines[-1])

    def test_a_deep_run_without_room_for_its_packs_runs_light(self):
        (self.root / "repo").mkdir()
        git(self.root / "repo", "init", "-q")
        floor = upkeep.number({}, "min_free_gb") * 2**30
        with mock.patch.object(
            upkeep,
            "counts",
            lambda repo: {"size-pack": 10 * 2**20, "packs": 3, "count": 0},
        ), mock.patch.object(
            upkeep.shutil, "disk_usage", lambda p: mock.Mock(free=floor + 2**30)
        ), mock.patch.object(
            upkeep, "git_step", lambda repo, args, t: upkeep.Ran(0, "")
        ):
            o = upkeep.run(self.cfg, empty_state(), self.store, deep=True, budget_min=0)
        self.assertTrue(
            any(
                line.startswith("UPKEEP deep run skipped: it needs") for line in o.lines
            ),
            o.lines,
        )
        self.assertNotIn("deep", o.record)

    def stubbed(self, free_gb_over_floor, sizes, busy_at=None, deep=False):
        """A run on stubbed git and disk; the order of its lock takes, releases and git steps."""
        if not (self.root / "repo").is_dir():
            git(self.root, "init", "-q", "repo")
        floor = upkeep.number({}, "min_free_gb") * 2**30
        events = []

        @contextlib.contextmanager
        def lock(repo, wait_s=0, sole=False):
            n = sum(1 for e in events if e[0] == "lock")
            events.append(("lock", sole))
            yield n != busy_at
            events.append(("unlock",))

        def step(repo, args, t):
            events.append(("git", args[0]))
            return upkeep.Ran(0, "")

        free = mock.Mock(free=floor + free_gb_over_floor * 2**30)
        with mock.patch.object(upkeep.gitops, "clone_lock", lock), mock.patch.object(
            upkeep, "counts", lambda repo: {"size-pack": 0, "packs": 3, "count": 0}
        ), mock.patch.object(upkeep, "pack_sizes", lambda d: sizes), mock.patch.object(
            upkeep.shutil, "disk_usage", lambda p: free
        ), mock.patch.object(
            upkeep, "git_step", step
        ):
            o = upkeep.run(
                self.cfg,
                empty_state(),
                self.store,
                deep=deep,
                budget_min=0,
                lock_wait_s=0,
            )
        return o, events

    def test_each_step_takes_the_lock_on_its_own_and_the_prune_sole(self):
        """The ticks' fetches and the stagings get the lock between the steps; the prune, which rewrites the shallow
        file, takes it sole."""
        o, events = self.stubbed(100, [2**20])
        self.assertTrue(o.ok, o.lines)
        self.assertEqual(
            events,
            [
                ("lock", False),
                ("unlock",),
                ("lock", True),
                ("git", "prune"),
                ("unlock",),
                ("lock", False),
                ("git", "repack"),
                ("unlock",),
            ],
        )

    def test_a_step_whose_lock_stays_busy_does_not_run(self):
        """Nor do the ones after it; the run is not the day's (no `ran`), so a tick tries again."""
        o, events = self.stubbed(100, [2**20], busy_at=1)
        self.assertNotIn(("git", "prune"), events)
        self.assertNotIn(("git", "repack"), events)
        short = "git prune, git repack did not run: the clone's lock stayed busy"
        self.assertIn(f"UPKEEP light: {short}", o.lines)
        self.assertIn("cut short", o.record["line"])
        self.assertEqual(o.record["short"], short)
        self.assertNotIn("ran", o.record)
        o, events = self.stubbed(100, [2**20])
        self.assertIsNone(o.record["short"])
        self.assertIn("ran", o.record)

    def test_a_light_run_without_room_for_its_repack_skips_it(self):
        """Three packs of 1 GB are all rewritten: under the floor plus 3 GB free the repack does not run (the prune
        does), and the record says why; with room it runs."""
        o, events = self.stubbed(2, [2**30] * 3)
        self.assertIn(("git", "prune"), events)
        self.assertNotIn(("git", "repack"), events)
        self.assertTrue(o.ok)
        self.assertTrue(
            o.record["skipped"].startswith(
                "the light run's repack did not run: it needs 23.0 GB free"
            ),
            o.record,
        )
        self.assertIn(f"UPKEEP {o.record['skipped']}", o.lines)
        o, events = self.stubbed(4, [2**30] * 3)
        self.assertIn(("git", "repack"), events)
        self.assertIsNone(o.record["skipped"])

    def test_the_geometric_repack_rewrites_the_packs_off_the_progression(self):
        rewrite = upkeep.geometric_rewrite
        self.assertEqual(rewrite([]), 0)
        self.assertEqual(rewrite([7]), 0)
        self.assertEqual(rewrite([1, 2, 4, 8]), 0)  # a progression: nothing to merge
        self.assertEqual(
            rewrite([1, 1, 1, 100]), 3
        )  # the small ones merge; the big one stays
        self.assertEqual(
            rewrite([5, 5, 5, 6]), 21
        )  # the merged ones outweigh the last: it joins
        self.assertEqual(rewrite([100, 1, 1, 1]), 3)  # in any order

    def test_the_free_disk_floor_trims_the_kept_folders(self):
        floor = upkeep.number({}, "min_free_gb") * 2**30
        seen = []

        def trim(cfg, st, store, free, want, dry=False):
            seen.append(want)
            return retention.Trimmed(
                [],
                3 * 2**30,
                ["RETENTION low disk: removed the oldest 2 of the job folders"],
            )

        with mock.patch.object(retention, "trim_for_room", trim):
            lines = upkeep.room({}, {}, self.store, lambda: floor - 1, dry=False)
            self.assertEqual(seen, [floor])
            self.assertEqual(
                lines[-1],
                "UPKEEP low disk: 20.0 GB free, floor 20.0 GB, trimmed 3.0 GB",
            )
            self.assertEqual(
                upkeep.room({}, {}, self.store, lambda: floor, dry=False), []
            )
        self.assertEqual(seen, [floor])

    def test_a_sigterm_ends_the_command_through_its_finally_blocks(self):
        """rk stop, the job's time limit or a container's stop sends SIGTERM: the run ends as on an exit (its
        `finally` blocks run: the git step is stopped, the locks go), and the handler before it comes back.
        """
        import signal

        seen = []
        before = signal.signal(signal.SIGTERM, lambda *a: seen.append("default"))
        self.addCleanup(signal.signal, signal.SIGTERM, before)
        mine = signal.getsignal(signal.SIGTERM)

        def run(*a, **k):
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(2)
                seen.append("ran on")
            finally:
                seen.append("finally")
            return upkeep.Outcome([], None, True)

        with mock.patch.object(upkeep, "run", run):
            with self.assertRaises(SystemExit) as stop:
                upkeep.command({}, self.store, False, None, False, True, say=print)
        self.assertEqual((stop.exception.code, seen), (143, ["finally"]))
        self.assertIs(signal.getsignal(signal.SIGTERM), mine)

    def test_an_exit_stops_the_git_step_and_all_it_started(self):
        killed = []

        class Step:
            pid = 4242

            def communicate(self, timeout=None):
                raise SystemExit(143)

            def wait(self, timeout=None):
                return -9

        with mock.patch.object(
            upkeep.subprocess, "Popen", lambda *a, **k: Step()
        ), mock.patch.object(upkeep.os, "killpg", lambda *a: killed.append(a)):
            with self.assertRaises(SystemExit):
                upkeep.git_step("/r", ["prune"], None)
        self.assertEqual(killed, [(4242, upkeep.signal.SIGKILL)])

    def test_the_command_keeps_the_record_in_the_state(self):
        self.store.save(empty_state())
        rec = {"ran": "2026-12-09T08:00:00Z", "line": "UPKEEP light run: ..."}
        said = []
        with mock.patch.object(
            upkeep, "run", lambda *a, **k: upkeep.Outcome(["UPKEEP x"], rec, True)
        ):
            rc = upkeep.command(
                {}, self.store, False, None, False, True, say=said.append
            )
        self.assertEqual((rc, said), (0, ["UPKEEP x"]))
        self.assertEqual(self.store.load()["upkeep"]["ran"], "2026-12-09T08:00:00Z")


class TestSchedule(Base):
    """In Toronto, 03:00 is 08:00 UTC in December."""

    def setUp(self):
        super().setUp()
        self.cfg["time_zone"] = "America/Toronto"
        git(self.root, "init", "-q", "repo")
        self.st = empty_state()
        self.started = []

        def start(store, kind, name, script, timeout_min, env=None):
            self.started.append((kind, name, script))
            return {
                "id": f"{kind}-{name}-1",
                "pid": 1,
                "started": "2026-12-09T08:30:00Z",
                "timeout_min": timeout_min,
            }

        p = mock.patch.object(upkeep.jobs, "start", start)
        p.start()
        self.addCleanup(p.stop)

    def tick(self, when, status="running"):
        with mock.patch.object(upkeep.jobs, "status", lambda store, job: status):
            return upkeep.tick(self.cfg, self.st, self.store, when=utc(when))

    def test_one_job_at_the_time_in_the_zone(self):
        self.assertEqual(self.tick("2026-12-09T07:59"), [])
        lines = self.tick("2026-12-09T08:30")
        self.assertEqual(
            lines, ["UPKEEP_START the clone's deep upkeep run (upkeep-deep-1)"]
        )  # no deep run yet
        self.assertIn(" upkeep --scheduled --deep", self.started[0][2])
        self.assertEqual(self.tick("2026-12-09T08:31"), [])  # running
        self.assertEqual(len(self.started), 1)
        upkeep.remember(
            self.st, {"ran": "2026-12-09T08:30:05Z", "deep": "2026-12-09T08:30:05Z"}
        )
        self.assertEqual(self.tick("2026-12-09T09:00", status="done"), [])  # ran today
        self.assertIsNone(self.st["upkeep"]["job"])
        self.assertEqual(
            upkeep.due_at(self.cfg, self.st, utc("2026-12-09T09:00")),
            utc("2026-12-10T08:00"),
        )
        self.tick("2026-12-10T08:00", status="done")
        self.assertEqual(self.started[-1][1], "light")  # the deep run is a week away

    def test_the_timer_names_the_next_run_and_none_while_one_runs(self):
        self.st["upkeep"] = {
            "ran": "2026-12-09T08:30:05Z",
            "deep": "2026-12-09T08:30:05Z",
        }
        with mock.patch.object(upkeep, "_utcnow", lambda: utc("2026-12-09T12:00")):
            due = list(idle.TIMERS["upkeep"].due(self.cfg, self.st, self.store))
            self.assertEqual(due, [("clone upkeep", "2026-12-10T08:00:00Z")])
            self.st["upkeep"]["job"] = {"id": "upkeep-light-1"}
            with mock.patch.object(upkeep.jobs, "status", lambda store, job: "running"):
                self.assertEqual(
                    list(idle.TIMERS["upkeep"].due(self.cfg, self.st, self.store)), []
                )

    def test_a_busy_lock_is_tried_again_within_the_window(self):
        self.tick("2026-12-09T08:00")
        self.assertEqual(
            self.tick("2026-12-09T08:05", status="done"), []
        )  # its lock was busy: nothing recorded
        self.assertEqual(len(self.started), 1)
        self.tick("2026-12-09T08:15", status="done")
        self.assertEqual(len(self.started), 2)
        self.st["upkeep"]["tried"] = "2026-12-09T13:50:00Z"
        self.assertEqual(  # past the window: tomorrow's
            upkeep.due_at(self.cfg, self.st, utc("2026-12-09T13:55")),
            utc("2026-12-10T08:00"),
        )

    def test_a_run_cut_short_is_tried_again_and_said_once_a_day_when_the_window_ends(
        self,
    ):
        """A run whose steps' lock stayed busy is no day's run: a tick starts another RETRY_MIN later within the
        window; once the window ends with it still short, UPKEEP_SHORT, once that day.
        """
        self.st["upkeep"] = {
            "ran": "2026-12-08T08:00:05Z",
            "deep": "2026-12-08T08:00:05Z",
        }
        self.tick("2026-12-09T08:00")
        short = "git prune, git repack did not run: the clone's lock stayed busy"
        upkeep.remember(self.st, {"short": short, "line": "UPKEEP light run cut short"})
        self.assertEqual(self.tick("2026-12-09T08:05", status="done"), [])
        self.tick("2026-12-09T08:15", status="done")
        self.assertEqual(len(self.started), 2)  # tried again
        self.st["upkeep"]["tried"] = "2026-12-09T13:50:00Z"
        self.assertEqual(
            self.tick("2026-12-09T13:59", status="done"), []
        )  # the window is still open
        lines = self.tick("2026-12-09T14:00", status="done")
        self.assertEqual(
            lines,
            [
                f"UPKEEP_SHORT the clone's upkeep did not finish within 6 h of its time: {short} at each try. The "
                "next run is at its time (2026-12-10 03:00 EST)"
            ],
        )
        self.assertEqual(
            self.tick("2026-12-09T20:00", status="done"), []
        )  # once that day
        self.assertEqual(len(self.started), 2)
        self.assertEqual(
            len(self.tick("2026-12-10T14:00", status="done")), 1
        )  # still short the next day

    def test_a_failed_job_is_said_once(self):
        self.tick("2026-12-09T08:00")
        upkeep.remember(self.st, {"ran": "2026-12-09T08:00:05Z"})
        lines = self.tick("2026-12-09T08:20", status="failed(rc=1)")
        self.assertEqual(len(lines), 1)
        self.assertTrue(
            lines[0].startswith("UPKEEP_FAILED upkeep-deep-1: failed(rc=1)"), lines
        )
        self.assertEqual(self.tick("2026-12-09T08:40", status="failed(rc=1)"), [])

    def test_a_skipped_repack_is_said_once(self):
        self.tick("2026-12-09T08:00")
        skipped = "the light run's repack did not run: it needs 23.0 GB free"
        upkeep.remember(self.st, {"ran": "2026-12-09T08:00:05Z", "skipped": skipped})
        lines = self.tick("2026-12-09T08:20", status="done")
        self.assertEqual(lines, [f"UPKEEP_SKIPPED upkeep-deep-1: {skipped}"])
        self.assertEqual(self.tick("2026-12-09T08:40", status="done"), [])

    def test_without_a_clone_there_is_no_upkeep(self):
        import shutil as sh

        sh.rmtree(self.root / "repo")
        with mock.patch.object(upkeep, "_utcnow", lambda: utc("2026-12-09T08:30")):
            self.assertEqual(
                list(idle.TIMERS["upkeep"].due(self.cfg, self.st, self.store)), []
            )
        self.assertEqual(self.tick("2026-12-09T08:30"), [])
        self.assertEqual(self.started, [])

    def test_nothing_starts_while_the_monitor_is_halted(self):
        with mock.patch.object(upkeep, "halted", lambda st: "stopped"):
            self.assertEqual(self.tick("2026-12-09T08:30"), [])
        self.assertEqual(self.started, [])


if __name__ == "__main__":
    unittest.main()
