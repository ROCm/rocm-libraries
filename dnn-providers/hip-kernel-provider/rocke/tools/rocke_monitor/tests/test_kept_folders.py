# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Kept folders (rkmon_lib/retention.py, KEPT), the one home of what goes when: an entry older than its folder's hours
goes, then the oldest while the folder holds more than its cap; an entry that may not go stays; a dry run removes
nothing; low disk takes the oldest of any folder but nothing newer than an hour; the cleanup sweep prunes no job or
sanity folder of its own, nor the clash scan its facts.
"""

import contextlib
import os
import pathlib
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import clashes, cleanup, gh, guard, jobs, retention  # noqa: E402
from rkmon_lib.store import Store, empty_state  # noqa: E402

NOW = 2_000_000_000.0
H = 3600


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.d.name)
        self.store = Store(self.root / "state")

    def tearDown(self):
        self.d.cleanup()

    def entry(
        self,
        folder: pathlib.Path,
        name: str,
        age_h: float,
        size: int = 10,
        inner_age_h=None,
    ):
        """A file NAME of SIZE bytes, AGE_H hours old; with INNER_AGE_H, a folder holding it, the folder that old."""
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / name
        if inner_age_h is None:
            p.write_bytes(b"x" * size)
            os.utime(p, (NOW - age_h * H,) * 2)
        else:
            p.mkdir()
            (p / "f").write_bytes(b"x" * size)
            os.utime(p / "f", (NOW - inner_age_h * H,) * 2)
            os.utime(p, (NOW - age_h * H,) * 2)
        return p

    def kept(
        self,
        folder,
        hours=24,
        mb=None,
        may_go=None,
        newest_inside=False,
        name="test files",
    ):
        return retention.Kept(
            name,
            lambda cfg, store: folder,
            lambda cfg: hours,
            max_mb=(lambda cfg: mb) if mb is not None else None,
            may_go=may_go,
            newest_inside=newest_inside,
        )


class TestTrim(Base):
    def test_the_age_limit(self):
        f = self.root / "f"
        old, young = self.entry(f, "old", 25), self.entry(f, "young", 23)
        t = retention.trim({}, {}, self.store, self.kept(f), now=NOW)
        self.assertEqual([e.path for e in t.removed], [old])
        self.assertFalse(old.exists())
        self.assertTrue(young.exists())
        self.assertEqual(t.freed, 10)
        self.assertEqual(
            t.lines, ["RETENTION test files: removed 1 older than 24 h (0 MB)"]
        )

    def test_the_cap_takes_the_oldest_first(self):
        f = self.root / "f"
        mb = 2**20
        a, b, c = (
            self.entry(f, n, age, size=mb) for n, age in (("a", 3), ("b", 2), ("c", 1))
        )
        t = retention.trim({}, {}, self.store, self.kept(f, mb=1.5), now=NOW)
        self.assertEqual([e.path for e in t.removed], [a, b])
        self.assertTrue(c.exists())
        self.assertIn("2 over its 1.5 MB", t.lines[0])

    def test_an_entry_that_may_not_go_stays(self):
        f = self.root / "f"
        keep, other = self.entry(f, "keep", 99), self.entry(f, "other", 99)
        t = retention.trim(
            {},
            {},
            self.store,
            self.kept(f, may_go=lambda cfg, st: lambda p: p.name != "keep"),
            now=NOW,
        )
        self.assertEqual([e.path for e in t.removed], [other])
        self.assertTrue(keep.exists())

    def test_a_folder_still_written_to_stays(self):
        f = self.root / "f"
        busy = self.entry(f, "busy", 99, inner_age_h=1)
        idle = self.entry(f, "idle", 99, inner_age_h=30)
        t = retention.trim(
            {}, {}, self.store, self.kept(f, newest_inside=True), now=NOW
        )
        self.assertEqual([e.path for e in t.removed], [idle])
        self.assertTrue(busy.is_dir())
        self.assertFalse(idle.exists())

    def test_a_dry_run_removes_nothing(self):
        f = self.root / "f"
        old = self.entry(f, "old", 99)
        with mock.patch.object(
            retention, "_remove", lambda p: self.fail(f"a dry run removed {p}")
        ):
            t = retention.trim({}, {}, self.store, self.kept(f), now=NOW, dry=True)
        self.assertEqual(
            t.lines, ["RETENTION test files: would remove 1 older than 24 h (0 MB)"]
        )
        self.assertTrue(old.exists())

    def test_a_folder_not_there_is_nothing_to_trim(self):
        t = retention.trim({}, {}, self.store, self.kept(self.root / "none"), now=NOW)
        self.assertEqual(t, retention.Trimmed([], 0, []))


class TestForRoom(Base):
    def test_the_oldest_of_any_folder_go_until_there_is_room_but_none_under_an_hour(
        self,
    ):
        f, g = self.root / "f", self.root / "g"
        mb = 2**20
        f1 = self.entry(f, "f1", 5, size=mb)
        g1 = self.entry(g, "g1", 4, size=mb)
        f2 = self.entry(f, "f2", 3, size=mb)
        fresh = self.entry(g, "fresh", 0.5, size=mb)
        folders = (
            self.kept(f, hours=999, name="f files"),
            self.kept(g, hours=999, name="g files"),
        )
        free = lambda: 10 * mb + sum(
            mb for p in (f1, g1, f2, fresh) if not p.exists()
        )  # noqa: E731
        with mock.patch.object(retention, "KEPT", folders):
            t = retention.trim_for_room({}, {}, self.store, free, 12 * mb, now=NOW)
        self.assertEqual([e.path for e in t.removed], [f1, g1])
        self.assertTrue(f2.exists() and fresh.exists())
        self.assertEqual(
            t.lines,
            [
                "RETENTION low disk: removed the oldest 1 of the f files, 1 of the g files (2 MB)"
            ],
        )
        with mock.patch.object(
            retention, "KEPT", folders
        ):  # never one under an hour, however short of room
            t = retention.trim_for_room({}, {}, self.store, lambda: 0, 10**15, now=NOW)
        self.assertEqual([e.path for e in t.removed], [f2])
        self.assertTrue(fresh.exists())


class TestTheFolders(Base):
    def test_job_folders_and_sanity_outputs_are_kept_folders_with_the_jobs_days(self):
        cfg = {"paths": {"working_dir": str(self.root)}, "retention": {"job_days": 2}}
        jobs_dir, sanity = self.store.dir / "jobs", self.root / "scratch" / "sanity"
        done = self.entry(jobs_dir, "gate-1", 49, inner_age_h=49)
        (done / "rc").write_text("0\n")
        os.utime(done, (NOW - 49 * H,) * 2)
        young = self.entry(jobs_dir, "gate-2", 47, inner_age_h=47)
        (young / "rc").write_text("0\n")
        os.utime(young, (NOW - 47 * H,) * 2)
        run = self.entry(sanity, "abc123", 49, inner_age_h=49)
        t = retention.trim_all(cfg, empty_state(), self.store, now=NOW)
        self.assertCountEqual([e.path for e in t.removed], [done, run])
        self.assertTrue(young.is_dir())

    def test_the_running_sanity_and_bisect_the_guard_names_stay_with_no_writes_in_their_jobs(
        self,
    ):
        """A run started before its job's meta kept `writes` (an update landed while it ran): its output folders stay
        too, as the guard state names them."""
        cfg = {"paths": {"working_dir": str(self.root)}, "retention": {"job_days": 2}}
        sanity = self.root / "scratch" / "sanity"
        run = self.entry(sanity, "a" * 12, 999, inner_age_h=999)
        bis = self.entry(sanity, "bisect-INC-1", 999, inner_age_h=999)
        old = {"id": "x-1", "pid": 2**22 + 1, "started": "2026-01-01T00:00:00Z"}
        st = empty_state()
        st["guard"] = {
            "running": {"sha": "a" * 40, "job": dict(old, id="sanity-x-1")},
            "bisect": {"incident": "INC-1", "job": dict(old, id="bisect-INC-1-1")},
        }
        self.assertEqual(retention.trim_all(cfg, st, self.store, now=NOW).removed, [])
        t = retention.trim_for_room(
            cfg, st, self.store, lambda: 0, 1, now=NOW, dry=True
        )
        self.assertEqual(t.removed, [])
        self.assertTrue(run.is_dir() and bis.is_dir())
        st["guard"] = {"running": None, "bisect": None}
        t = retention.trim_all(cfg, st, self.store, now=NOW)
        self.assertCountEqual([e.path for e in t.removed], [run, bis])

    def test_what_a_job_in_use_writes_stays_in_every_trim(self):
        """A running sanity run's and bisect's output folders stay, old as they look (a long ctest writes deep inside
        them), in the age trim and in the low-disk trim; so does the folder of a job that ended while the state still
        names it. Once the state lets go of the jobs, they go."""
        cfg = {"paths": {"working_dir": str(self.root)}, "retention": {"job_days": 2}}
        sanity, jobs_dir = self.root / "scratch" / "sanity", self.store.dir / "jobs"
        run = self.entry(sanity, "a" * 12, 999, inner_age_h=999)
        bis = self.entry(sanity, "bisect-INC-1", 999, inner_age_h=999)
        ended = self.entry(jobs_dir, "sanity-x-1", 999, inner_age_h=999)
        (ended / "rc").write_text("0\n")
        os.utime(ended, (NOW - 999 * H,) * 2)

        def job(job_id, writes):
            return {
                "id": job_id,
                "pid": 2**22 + 1,
                "started": "2026-01-01T00:00:00Z",
                "timeout_min": 240,
                "writes": [writes],
            }

        st = empty_state()
        st["guard"] = {
            "running": {
                "sha": "a" * 40,
                "job": job("sanity-x-1", guard._out(cfg, "a" * 40)),
            },
            "bisect": {
                "incident": "INC-1",
                "job": job("bisect-INC-1-1", guard.bisect_dir(cfg, "INC-1")),
            },
        }
        self.assertEqual(retention.trim_all(cfg, st, self.store, now=NOW).removed, [])
        t = retention.trim_for_room(
            cfg, st, self.store, lambda: 0, 1, now=NOW, dry=True
        )
        self.assertEqual(t.removed, [])
        self.assertTrue(run.is_dir() and bis.is_dir() and ended.is_dir())
        st["guard"] = {"running": None, "bisect": None}
        t = retention.trim_all(cfg, st, self.store, now=NOW)
        self.assertCountEqual([e.path for e in t.removed], [run, bis, ended])

    def test_a_job_names_the_folders_it_writes(self):
        """jobs.start keeps WRITES in the job's meta, and the guard's sanity run names its output folder (the
        bisect's: tests/test_guard.py)."""
        job = jobs.start(
            self.store, "sanity", "x", "true", timeout_min=5, writes=["/w/out"]
        )
        self.assertEqual(job["writes"], ["/w/out"])
        self.assertIn(pathlib.Path("/w/out"), jobs.in_use({"j": job}, self.store))
        cfg = {"paths": {"working_dir": str(self.root), "repo": str(self.root)}}
        started = []
        st = empty_state()
        st["develop"] = {"last_green": {"sha": "b" * 40}}
        with contextlib.ExitStack() as stack:
            for name, value in (
                ("landed", lambda *a: []),
                ("emitter_families_at", lambda *a: []),
                ("helper_families", lambda *a: {}),
                ("sanity_script", lambda *a: "true"),
                ("_trees", lambda *a: []),
            ):
                stack.enter_context(mock.patch.object(guard, name, value))
            for name, value in (
                ("repository_folder", lambda c: "K"),
                ("worktree", lambda c, n: "/t"),
            ):
                stack.enter_context(mock.patch.object(guard.paths, name, value))
            stack.enter_context(
                mock.patch.object(guard.jobs, "free_tree", lambda *a: [])
            )
            stack.enter_context(
                mock.patch.object(guard.jobs, "take_heavy", lambda *a: None)
            )
            stack.enter_context(
                mock.patch.object(
                    guard.jobs,
                    "start",
                    lambda *a, **k: started.append(k) or {"id": "sanity-x-1"},
                )
            )
            guard.start_sanity(cfg, st, self.store, "a" * 40)
        self.assertEqual(started[0]["writes"], [guard._out(cfg, "a" * 40)])

    def test_ci_job_logs_and_clash_facts_are_kept_folders(self):
        """The CI job logs go after retention.job_logs_days, then the oldest past retention.job_logs_max_mb; the clash
        scan's facts after clashes.CACHE_DAYS; the clash scan prunes none of its own."""
        cfg = {
            "paths": {"working_dir": str(self.root)},
            "retention": {"job_logs_days": 2, "job_logs_max_mb": 15 / 2**20},
        }
        logs, clash = self.root / "cache" / "job_logs", self.root / "cache" / "clash"
        old = self.entry(logs, "1.log.gz", 49)
        older_young, young = self.entry(logs, "2.log.gz", 10), self.entry(
            logs, "3.log.gz", 5
        )
        days = clashes.CACHE_DAYS * 24
        stale, used = self.entry(clash, "a.json", days + 1), self.entry(
            clash, "b.json", days - 1
        )
        t = retention.trim_all(cfg, empty_state(), self.store, now=NOW)
        self.assertCountEqual([e.path for e in t.removed], [old, older_young, stale])
        self.assertTrue(young.is_file() and used.is_file())
        self.assertFalse(hasattr(clashes, "prune_cache"))

    def test_the_files_nothing_reads_go_an_hour_old(self):
        """The CI-at-a-SHA logs in <scratch>/ci_sha and the CI scope entries in <cache>/ci_scope, which nothing reads,
        go once retention.UNREAD_H old."""
        cfg = {"paths": {"working_dir": str(self.root)}}
        sha, scope = self.root / "scratch" / "ci_sha", self.root / "cache" / "ci_scope"
        old = [self.entry(sha, "job_1.log", 2), self.entry(scope, "a.json", 2)]
        new = [self.entry(sha, "job_2.log", 0.5), self.entry(scope, "b.json", 0.5)]
        t = retention.trim_all(cfg, empty_state(), self.store, now=NOW)
        self.assertCountEqual([e.path for e in t.removed], old)
        self.assertTrue(all(p.is_file() for p in new))

    def test_the_sweep_prunes_no_job_or_sanity_folder_of_its_own(self):
        cfg = {"repo": "ROCm/r", "paths": {"working_dir": str(self.root)}}
        (self.root / "repo").mkdir()
        done = self.entry(self.store.dir / "jobs", "gate-1", 999, inner_age_h=999)
        (done / "rc").write_text("0\n")
        run = self.entry(
            self.root / "scratch" / "sanity", "abc123", 999, inner_age_h=999
        )
        for p in (done, run):
            os.utime(p, (time.time() - 999 * H,) * 2)
        real = shutil.rmtree

        def rmtree(p, *a, **k):
            if pathlib.Path(p) in (done, run):
                raise AssertionError(f"the sweep removed {p}")
            return real(p, *a, **k)

        with mock.patch.object(cleanup.shutil, "rmtree", rmtree), mock.patch.object(
            gh, "rest", lambda *a, **k: self.fail("no PR to look up")
        ):
            lines = cleanup.sweep(cfg, empty_state(), self.store, self.root, limit=None)
        self.assertEqual(lines, [])
        self.assertTrue(done.is_dir() and run.is_dir())


if __name__ == "__main__":
    unittest.main()
