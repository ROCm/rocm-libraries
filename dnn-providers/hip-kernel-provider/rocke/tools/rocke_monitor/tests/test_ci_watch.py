# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/ci_watch.py: the tick applies the post gate's CI premise to a review once the CI at its head has finished
after the post. A test job of the watched folder that failed after our review, and that the base does not fail the
same, queues a review above red again; so does a green review whose head's CI, once finished, does not cover the PR.
Made-up state, check runs, logs and facts; GitHub is faked."""

import datetime as dt
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rkmon_lib import ci_scope, ci_watch, gh, known_infra, review  # noqa: E402

SHA, DEV = "a" * 40, "d" * 40
AT = "2026-01-05T10:30:00Z"  # our post
T94 = "Linux / Test gfx94X / Test kit (gfx94X)"
BUILD = "Linux / Build gfx94X"


def run(
    name: str,
    job_id: int,
    conclusion: str = "success",
    status: str = "completed",
    completed: str = "2026-01-05T11:00:00Z",
) -> dict:
    done = status == "completed"
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion if done else "-",
        "started": "2026-01-05T10:00:00Z",
        "completed": completed if done else "",
        "url": f"https://github.com/ROCm/r/actions/runs/1/job/{job_id}",
    }


class Store:
    def __init__(self):
        self.journaled = []

    def journal(self, kind: str, line: str) -> None:
        self.journaled.append((kind, line))


class TestAfterPost(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = {
            "repo": "o/r",
            "rocke_path": "prov/kit",
            "develop_rocke_job_pattern": "kit",
            "paths": {"working_dir": tmp.name},
        }
        self.st = {
            "prs": {"7": self.rec()},
            "develop": {"sha": DEV, "ci": {"c" * 40: {}, "e" * 40: {}}},
        }
        self.store = Store()
        self.runs = {SHA: [run(T94, 3, "failure"), run(BUILD, 5)]}
        self.read = []
        self.logs = {3: "Start 1: other_test\n", 6: "Start 1: kit_unit\n"}
        for target, name, value in (
            (ci_watch.ci_runs, "check_runs", self.check_runs),
            (gh, "raw", self.raw),
        ):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(known_infra, "explain", return_value={T94: ""})
        self.explain = p.start()
        self.addCleanup(p.stop)

    @staticmethod
    def rec(**changes) -> dict:
        d = {
            "status": "open",
            "head": SHA,
            "base": "develop",
            "ci_rollup": "FAILURE",
            "ours": {"head": SHA, "at": AT, "verdict": "🟡"},
        }
        d.update(changes)
        return d

    def check_runs(self, cfg: dict, sha: str) -> list[dict]:
        self.read.append(sha)
        if isinstance(self.runs.get(sha), Exception):
            raise self.runs[sha]
        return [dict(r) for r in self.runs.get(sha, [])]

    def raw(self, path: str) -> str:
        job = int(path.split("/jobs/")[1].split("/")[0])
        if job not in self.logs:
            raise gh.GhError("HTTP 404")
        return self.logs[job]

    def tick(self) -> list[str]:
        return ci_watch.after_post(self.cfg, self.st, self.store)

    def facts(self, **changes) -> None:
        d = {
            "head": SHA,
            "in_scope": True,
            "ci_change": False,
            "registered": ["kit_unit"],
            "reach": {},
        }
        d.update(changes)
        p = ci_scope.facts_path(self.cfg, 7)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d))

    def test_a_test_job_that_failed_after_our_review_queues_it_again(self):
        self.assertEqual(
            self.tick(),
            [
                f"CI_AFTER_POST #7 at {SHA[:10]}: {T94} failed after our review ({AT}), and develop does not fail "
                "the same (not known infrastructure): the review is queued again"
            ],
        )
        self.assertEqual(self.st[review.FIRST], [{"pr": 7, "again": True}])
        self.explain.assert_called_once_with(
            self.cfg,
            self.st,
            7,
            SHA,
            [T94],
            base=[DEV, "c" * 40, "e" * 40],
            base_name="develop",
            logs=mock.ANY,
            runs=mock.ANY,
            deadline=mock.ANY,
        )
        mark = self.st["prs"]["7"]["ci_after"]
        self.assertEqual(
            (mark["seen"], mark["queued"], mark["running"]), ([T94], [T94], 0)
        )
        self.assertEqual(
            (self.tick(), self.read), ([], [SHA])
        )  # nothing new: not read again

    def test_a_failure_from_before_our_review_or_known_infrastructure_queues_nothing(
        self,
    ):
        self.runs[SHA] = [run(T94, 3, "failure", completed="2026-01-05T10:20:00Z")]
        self.assertEqual(self.tick(), [])
        self.explain.assert_not_called()
        self.runs[SHA] = [run(T94, 3, "failure")]
        self.st["prs"]["7"]["ci_after"]["read"] = ""  # read again
        self.explain.return_value = {T94: "signature `cache`"}
        self.assertEqual(self.tick(), [])
        mark = self.st["prs"]["7"]["ci_after"]
        self.assertEqual((mark["seen"], mark["queued"]), ([T94], []))
        self.assertNotIn(review.FIRST, self.st)
        self.runs[SHA] = [
            run("Linux / Build gfx950", 9, "failure")
        ]  # no test job of the watched folder
        self.st["prs"]["7"]["ci_after"]["read"] = ""
        self.assertEqual(self.tick(), [])
        self.assertEqual(self.explain.call_count, 1)

    def test_the_reviews_it_leaves_alone(self):
        for changes, more in (
            (
                {"ours": {"head": SHA, "at": AT, "verdict": "🔴"}},
                {},
            ),  # red says it does not merge already
            (
                {"ours": {"head": "b" * 40, "at": AT, "verdict": "🟡"}},
                {},
            ),  # our review is of another head
            ({"ours": {"head": SHA, "verdict": "🟡"}}, {}),  # no review of ours
            ({"status": "merged"}, {}),
            ({"ci_rollup": "PENDING"}, {}),
            (
                {"ci_rollup": "SUCCESS"},
                {},
            ),  # a 🟡 review: its coverage is not the tick's to check
            ({}, {"review_skip": [7]}),
            ({}, {"review_ready": [{"pr": 7}]}),
        ):
            with self.subTest(changes=changes, more=more):
                self.st = dict(
                    {"prs": {"7": self.rec(**changes)}, "develop": {"sha": DEV}}, **more
                )
                self.assertEqual(self.tick(), [])
                self.assertEqual(self.read, [])

    def test_a_read_that_fails_is_tried_on_a_later_tick(self):
        self.runs[SHA] = gh.GhError("HTTP 502")
        self.assertEqual(self.tick(), [])
        self.runs[SHA] = [run(T94, 3, "failure")]
        self.explain.return_value = None  # known_infra could not read the check runs
        self.assertEqual(self.tick(), [])
        self.assertEqual(self.st["prs"]["7"]["ci_after"]["read"], "")
        self.explain.return_value = {T94: ""}
        self.assertEqual(len(self.tick()), 1)
        self.assertEqual(self.read, [SHA, SHA, SHA])

    def test_past_its_time_limit_the_step_stops_and_the_next_tick_goes_on(self):
        """Past the step's time limit no PR is started: the next tick starts at the PR after the one it ended on. A PR
        whose jobs explain did not all reach is read again, for those jobs only, when its turn comes.
        """
        self.st["prs"]["8"] = self.rec()
        self.assertEqual(
            len(ci_watch.after_post(self.cfg, self.st, self.store, limit_s=0)), 1
        )
        self.assertEqual(
            (self.read, self.st["ci_after_next"], self.st["prs"]["8"].get("ci_after")),
            ([SHA], 8, None),
        )
        self.assertEqual(
            len(ci_watch.after_post(self.cfg, self.st, self.store, limit_s=0)), 1
        )
        self.assertIn("ci_after", self.st["prs"]["8"])
        self.assertEqual(self.st["ci_after_next"], 7)
        self.st["prs"] = {"7": self.rec()}
        self.st.pop("ci_after_next")
        t950 = "Linux / Test gfx950 / Test kit (gfx950)"
        self.runs[SHA] = [run(T94, 3, "failure"), run(t950, 4, "failure")]
        self.explain.return_value = {T94: ""}  # explain stopped before t950
        self.tick()
        mark = self.st["prs"]["7"]["ci_after"]
        self.assertEqual((mark["seen"], mark["read"]), ([T94], ""))
        self.explain.return_value = {t950: "signature `cache`"}
        self.tick()
        self.assertEqual(self.explain.call_args.args[4], [t950])
        self.assertEqual(self.st["prs"]["7"]["ci_after"]["seen"], [T94, t950])

    def test_a_new_head_or_post_starts_over(self):
        self.tick()
        self.st["prs"]["7"].update(
            head="f" * 40,
            ours={"head": "f" * 40, "at": "2026-01-05T12:00:00Z", "verdict": "🟡"},
        )
        self.runs["f" * 40] = [run(T94, 3, "failure", completed="2026-01-05T12:30:00Z")]
        self.assertEqual(len(self.tick()), 1)
        mark = self.st["prs"]["7"]["ci_after"]
        self.assertEqual(
            (mark["head"], mark["at"], mark["seen"]),
            ("f" * 40, "2026-01-05T12:00:00Z", [T94]),
        )

    def test_a_green_review_is_checked_for_coverage_once_its_ci_has_finished(self):
        self.facts()
        self.st["prs"]["7"].update(
            ci_rollup="SUCCESS", ours={"head": SHA, "at": AT, "verdict": "🟢"}
        )
        self.runs[SHA] = [run(T94, 3), run(BUILD, 5, status="in_progress")]
        self.assertEqual(self.tick(), [])  # still running: nothing decided
        mark = self.st["prs"]["7"]["ci_after"]
        self.assertEqual((mark.get("covered"), mark["running"]), (None, 1))
        self.assertEqual(
            (self.tick(), len(self.read)), ([], 1)
        )  # read again only READ_EVERY_MIN later
        mark["read"] = "2026-01-05T11:00:00Z"
        self.runs[SHA] = [run(T94, 3), run(BUILD, 5)]
        lines = self.tick()
        self.assertEqual(len(lines), 1)
        self.assertTrue(
            lines[0].startswith(
                f"CI_AFTER_POST #7 at {SHA[:10]}: the CI at the head finished after our green review and does not "
                "cover the PR (the GPU test jobs ran none of the watched folder's 1 CTest entries"
            ),
            lines[0],
        )
        self.assertEqual(self.st[review.FIRST], [{"pr": 7, "again": True}])
        self.assertTrue(mark["covered"])
        self.assertEqual(
            (self.tick(), len(self.read)), ([], 2)
        )  # checked once for the head and the post

    def test_a_green_review_whose_ci_covers_the_pr_or_without_facts_stays(self):
        self.st["prs"]["7"].update(
            ci_rollup="SUCCESS", ours={"head": SHA, "at": AT, "verdict": "🟢"}
        )
        self.runs[SHA] = [run(T94, 6)]
        self.assertEqual(self.tick(), [])  # no facts for the head
        self.assertTrue(self.st["prs"]["7"]["ci_after"]["covered"])
        del self.st["prs"]["7"]["ci_after"]
        self.facts()
        self.assertEqual(self.tick(), [])  # job 6 runs kit_unit
        self.assertTrue(self.st["prs"]["7"]["ci_after"]["covered"])
        self.assertNotIn(review.FIRST, self.st)

    def test_a_green_review_is_not_held_by_a_job_the_coverage_rules_do_not_read(self):
        self.facts()
        self.st["prs"]["7"].update(
            ci_rollup="FAILURE", ours={"head": SHA, "at": AT, "verdict": "🟢"}
        )
        self.runs[SHA] = [
            run(T94, 3),
            run(BUILD, 5),
            run("Lint / docs", 8, status="in_progress"),
        ]
        lines = self.tick()
        self.assertEqual(len(lines), 1)
        self.assertIn("does not cover the PR", lines[0])


def ago(minutes: float) -> str:
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class TestAfterPostWindow(unittest.TestCase):
    """A failing rollup, a job the verifier kept the light over and a job that alone held the header red are read
    again after the post, for WATCH_HOURS (TestAfterPost's made-up state, post time two hours ago).
    """

    rec = staticmethod(TestAfterPost.rec)
    check_runs = TestAfterPost.check_runs
    raw = TestAfterPost.raw
    tick = TestAfterPost.tick

    def setUp(self):
        TestAfterPost.setUp(self)
        self.at = ago(120)
        self.st["prs"]["7"]["ours"] = {"head": SHA, "at": self.at, "verdict": "🟡"}

    def failed_at(self, minutes: float, conclusion: str = "failure") -> dict:
        return run(T94, 3, conclusion, completed=ago(minutes))

    def test_a_failing_rollup_is_read_again_while_the_window_lasts(self):
        self.runs[SHA] = [run(T94, 3, "failure", completed=ago(150)), run(BUILD, 5)]
        self.assertEqual(self.tick(), [])  # failed before our post
        mark = self.st["prs"]["7"]["ci_after"]
        self.assertEqual(self.tick(), [])
        self.assertEqual(len(self.read), 1)  # READ_EVERY_MIN not yet passed
        mark["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        self.runs[SHA] = [
            self.failed_at(5),
            run(BUILD, 5),
        ]  # a re-run failed, the rollup still FAILURE
        lines = self.tick()
        self.assertEqual(len(self.read), 2)
        self.assertEqual(len(lines), 1)
        self.assertIn(f"{T94} failed after our review", lines[0])
        mark["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        self.st["prs"]["7"]["ours"]["at"] = mark["at"] = ago(
            ci_watch.WATCH_HOURS * 60 + 1
        )
        self.assertEqual(self.tick(), [])
        self.assertEqual(len(self.read), 2)  # past the window: not read again

    def test_a_kept_job_that_fails_again_queues_the_review_once(self):
        rec = self.st["prs"]["7"]
        self.assertTrue(ci_watch.mark_jobs(rec, SHA, kept=[T94]))
        self.assertEqual(rec["ci_after"]["kept"], [T94])
        self.runs[SHA] = [run(T94, 3, "failure", completed=ago(150))]
        self.assertEqual(self.tick(), [])  # the failure it was kept over
        rec["ci_after"]["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        self.runs[SHA] = [self.failed_at(5)]
        self.assertEqual(len(self.tick()), 1)
        self.assertEqual(self.st[review.FIRST], [{"pr": 7, "again": True}])
        rec["ci_after"]["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        self.assertEqual(self.tick(), [])  # seen: once

    def test_mark_jobs_needs_our_review_at_the_head(self):
        rec = self.rec(ours={"head": "b" * 40, "at": self.at, "verdict": "🟡"})
        self.assertFalse(ci_watch.mark_jobs(rec, SHA, kept=[T94]))
        self.assertNotIn("ci_after", rec)
        rec = self.rec(
            head="b" * 40, ours={"head": SHA, "at": self.at, "verdict": "🟡"}
        )
        self.assertFalse(ci_watch.mark_jobs(rec, SHA, kept=[T94]))

    def test_a_red_review_the_failing_jobs_alone_held_is_queued_once_they_pass(self):
        rec = self.st["prs"]["7"]
        rec["ours"]["verdict"] = "🔴"
        self.assertEqual(self.tick(), [])  # red, nothing forced: left alone
        self.assertEqual(self.read, [])
        self.assertTrue(ci_watch.mark_jobs(rec, SHA, forced=[T94]))
        self.runs[SHA] = [run(T94, 3, "failure", completed=ago(150))]
        self.assertEqual(self.tick(), [])  # still failing
        self.assertEqual(len(self.read), 1)
        self.assertEqual(self.tick(), [])
        self.assertEqual(len(self.read), 1)  # READ_EVERY_MIN not yet passed
        rec["ci_after"]["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        self.runs[SHA] = [run(T94, 4, completed=ago(5))]  # a re-run passed
        self.assertEqual(
            self.tick(),
            [
                f"CI_AFTER_POST #7 at {SHA[:10]}: {T94} now passes, which alone held our review 🔴: the review is "
                "queued again"
            ],
        )
        self.assertEqual(self.st[review.FIRST], [{"pr": 7, "again": True}])
        self.assertTrue(rec["ci_after"]["released"])
        rec["ci_after"]["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        rec["ci_rollup"] = "SUCCESS"
        self.assertEqual(self.tick(), [])  # once
        self.assertEqual(len(self.read), 2)

    def test_a_forced_job_is_read_when_the_rollup_changes_past_the_window(self):
        rec = self.st["prs"]["7"]
        rec["ours"].update(verdict="🔴", at=ago(ci_watch.WATCH_HOURS * 60 + 60))
        self.assertTrue(ci_watch.mark_jobs(rec, SHA, forced=[T94]))
        self.runs[SHA] = [run(T94, 3, "failure", completed=ago(150))]
        self.assertEqual(self.tick(), [])  # never read: read once
        rec["ci_after"]["read"] = ago(ci_watch.READ_EVERY_MIN + 1)
        self.assertEqual(self.tick(), [])
        self.assertEqual(
            len(self.read), 1
        )  # past the window, the rollup the same: not read
        rec["ci_rollup"] = "SUCCESS"
        self.runs[SHA] = [run(T94, 4, completed=ago(5))]
        self.assertEqual(len(self.tick()), 1)

    def test_the_marked_lines(self):
        self.assertIn(
            f"once {T94} passes", ci_watch.marked_line({"kept": [], "forced": [T94]})
        )
        self.assertIn(
            f"reads {T94} again for {ci_watch.WATCH_HOURS} h",
            ci_watch.marked_line({"kept": [T94], "forced": []}),
        )


class TestBase(unittest.TestCase):
    def test_develop_and_another_base(self):
        st = {
            "develop": {"sha": DEV, "ci": {DEV: {}, **{c * 40: {} for c in "bcefgh0"}}}
        }
        base, name = ci_watch._base({"repo": "o/r"}, st, {"base": "develop"}, {})
        self.assertEqual((base, name), ([DEV, *[c * 40 for c in "bcefg"]], "develop"))
        self.assertEqual(len(base), known_infra.BASE_COMMITS)
        bases = {}
        with mock.patch.object(
            ci_watch.gh, "rest", return_value=["1" * 40, "2" * 40]
        ) as rest:
            for _ in range(2):
                got = ci_watch._base({"repo": "o/r"}, st, {"base": "feature/x"}, bases)
                self.assertEqual(got, (["1" * 40, "2" * 40], "the base feature/x"))
        rest.assert_called_once_with(
            f"repos/o/r/commits?sha=feature%2Fx&per_page={known_infra.BASE_COMMITS}",
            jq="[.[].sha]",
        )
        with mock.patch.object(ci_watch.gh, "rest", side_effect=gh.GhError("HTTP 502")):
            self.assertEqual(
                ci_watch._base({"repo": "o/r"}, st, {"base": "other"}, {}),
                ([], "the base other"),
            )


if __name__ == "__main__":
    unittest.main()
