# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The items premise (rkmon_lib/item_rows.py): each item another reviewer raised, and each row and finding our last
review left open, has a row with a status in our table of prior items. The post gate stops a post that leaves one out;
the draft lint flags a draft that does. Reviewers, files and times are made up."""

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from rkmon_lib import (
    config,
    followups,
    item_rows as ir,
    mirror,
    plan,
    post,
)  # noqa: E402
from rkmon_lib.store import Store, empty_state  # noqa: E402

TK = "TK" + "EY"  # a fake ticket key, built at run time
COPILOT = "copilot-pull-request-reviewer"  # Copilot's login in GitHub's threads
T1, T2, T3 = "2026-11-02T10:00:00Z", "2026-11-03T10:00:00Z", "2026-11-04T10:00:00Z"


def thread(who, at, where, resolved=False, text="Please look at this.", bot=False):
    return {
        "who": who,
        "bot": bot,
        "at": at,
        "resolved": resolved,
        "where": where,
        "text": text,
    }


def review(who, at, body="", state="COMMENTED", bot=False):
    return {
        "who": who,
        "bot": bot,
        "kind": "review",
        "state": state,
        "at": at,
        "body": body,
    }


def comment(who, at, body, bot=False):
    return {
        "who": who,
        "bot": bot,
        "kind": "comment",
        "state": "",
        "at": at,
        "body": body,
    }


def feedback(threads=(), posts=(), owners=("dev",), me="me"):
    return {
        "owners": set(owners),
        "me": me,
        "threads": list(threads),
        "posts": list(posts),
    }


def table(*rows):
    """A post whose table of prior items has ROWS: (first cell, status) each."""
    lines = [f"| {a} | {b} |\n" for a, b in rows]
    return "## PR #7\n\n| Prior item | Status |\n|---|---|\n" + "".join(lines) + "\n"


def seg(body, names=("alice", "bob")):
    """The one segment of BODY's table (a test helper)."""
    (only,) = ir.rows(body, set(names))
    return only


class TestNumbered(unittest.TestCase):
    def test_a_numbered_list_gives_its_findings(self):
        text = "Looks fine.\n\n1. The loop skips the last item.\n2. `size()` is read twice.\n3. No test.\n"
        self.assertEqual(
            ir.numbered(text),
            [
                "1. The loop skips the last item.",
                "2. size() is read twice.",
                "3. No test.",
            ],
        )

    def test_one_numbered_line_is_no_list(self):
        self.assertEqual(ir.numbered("1. Only this.\n\nThanks."), [])

    def test_labelled_findings_come_before_list_items(self):
        text = "Finding 1 — a race\n1. step one\n2. step two\n3. step three\nFinding 2 — a leak\n"
        self.assertEqual(
            ir.numbered(text), ["Finding 1 — a race", "Finding 2 — a leak"]
        )

    def test_code_blocks_quotes_and_sub_lists_are_not_findings(self):
        text = (
            "> 1. quoted\n> 2. quoted\n```\n1. code\n2. code\n```\n"
            "1. real one\n   1. its own point\n   2. its other point\n2. real two\n"
        )
        self.assertEqual(ir.numbered(text), ["1. real one", "2. real two"])

    def test_a_summary_that_numbers_them_again_counts_once(self):
        text = (
            "1. `load()` leaks the file\n2. `save()` races\n\n## Summary\n"
            "1. `load()` leaks\n2. `save()` races\n3. docs are stale\n"
        )
        self.assertEqual(
            ir.numbered(text),
            ["1. load() leaks", "2. save() races", "3. docs are stale"],
        )


class TestRelayed(unittest.TestCase):
    def setUp(self):
        self.fb = feedback(
            threads=[thread("alice", T1, "src/a.py:3")],
            posts=[review("bob", T1, "1. one\n2. two\n3. three\n")],
        )

    def relayed(self, body):
        return ir.relayed(body, T2, self.fb)

    def test_an_owners_list_from_a_review_off_the_pr_is_relayed(self):
        self.assertTrue(
            self.relayed(
                "From the design review:\n1. Split the loader.\n2. Add a test.\n"
            )
        )

    def test_an_answer_to_a_review_on_the_pr_is_not(self):
        for body in (
            "Re alice's review:\n1. done\n2. done\n",  # names its reviewer
            "Re the review (#pullrequestreview-12):\n1. done\n2. done\n",  # links it
            "The 2026-11-02 review:\n1. done\n2. done\n",  # gives its day
            "Our review's N1:\n1. done\n2. done\n",  # cites our finding
            "On the review:\n1. fixed in abc1234\n2. fixed\n3. not needed\n",  # point by point
            "1. Split the loader.\n2. Add a test.\n",  # speaks of no review
        ):
            with self.subTest(body=body):
                self.assertFalse(self.relayed(body))


class TestItems(unittest.TestCase):
    def test_threads_of_others_each_once(self):
        fb = feedback(
            threads=[
                thread(COPILOT, "2026-11-01T09:00:00Z", "src/c.py:5", bot=True),
                thread("alice", T1, "src/a.py:3", text="The loop skips `x`."),
                thread("alice", "2026-11-02T10:05:00Z", "src/b.py:9", resolved=True),
                thread("dev", T1, "src/a.py:1"),  # the PR's owner answers for it
                thread("ci-bot[bot]", T1, "src/a.py:2", bot=True),  # a bot's
                # opened again at the same place with the same words: the same item, open while one is, as new
                thread(
                    "alice", T3, "src/a.py:3", resolved=True, text="The loop skips `x`."
                ),
            ]
        )
        got = ir.items(fb)
        self.assertEqual(
            [(x.who, x.at, x.what, x.open) for x in got],
            [
                (COPILOT, "2026-11-01T09:00:00Z", "thread `src/c.py:5`", True),
                ("alice", "2026-11-02T10:05:00Z", "thread `src/b.py:9`", False),
                ("alice", T3, "thread `src/a.py:3`", True),
            ],
        )
        self.assertEqual((got[2].keys, got[2].files), ({"a.py:3"}, {"a.py"}))

    def test_findings_change_requests_and_comments_at_code(self):
        fb = feedback(
            posts=[
                review("bob", T1, "1. `n` can be 0\n2. no test\n", "CHANGES_REQUESTED"),
                review("carol", T1, "Please split this PR.", "CHANGES_REQUESTED"),
                review(
                    "carol", T3, "", "APPROVED"
                ),  # carol's change request stands no more
                review(COPILOT, T1, "1. overview\n2. overview\n", bot=True),
                comment("ci-bot[bot]", T1, "1. a\n2. b\n", bot=True),
                comment("alice", T1, "src/a.py:12 — `n` can be 0 here."),
                comment("alice", T2, "src/a.py:12 — still 0 here."),  # the same place
                comment("alice", T2, "src/b.py:4 — a typo."),
                comment("alice", T2, "Thanks for the update."),
            ]
        )
        self.assertEqual(
            [(x.who, x.what, x.open, x.shares) for x in ir.items(fb)],
            [
                ("bob", "review finding 1: 1. n can be 0", True, False),
                ("bob", "review finding 2: 2. no test", True, False),
                ("carol", "changes requested: Please split this PR.", False, True),
                ("alice", "comment at src/a.py:12 — still 0 here.", False, False),
                ("alice", "comment at src/b.py:4 — a typo.", False, False),
            ],
        )

    def test_an_owners_list_counts_when_it_relays_a_review(self):
        fb = feedback(
            posts=[
                comment(
                    "dev",
                    T2,
                    "From the design review:\n1. Split the loader.\n2. Add a test.\n",
                ),
                comment("dev", T3, "1. Done.\n2. Done.\n"),
            ]
        )
        self.assertEqual(
            [x.what for x in ir.items(fb)],
            [
                "finding 1 relayed in a comment: 1. Split the loader.",
                "finding 2 relayed in a comment: 2. Add a test.",
            ],
        )

    def test_the_numbered_findings_keep_their_number_and_location(self):
        fb = feedback(
            posts=[
                review(
                    "bob",
                    T1,
                    "1. `src/a.py:7` reads past the end\n2. §B.4 is not met\n",
                )
            ]
        )
        first, second = ir.items(fb)
        self.assertEqual((first.keys, first.files), ({"a.py:7", "#1"}, {"a.py"}))
        self.assertEqual(second.keys, {"§B.4", "#2"})

    def test_needed_are_the_open_ones_and_those_since_our_last_review(self):
        old_open = ir.Item("alice", T1, "a", open=True)
        old_closed = ir.Item("alice", T1, "b")
        new_closed = ir.Item("alice", T3, "c")
        found = [old_open, old_closed, new_closed]
        self.assertEqual(ir.needed(found, None), [old_open])
        self.assertEqual(ir.needed(found, T2), [old_open, new_closed])


class TestRows(unittest.TestCase):
    def test_a_grouped_row_lists_its_gists(self):
        s = seg(table(("alice (11-02) ×3: a race; a leak; a typo", "🟠 OPEN")))
        self.assertEqual(
            (s.names, s.dates, s.stated, s.listed),
            ({"alice"}, (("11-02", "11-02"),), 3, 3),
        )

    def test_commas_split_items_but_not_a_clause(self):
        self.assertEqual(
            seg(table(("alice (11-02): a race, a leak, so a crash", "🟢"))).listed, 2
        )
        self.assertEqual(
            seg(table(("alice (11-02): a race, a leak, and a typo", "🟢"))).listed, 3
        )

    def test_a_count_lists_only_what_it_gives(self):
        s = seg(table(("alice (11-02): 5 threads", "🟠 OPEN")))
        self.assertEqual((s.stated, s.listed), (5, 0))
        s = seg(table(("alice (11-02): the other open threads", "🟠 OPEN")))
        self.assertEqual((s.stated, s.listed), (0, 0))

    def test_a_row_with_no_count_lists_one_item_a_day(self):
        s = seg(table(("alice (11-02 and again 11-04)", "🟠 OPEN")))
        self.assertEqual((s.stated, s.listed), (None, 2))

    def test_a_reviewer_named_inside_a_gist_starts_no_segment(self):
        s = seg(
            table(("alice (11-04) ×4: a race; a leak; a typo; Copilot threads", "🟢"))
        )
        self.assertEqual((s.names, s.listed), ({"alice"}, 4))
        a, c = ir.rows(
            table(("alice (11-02): a race; Copilot (11-03) ×2: a leak; a typo", "🟢")),
            {"alice"},
        )
        self.assertEqual(
            [(a.names, a.listed), (c.names, c.dates, c.listed)],
            [({"alice"}, 1), ({"copilot"}, (("11-03", "11-03"),), 2)],
        )
        # our own part of a row adds nothing to the segment before it
        self.assertEqual(seg(table(("alice (11-02): a race; our N1", "🟢"))).listed, 1)

    def test_labels_count_the_items_they_name(self):
        for cell, listed in (
            ("alice (11-03) #2, #5, #6–#8: a, b", 5),
            ("alice (11-03) items 1–3: a", 3),
            ("alice (11-03) §B.4, §C.1: a", 2),
            ("alice (11-03) F-01–F-04: a", 4),
            ("alice (11-03): `a.py:3`, `:9`, `b.py:4` a", 3),
        ):
            with self.subTest(cell=cell):
                self.assertEqual(seg(table((cell, "🟢"))).listed, listed)

    def test_a_joint_row_names_each_reviewer(self):
        s = seg(
            table(("Copilot (11-03), alice (11-04) enroll the test in CI", "🟢 FIXED"))
        )
        self.assertEqual(
            (s.names, s.dates, s.listed),
            ({"copilot", "alice"}, (("11-03", "11-03"), ("11-04", "11-04")), 2),
        )

    def test_dates(self):
        self.assertEqual(ir.dates("(10-06 → 10-15)"), (("10-06", "10-15"),))
        self.assertEqual(ir.dates("on 2026-11-18"), (("11-18", "11-18"),))
        self.assertEqual(
            ir.dates("(11-06 and 11-14)"), (("11-06", "11-06"), ("11-14", "11-14"))
        )
        self.assertEqual(ir.dates("13-45 is no date"), ())

    def test_the_first_table_of_prior_items(self):
        body = (
            table(("alice (11-02): a", "🟠 OPEN"))
            + "| # | Sev |\n|---|---|\n| N1 | 🟠 |\n"
        )
        self.assertEqual(ir.table(body), [("alice (11-02): a", "🟠 OPEN")])
        self.assertEqual(ir.table("no table"), [])


class TestClosedAndOurLabels(unittest.TestCase):
    def test_closed(self):
        for status, want in (
            ("🟢 FIXED `abc1234`", True),
            ("⚪ retracted", True),
            ("🔴 OPEN", False),
            ("🟠 Partly fixed", False),
            ("🟡 DEFERRED to a follow-up", True),
            ("🟡 OPEN, minor", False),
            ("FIXED `abc1234`", True),
            ("FIXED; OPEN for the docs", False),
            (f"tracked as {TK}-12", True),
            ("still there", False),
        ):
            with self.subTest(status=status):
                self.assertEqual(ir.closed(status), want)

    def test_open_labels(self):
        previous = "\n".join(
            [
                "| Prior item | Status |",
                "|---|---|",
                "| Ours (11-01) N3: a race | 🟢 FIXED `abc1234` |",
                "| Ours (11-01) N4: a leak | 🟠 OPEN → N1 |",
                "| Follow-ups | 🟢 2 listed<br>• F1 FIXED `abc1234`; F2 agreed |",
                "",
                "| # | Sev | file:line | Finding |",
                "|---|---|---|---|",
                "| N1 | 🟠 | `src/a.py:3` | **a leak, again** |",
                "| N2 | 🟡 | `src/b.py:4` | **a typo** |",
            ]
        )
        self.assertEqual(
            ir.open_labels(previous),
            [
                ("F2", {"F2"}, set()),
                ("N1", {"N1"}, {"Ours (11-01) N4: a leak"}),
                ("N2", {"N2"}, set()),
                ("N4", {"N4", "N1"}, set()),
            ],
        )
        self.assertEqual(ir.our_labels("Ours N1–N3, F2"), ["N1", "N2", "N3", "F2"])


class TestUnlisted(unittest.TestCase):
    """The rules: items, carry and ours."""

    def test_each_item_takes_a_row_of_its_reviewer(self):
        fb = feedback(
            threads=[
                thread("alice", T1, "src/a.py:3"),
                thread("alice", T1, "src/b.py:9"),
            ]
        )
        self.assertEqual(
            ir.unlisted(
                table(("alice (11-02) ×2: a race; a leak", "🟠")), fb, "", None
            ),
            [],
        )
        self.assertEqual(
            ir.unlisted(table(("alice (11-02): two threads", "🟠 OPEN")), fb, "", None),
            [
                "alice (11-02): 2 of 2 item(s) that need a row have none: thread `src/a.py:3` (open); thread "
                "`src/b.py:9` (open); a row that names them counts items without listing them"
            ],
        )

    def test_a_row_that_cites_an_item_takes_it_first(self):
        fb = feedback(
            threads=[
                thread("alice", T1, "src/a.py:3"),
                thread("alice", T1, "src/b.py:9"),
            ]
        )
        for cell in (
            "alice (11-02): `b.py:9` reads past the end",
            "alice (11-02): split `b.py`",
        ):
            with self.subTest(cell=cell):
                self.assertEqual(
                    ir.unlisted(table((cell, "🟠")), fb, "", None),
                    [
                        "alice (11-02): 1 of 2 item(s) that need a row have none: thread `src/a.py:3` (open)"
                    ],
                )

    def test_a_finding_s_number_ties_within_its_day(self):
        fb = feedback(posts=[comment("alice", T1, "1. a race\n2. a leak\n3. a typo\n")])
        post = table(("alice (11-02) #2, #3: a leak, a typo", "🟠 OPEN"))
        self.assertEqual(
            ir.unlisted(post, fb, "", T1[:10]),
            [
                "alice (11-02): 1 of 3 item(s) that need a row have none: comment finding 1: 1. a race"
            ],
        )

    def test_a_row_a_day_off_or_with_no_date_covers_an_item(self):
        fb = feedback(threads=[thread("alice", "2026-11-03T00:30:00Z", "src/a.py:3")])
        for cell in ("alice (11-02): a race", "alice: a race"):
            with self.subTest(cell=cell):
                self.assertEqual(ir.unlisted(table((cell, "🟠")), fb, "", None), [])
        self.assertEqual(
            len(ir.unlisted(table(("alice (11-05): a race", "🟠")), fb, "", None)), 1
        )

    def test_a_change_request_with_no_findings_shares_its_reviewers_rows(self):
        fb = feedback(
            posts=[review("bob", T1, "Please split this PR.", "CHANGES_REQUESTED")]
        )
        self.assertEqual(
            ir.unlisted(table(("bob (11-02): split the PR", "🟠")), fb, "", None), []
        )
        self.assertEqual(
            ir.unlisted(table(("alice (11-02): a race", "🟠")), fb, "", None),
            [
                "bob (11-02): 1 of 1 item(s) that need a row have none: changes requested: Please split this PR. "
                "(open)"
            ],
        )

    def test_carry_each_row_our_last_review_left_open(self):
        # bob's and carol's threads, resolved before our last review, need no row of their own; our rows for them do
        fb = feedback(
            threads=[
                thread("bob", T1[:10] + "T00:00:00Z", "src/a.py:3", resolved=True),
                thread("carol", T1[:10] + "T00:00:00Z", "src/b.py:4", resolved=True),
            ]
        )
        previous = table(
            ("bob (11-01): a race", "🟠 OPEN"), ("carol (11-01): a typo", "🟢 FIXED")
        )
        self.assertEqual(
            ir.unlisted(table(("bob (11-01): a race", "🟢 FIXED")), fb, previous, T2),
            [],
        )
        self.assertEqual(
            ir.unlisted(table(("Bots / CI", "🟢 green")), fb, previous, T2),
            [
                'our last review\'s row "bob (11-01): a race" (🟠 OPEN) has no row in the post'
            ],
        )

    def test_ours_each_finding_our_last_review_left_open(self):
        previous = (
            table(("Bots / CI", "🟢"))
            + "| # | Sev |\n|---|---|\n| N1 | 🟠 | `a.py:3` | **x** |\n"
        )
        fb = feedback()
        for post_rows in (
            [("Our 11-01 N1: x", "🟢 FIXED `abc1234`")],
            [("Ours (11-01) N1–N2: x", "🟠 OPEN")],
        ):
            with self.subTest(rows=post_rows):
                self.assertEqual(ir.unlisted(table(*post_rows), fb, previous, T2), [])
        self.assertEqual(
            ir.unlisted(table(("Bots / CI", "🟢")), fb, previous, T2),
            ["our last review left N1 open; the post does not name them"],
        )
        # the draft lint leaves our own findings to the verifier
        self.assertEqual(
            ir.unlisted(table(("Bots / CI", "🟢")), fb, previous, T2, ours=False), []
        )


class TestFeedback(unittest.TestCase):
    def test_from_github(self):
        data = {
            "author": "dev",
            "threads": [
                {
                    "isResolved": False,
                    "path": "src/a.py",
                    "line": None,
                    "originalLine": 3,
                    "comments": {
                        "nodes": [
                            {
                                "author": {"login": "dev", "__typename": "User"},
                                "createdAt": T2,
                                "body": "Fixed.",
                            },
                            {
                                "author": {"login": COPILOT, "__typename": "Bot"},
                                "createdAt": T1,
                                "body": "A race.",
                            },
                        ]
                    },
                },
                {"isResolved": True, "path": "src/b.py", "comments": {"nodes": []}},
            ],
            "reviews": [
                {
                    "login": "bob",
                    "type": "User",
                    "state": "APPROVED",
                    "at": T2,
                    "body": "",
                }
            ],
            "comments": [
                {
                    "login": "me",
                    "type": "User",
                    "at": T1,
                    "body": "Automated review by x\n\nbody",
                },
                {
                    "login": "me",
                    "type": "User",
                    "at": T2,
                    "body": "1. by hand\n2. by hand",
                },
            ],
            "commits": [{"login": "dev2"}, {"login": None}],
        }
        with mock.patch.object(
            ir.reviewer_name, "automated", lambda body: body.startswith("Automated")
        ):
            fb = ir.from_github(data, "me")
        self.assertEqual(fb["owners"], {"dev", "dev2"})
        self.assertEqual(
            fb["threads"],
            [
                {
                    "who": COPILOT,
                    "bot": True,
                    "at": T1,
                    "resolved": False,
                    "where": "src/a.py:3",
                    "text": "A race.",
                }
            ],
        )
        self.assertEqual(
            [(p["who"], p["kind"], p["state"], p["at"]) for p in fb["posts"]],
            [("bob", "review", "APPROVED", T2), ("me", "comment", "", T2)],
        )

    def test_from_files_and_staged_ours(self):
        with tempfile.TemporaryDirectory() as d:
            pr = pathlib.Path(d)
            (pr / "meta.md").write_text(
                "# PR #7\n- Author: @dev\n- Operator: @op-login\n", encoding="utf-8"
            )
            (pr / "threads.md").write_text(
                "# Inline review threads\n\n## src/a.py:3 [RESOLVED, outdated]\n### @reviewer-a (2026-11-02T10:00:00Z)\n"
                "A race.\n## Why\n### @dev (2026-11-02T11:00:00Z)\nFixed.\n\n## src/b.py:9 [OPEN]\n"
                "### @copilot (2026-11-02T10:05:00Z)\nA leak.\n\n## src/c.py:4\n### @reviewer-b (2026-11-02T10:06:00Z)\n"
                "A typo.\n",
                encoding="utf-8",
            )
            (pr / "reviews.md").write_text(
                "# Reviews\n\n## @reviewer-b CHANGES_REQUESTED at abcdef12 (2026-11-02T12:00:00Z)\n1. a\n2. b\n",
                encoding="utf-8",
            )
            (pr / "comments.md").write_text(
                "# Comments\n\n## @reviewer-c (2026-11-03T09:00:00Z)\nThanks!\n",
                encoding="utf-8",
            )
            fb = ir.from_files(pr)
        self.assertEqual((fb["owners"], fb["me"]), ({"dev"}, "op-login"))
        self.assertEqual(
            [
                (t["who"], t["at"], t["resolved"], t["where"], t["text"].strip())
                for t in fb["threads"]
            ],
            [
                # a heading in a comment's body ("## Why") starts no thread
                (
                    "reviewer-a",
                    "2026-11-02T10:00:00Z",
                    True,
                    "src/a.py:3",
                    "A race.\n## Why",
                ),
                ("copilot", "2026-11-02T10:05:00Z", False, "src/b.py:9", "A leak."),
                # a heading that gives no status is an open thread's
                ("reviewer-b", "2026-11-02T10:06:00Z", False, "src/c.py:4", "A typo."),
            ],
        )
        self.assertEqual(
            [
                (p["who"], p["kind"], p["state"], p["at"], p["body"].strip())
                for p in fb["posts"]
            ],
            [
                (
                    "reviewer-b",
                    "review",
                    "CHANGES_REQUESTED",
                    "2026-11-02T12:00:00Z",
                    "1. a\n2. b",
                ),
                ("reviewer-c", "comment", "", "2026-11-03T09:00:00Z", "Thanks!"),
            ],
        )
        ours = "# Our last review\n- Posted: 2026-11-01T08:00:00Z\n\n## Review\n| Prior item | Status |\n"
        self.assertEqual(
            ir.staged_ours(ours), ("| Prior item | Status |\n", "2026-11-01T08:00:00Z")
        )
        self.assertEqual(ir.staged_ours("# none\n"), ("", None))

    def test_read_takes_the_feedback_our_last_review_and_its_time(self):
        st = {"prs": {"7": {"ours": {"head": "a" * 40}}}}
        cfg = {"operator": {"github_login": "me"}}
        data = {
            "author": "dev",
            "threads": [],
            "reviews": [],
            "comments": [],
            "commits": [],
        }
        calls = []
        with (
            mock.patch.object(
                followups, "read", lambda c, n: calls.append(("read", n)) or data
            ),
            mock.patch.object(
                post,
                "our_last_review",
                lambda c, n, ours: calls.append(("ours", ours)) or ("body", "x"),
            ),
            mock.patch.object(plan, "last_review", lambda c, s, store, n: ([], T1)),
        ):
            fb, previous, since = ir.read(cfg, st, None, 7)
        self.assertEqual(
            (fb["owners"], fb["me"], previous, since), ({"dev"}, "me", "body", T1)
        )
        self.assertEqual(calls, [("ours", {"head": "a" * 40}), ("read", 7)])
        self.assertEqual(config.operator_login(cfg), "me")


class TestCheckAndLint(unittest.TestCase):
    """The post gate's premise and the draft lint's flags."""

    def check(self, fb, previous, since, text):
        with mock.patch.object(
            ir, "read", lambda cfg, st, store, n: (fb, previous, since)
        ):
            return ir.check({}, {}, None, 7, text)

    def test_nothing_to_carry_and_no_item_says_nothing(self):
        self.assertEqual(self.check(feedback(), "", None, table()), [])

    def test_every_item_with_a_row_passes_with_its_line(self):
        fb = feedback(threads=[thread("alice", T1, "src/a.py:3")])
        self.assertEqual(
            self.check(
                fb,
                table(("Bots / CI", "🟢")),
                T1[:10],
                table(("alice (11-02): a race", "🟠 OPEN")),
            ),
            [
                "== items (rkmon_lib/item_rows.py): 1 item(s) of others need a row, the open ones and those since our "
                "last review (2026-11-02); our last review's open rows and findings carried"
            ],
        )

    def test_an_item_with_no_row_stops_the_post(self):
        fb = feedback(threads=[thread("alice", T1, "src/a.py:3")])
        with self.assertRaises(ir.ItemsStop) as stop:
            self.check(fb, "", None, table(("Bots / CI", "🟢")))
        self.assertEqual(
            list(stop.exception.args),
            [
                "== items (rkmon_lib/item_rows.py): 1 item(s) of others need a row, the open ones (no review of ours)",
                "   alice (11-02): 1 of 1 item(s) that need a row have none: thread `src/a.py:3` (open)",
                "premise: 1 of the above have no row with a status: give each item a row of its own, or a gist of its "
                'own in a grouped row ("<login> (<MM-DD>) ×N: a; b; c"), and carry each row and finding our last '
                "review left open: stop",
            ],
        )

    def test_the_lint_reads_the_draft_and_its_staged_feedback(self):
        with tempfile.TemporaryDirectory() as d:
            ws = pathlib.Path(d)
            self.assertEqual(ir.lint(ws), [])  # no draft
            (ws / "pr").mkdir()
            (ws / "pr" / "meta.md").write_text("- Author: @dev\n", encoding="utf-8")
            (ws / "pr" / "threads.md").write_text(
                "## src/a.py:3 [OPEN]\n### @reviewer-a (2026-11-02T10:00:00Z)\nA race.\n\n"
                "## src/b.py:1 [RESOLVED]\n### @reviewer-b (2026-10-31T10:00:00Z)\nA leak.\n",
                encoding="utf-8",
            )
            (ws / "pr" / "ours.md").write_text(
                "- Posted: 2026-11-01T08:00:00Z\n\n## Review\n"
                + table(("reviewer-b (11-01): a leak", "🟠 OPEN")),
                encoding="utf-8",
            )
            (ws / "review_agent.md").write_text(
                table(("Bots / CI", "🟢")), encoding="utf-8"
            )
            self.assertEqual(
                ir.lint(ws),
                [
                    (
                        "L-017",
                        "reviewer-a (11-02): 1 of 1 item(s) that need a row have none: thread `src/a.py:3` (open)",
                    ),
                    (
                        "L-017",
                        'our last review\'s row "reviewer-b (11-01): a leak" (🟠 OPEN) has no row in the post',
                    ),
                ],
            )


class TestLastReview(unittest.TestCase):
    """plan.last_review: one rule for `rk facts` and the items premise."""

    def test_the_ledger_s_posts_and_when_our_last_review_was_made(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d) / "state")
            st = empty_state()
            st["prs"]["7"] = {"ours": {"head": "a" * 40, "at": T1}}
            row = {
                "ts": T2,
                "kind": "post",
                "pr": 7,
                "head": "a" * 40,
                "ref": "u",
                "note": "followup",
            }
            store.append_jsonl("actions.jsonl", [row])
            self.assertEqual(plan.last_review({}, st, store, 7), ([row], T2))
            self.assertEqual(plan.last_review({}, st, store, 8), ([], None))
            # in a mirror, the live monitor's ledger, whose last post dates our last review
            live = [{"ts": T1, "kind": "post"}, {"ts": T3, "kind": "notice"}]
            with mock.patch.object(mirror, "live_posts", lambda cfg, st, n: live):
                self.assertEqual(plan.last_review({}, st, store, 7), (live, T1))


if __name__ == "__main__":
    unittest.main()
