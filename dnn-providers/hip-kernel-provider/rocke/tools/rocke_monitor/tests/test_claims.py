# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/claims.py: a claim of an absence, a dismissal, a tool's verdict or a refusal called a defect has a run in
its row (L-003, a flag); a follow-up under a green header is not on lines the PR changes (L-595, a flag); a FIXED or
dismissed status with no run is a lead (L-111). The post gate's claims premise (premises.claims_premise) and the draft
lint's flags and leads. Made-up reviews, diffs and repositories."""

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import tree_repo  # noqa: E402
from rkmon_lib import claims, item_rows, post, premises  # noqa: E402

SHA, DEV = "a" * 40, "d" * 40


def review(light: str = "🟡", prior=(), findings=()) -> str:
    """A made-up review: its header with LIGHT, a table of prior items (item, status) and a findings table (label,
    light, where, finding)."""
    text = f"## PR #7 — a change (dev-a) — {light} Follow-up: words\n\n"
    if prior:
        text += "| Prior item | Status |\n|---|---|\n" + "".join(
            f"| {a} | {b} |\n" for a, b in prior
        )
        text += "| Bots / CI | 🟢 green<br>• 9 ✓ |\n\n"
    if findings:
        text += "| # | Sev | file:line | Finding |\n|---|---|---|---|\n"
        text += "".join(f"| {a} | {b} | {c} | {d} |\n" for a, b, c, d in findings)
    return text


def rules(text: str, previous: str = "", changed=None) -> list[tuple[str, str]]:
    return claims.unbacked(text, previous, changed)


def only(rule: str, text: str, previous: str = "", changed=None) -> list[str]:
    return [what for r, what in rules(text, previous, changed) if r == rule]


class TestRows(unittest.TestCase):
    def test_prior_rows_findings_and_their_points(self):
        text = review(
            prior=[
                (
                    "reviewer-b (11-02) ×1: a race",
                    "🟢 FIXED `abc1234`<br>• lock added (read)<br>• thread resolved",
                )
            ],
            findings=[
                (
                    "N1",
                    "🟠",
                    "`src/a.py:12`",
                    "**A leak**<br>• impact: grows<br>• fix: close it",
                )
            ],
        )
        got = claims.rows(text)
        self.assertEqual(
            [(r.kind, r.item, r.status, r.points, r.where) for r in got],
            [
                (
                    "prior",
                    "reviewer-b (11-02) ×1: a race",
                    "🟢 FIXED `abc1234`",
                    ["lock added (read)", "thread resolved"],
                    "",
                ),
                (
                    "finding",
                    "N1",
                    "**A leak**",
                    ["impact: grows", "fix: close it"],
                    "`src/a.py:12`",
                ),
            ],
        )

    def test_closing_word(self):
        self.assertEqual(claims.closing_word("🟢 FIXED `abc1234`"), "FIXED")
        self.assertEqual(claims.closing_word("🟢 Not an issue"), "NOT AN ISSUE")
        self.assertEqual(claims.closing_word("🟠 FIXED in part"), "")
        self.assertEqual(claims.closing_word("🟡 OPEN, mostly fixed"), "")
        self.assertEqual(claims.closing_word("🟢 body has no issue ID"), "")


class TestRan(unittest.TestCase):
    def test_runs(self):
        for text in (
            "a probe passes (ran)",
            "(ran: saved probe)",
            "(read: CI logs)",
            "9 ✓",
            "cases pass in both shards",
            "the first full run green",
            "6 of 36 ran on the lane",
            "2 surviving mutants",
            "the `>=` mutation now fails",
            "pre-commit and the build ran, none failed",
            "(author-reported)",
        ):
            self.assertTrue(claims.ran(text), text)

    def test_no_runs(self):
        for text in (
            "read the code (read)",
            "(no run yet)",
            "CI never ran it",
            "the lane did not pass in CI",
        ):
            self.assertFalse(claims.ran(text), text)


class TestClaimRule(unittest.TestCase):
    def test_each_kind_of_claim_needs_a_run_in_its_row(self):
        for finding, kind in (
            ("**The parser has no test**", 'an absence ("no test")'),
            ("**`walk` runs in no CI lane**", 'an absence ("in no CI lane")'),
            (
                "**Nobody calls the row packer any more**",
                'an absence ("Nobody calls")',
            ),
            ("**The new guard lacks a test**", 'an absence ("lacks a test")'),
            (
                "**`pack_rows` is no longer called**",
                'an absence ("no longer called")',
            ),
            ("**The fallback is unreachable**", 'a dismissal ("unreachable")'),
            ("**The tile is OVER its budget**", 'a tool verdict ("OVER")'),
            (
                "**The fp8 refusal is a bug**",
                'a refusal called a defect ("refusal", "bug")',
            ),
        ):
            text = review(findings=[("N1", "🟠", "`src/a.py:3`", finding)])
            self.assertEqual(
                only("claim", text),
                [f'N1 "{finding.strip("*")}": {kind} with no run in the row'],
            )
            ran = text.replace(finding, finding + "<br>• a mutant of it survives (ran)")
            self.assertEqual(only("claim", ran), [], ran)

    def test_a_run_anywhere_in_the_row_backs_a_finding_fix_points_too(self):
        text = review(
            findings=[
                (
                    "F1",
                    "🟡",
                    "`src/a.py:3`",
                    "**No test pins the guard**<br>• gain: x<br>• fix: add one; its mutant lives (ran)",
                )
            ]
        )
        self.assertEqual(only("claim", text), [])

    def test_names_quotes_and_advice_are_not_claims(self):
        text = review(
            findings=[
                ("N1", "🟡", "`src/a.py:3`", "**`no_test_helper` keeps its name**"),
                ("N2", "🟡", "`src/a.py:4`", '**The comment says "never fires"**'),
                (
                    "N3",
                    "🟡",
                    "`src/a.py:5`",
                    "**A slow loop**<br>• fix: add a test, as no test covers it",
                ),
            ]
        )
        self.assertEqual(only("claim", text), [])

    def test_a_status_point_needs_its_own_run(self):
        row = (
            "reviewer-b (11-02) ×1: a race",
            "🟢 FIXED `abc1234`<br>• lock added (ran)<br>• the old path never fires (read)",
        )
        self.assertEqual(
            only("claim", review(prior=[row])),
            [
                'prior row "reviewer-b (11-02) ×1: a race", point "the old path never fires (read)": a dismissal '
                '("never fires") with no run'
            ],
        )

    def test_points_that_are_no_claim_of_ours(self):
        for point in (
            "no test pins it: F5",
            "untested, N6",
            "N2 left: its refusal has no test",
            "misses N1: the guard runs in no CI lane",
            "the new tests never ran in CI (N2); the suite is one-target only",
            "no caller left (author-reported)",
            "as the author says, no caller is left",
            "body has no issue ID (read)",
            "no fp64 test edits remain (read)",
            "no coverage lost (read)",
            "fix: no test yet; add one",
        ):
            text = review(
                prior=[("reviewer-b (11-02) ×1: a race", f"🟠 OPEN<br>• {point}")]
            )
            self.assertEqual(only("claim", text), [], point)

    def test_reported_reviews_handed_items_and_our_own_words(self):
        reported = review(
            prior=[("reviewer-b (11-03)", "🟢 APPROVED<br>• no test needed (read)")]
        )
        handed = review(
            prior=[
                (
                    "reviewer-b (11-02) ×1: a race",
                    "🟠 OPEN, row N3<br>• no test yet (read)",
                )
            ]
        )
        verdict = review(
            prior=[
                (
                    "reviewer-b re-review (11-03) ×1: a check",
                    "🟢 FIXED `abc1234`<br>• PASS on six (read)",
                )
            ]
        )
        for text in (reported, handed, verdict):
            self.assertEqual(only("claim", text), [], text)
        row = ("reviewer-b (11-02) ×1: a race", "🟠 OPEN<br>• no test yet (read)")
        self.assertEqual(len(only("claim", review(prior=[row]))), 1)
        self.assertEqual(
            only("claim", review(prior=[row]), previous=review(prior=[row])), []
        )


class TestClosingRule(unittest.TestCase):
    ITEM = "reviewer-b (11-02) ×1: a race"

    def closing(self, status: str, item: str = ITEM, previous: str = "") -> list[str]:
        return only("closing", review(prior=[(item, status)]), previous)

    def test_a_fixed_or_dismissed_status_with_no_run_is_a_lead(self):
        self.assertEqual(
            self.closing("🟢 FIXED `abc1234`<br>• lock added (read)"),
            [
                'prior row "reviewer-b (11-02) ×1: a race": FIXED with no run (no point marked (ran) shows the fix or '
                "the dismissal)"
            ],
        )
        self.assertEqual(
            len(self.closing("🟢 Not an issue<br>• both readers agree (read)")), 1
        )
        self.assertEqual(len(self.closing("🟢 FIXED<br>• thread resolved")), 1)
        self.assertEqual(
            self.closing("🟢 FIXED `abc1234`<br>• its test passes (ran)"), []
        )
        self.assertEqual(self.closing("🟠 OPEN<br>• lock not added (read)"), [])

    def test_what_reading_settles(self):
        for item, status in (
            (
                "reviewer-b (11-02) ×1: docstring out of date",
                "🟢 FIXED<br>• it names the lock (read)",
            ),
            (
                "reviewer-b (11-02) ×1: two copies of the parser",
                "🟢 FIXED<br>• one left (read)",
            ),
            (
                "reviewer-b (11-02) ×1: rebase onto the base branch",
                "🟢 DONE<br>• at its tip (read)",
            ),
            (
                self.ITEM,
                "🟢 FIXED<br>• the README documents it (read)<br>• thread resolved",
            ),
            (self.ITEM, "🟢 FIXED<br>• the racy helper is deleted (read)"),
            (self.ITEM, "🟢 FIXED<br>• reviewer-b agreed (read)"),
            (self.ITEM, "🟢 FIXED<br>• see N4"),
            (self.ITEM, "🟢 FIXED, unchanged since our last round (read)"),
        ):
            self.assertEqual(self.closing(status, item), [], (item, status))

    def test_a_row_our_last_review_closed_alike_is_carried(self):
        status = "🟢 FIXED `abc1234`<br>• lock added (read)"
        self.assertEqual(
            self.closing(status, previous=review(prior=[(self.ITEM, status)])), []
        )
        opened = review(prior=[(self.ITEM, "🟠 OPEN<br>• no lock (read)")])
        self.assertEqual(len(self.closing(status, previous=opened)), 1)


class TestFollowUpRule(unittest.TestCase):
    PATCH = (
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n"
        "@@ -10,3 +10,4 @@ def f():\n x = 1\n-y = 2\n+y = 3\n+z = 4\n w = 5\n"
    )

    def test_changed_lines_with_and_without_context(self):
        self.assertEqual(claims.changed_lines(self.PATCH), {"src/a.py": {11, 12}})
        u0 = "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n@@ -3 +3,2 @@\n-a\n+b\n+c\n@@ -9,0 +11 @@\n+d\n"
        self.assertEqual(claims.changed_lines(u0), {"b.py": {3, 4, 11}})

    def test_a_follow_up_on_a_changed_line_under_green_is_a_flag(self):
        changed = claims.changed_lines(self.PATCH)
        row = (
            "F1",
            "🟡",
            "`src/a.py:12`",
            "**`z` has no name of its own**<br>• gain: x",
        )
        self.assertEqual(
            only("follow-up", review("🟢", findings=[row]), changed=changed),
            [
                'F1 "`z` has no name of its own": a follow-up on `src/a.py:12`, a line the PR changes, under a 🟢 '
                "header (an item the PR brings is its own finding)"
            ],
        )
        for light, where, title in (
            ("🟡", "`src/a.py:12`", "**a name**"),  # not green
            ("🟢", "`src/a.py:13`", "**a name**"),  # a line the PR does not change
            (
                "🟢",
                "`src/a.py:12`",
                "**The helper repeats the base's parser**",
            ),  # a pattern the PR continues
            (
                "🟢",
                "`src/a.py:12`",
                "**Land order with the other PR**",
            ),  # the PR's process
        ):
            text = review(light, findings=[("F1", "🟡", where, title)])
            self.assertEqual(
                only("follow-up", text, changed=changed), [], (light, where, title)
            )
        self.assertEqual(
            only(
                "follow-up",
                review("🟢", findings=[("N1", "🟡", "`src/a.py:12`", "**x**")]),
                changed=changed,
            ),
            [],
        )
        ranged = review(
            "🟢", findings=[("F2", "🟡", "`a.py:5-11`", "**x**")]
        )  # a range and a path's end
        self.assertIn("`a.py:11`", only("follow-up", ranged, changed=changed)[0])
        self.assertEqual(only("follow-up", ranged, changed=None), [])


class TestCheck(unittest.TestCase):
    CHANGED = {"src/a.py": {12}}
    FOLLOW_UP = ("F1", "🟡", "`src/a.py:12`", "**a name**")
    CLOSING = (
        "reviewer-b (11-02) ×1: a race",
        "🟢 FIXED `abc1234`<br>• lock added (read)",
    )

    def test_a_post_with_no_flag_passes_quietly_its_leads_are_the_lint_s(self):
        self.assertEqual(
            claims.check(review(prior=[self.CLOSING]), "", self.CHANGED), []
        )
        self.assertEqual(claims.check(review("🟢"), "", None), [])
        self.assertEqual(
            claims.check(review("🟢", findings=[self.FOLLOW_UP]), "", None),
            [
                "== claims (rkmon_lib/claims.py): no flags; follow-ups not checked (no diff of the PR)"
            ],
        )
        self.assertTrue(
            claims.green_follow_ups(review("🟢", findings=[self.FOLLOW_UP]))
        )
        self.assertFalse(
            claims.green_follow_ups(review("🟡", findings=[self.FOLLOW_UP]))
        )
        self.assertFalse(
            claims.green_follow_ups(
                review("🟢", findings=[("N1", "🟡", "`src/a.py:12`", "**x**")])
            )
        )

    def test_flags_stop_the_post_and_notes_keep_a_follow_up(self):
        no_test = ("N1", "🟡", "`src/b.py:3`", "**`b` has no test**")
        text = review("🟢", findings=[self.FOLLOW_UP, no_test])
        with self.assertRaises(claims.ClaimsStop) as stop:
            claims.check(text, "", self.CHANGED)
        lines = list(stop.exception.args)
        self.assertEqual(lines[0], "== claims (rkmon_lib/claims.py): 2 flag(s)")
        self.assertTrue(
            lines[1].startswith("   F1 ") and lines[2].startswith("   N1 "), lines
        )
        self.assertEqual(
            lines[-1],
            "premise: 2 of the above: back each claim with a run in its row (a point marked (ran), a CI result), say "
            "whose it is (author-reported) or drop it (L-003); make each follow-up on the PR's lines an N row, with "
            "the header below 🟢, or keep it with a `followup: F<k> WHY` line in the notes (L-595): stop",
        )
        notes = "- followup: F1 the base has the same name\n"
        with self.assertRaises(claims.ClaimsStop) as stop:
            claims.check(text, "", self.CHANGED, notes)
        lines = list(stop.exception.args)
        self.assertEqual(
            (lines[0], len(lines), lines[-1].endswith("drop it (L-003): stop")),
            (
                "== claims (rkmon_lib/claims.py): 1 flag(s); the notes keep F1 as a follow-up on the PR's lines",
                3,
                True,
            ),
        )
        self.assertEqual(
            claims.check(
                review("🟢", findings=[self.FOLLOW_UP]), "", self.CHANGED, notes
            ),
            [
                "== claims (rkmon_lib/claims.py): no flags; the notes keep F1 as a follow-up on the PR's lines"
            ],
        )
        self.assertEqual(
            claims.noted(notes + "followup: F2\nfollowup: f3 why\n"), {"F1", "F3"}
        )


class TestChangedAt(unittest.TestCase):
    def test_the_lines_the_pr_changes_since_its_merge_base(self):
        with tempfile.TemporaryDirectory() as d:
            repo = tree_repo.Repo(
                d,
                {"src/a.py": "1\n2\n3\n", "b.py": "b\n"},
                {"src/a.py": "1\ntwo\n3\n4\n"},
                base_later={"b.py": "later\n"},
            )
            self.assertEqual(
                claims.changed_at(d, "develop", repo.head), {"src/a.py": {2, 4}}
            )
            self.assertIsNone(claims.changed_at(d, "no-such-branch", repo.head))


class TestLint(unittest.TestCase):
    def test_a_staged_draft_gives_flags_and_leads(self):
        with tempfile.TemporaryDirectory() as d:
            ws = pathlib.Path(d)
            self.assertEqual(claims.lint(ws), ([], []))
            (ws / "pr").mkdir()
            said = "🟠 OPEN<br>• no test yet (read)"
            (ws / "pr" / "ours.md").write_text(
                "# Our last review\n- Posted: 2026-11-01T08:00:00Z\n\n## Review\n"
                + review(prior=[("reviewer-c (10-30) ×1: a gap", said)]),
                encoding="utf-8",
            )
            (ws / "pr" / "diff.patch").write_text(
                TestFollowUpRule.PATCH, encoding="utf-8"
            )
            draft = review(
                "🟢",
                prior=[TestCheck.CLOSING, ("reviewer-c (10-30) ×1: a gap", said)],
                findings=[
                    ("F1", "🟡", "`src/a.py:12`", "**a name**"),
                    ("N1", "🟡", "`src/b.py:3`", "**`b` has no test**"),
                ],
            )
            (ws / "review_agent.md").write_text(draft, encoding="utf-8")
            flags, leads = claims.lint(ws)
            self.assertEqual(
                [(a, b.split(" ")[0]) for a, b in flags],
                [("L-595", "F1"), ("L-003", "N1")],
            )
            self.assertEqual([(a, b[:10]) for a, b in leads], [("L-111", "prior row ")])
            self.assertEqual(
                item_rows.staged_ours((ws / "pr" / "ours.md").read_text())[1],
                "2026-11-01T08:00:00Z",
            )


class Store:
    def load(self):
        return {"prs": {"7": {"ours": {"head": "c" * 40}}}}


class TestPremise(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.notes = pathlib.Path(tmp.name) / "notes.md"
        self.notes.write_text("nothing\n", encoding="utf-8")
        self.cfg = {
            "repo": "o/r",
            "paths": {"working_dir": tmp.name, "repo": f"{tmp.name}/repo"},
        }
        self.seen = []
        quiet = [
            (premises, name, lambda *a: [])
            for name in (
                "fix_lines",
                "abi_premise",
                "items_premise",
                "ci_premise",
                "clash_line",
            )
        ]
        for target, name, fake in (
            (
                post,
                "our_last_review",
                lambda cfg, n, ours: self.seen.append(("ours", n, ours)) or ("", ""),
            ),
            (
                claims,
                "changed_at",
                lambda repo, base, head: self.seen.append(("diff", base, head))
                or {"src/a.py": {12}},
            ),
            *quiet,
        ):
            p = mock.patch.object(target, name, fake)
            p.start()
            self.addCleanup(p.stop)

    def gate(self, text: str, store=Store()):
        ready = {"text": text, "sha": SHA, "dev": DEV}
        with mock.patch.object(
            premises, "_premises", return_value={}
        ), mock.patch.object(premises, "_post_checks", return_value=ready):
            return premises.check(self.cfg, store, 7, {"NOTES": str(self.notes)})

    def test_the_gate_runs_the_claims_premise(self):
        text = review("🟢", findings=[TestCheck.FOLLOW_UP])
        lines, got = self.gate(text)
        self.assertIsNone(got)
        self.assertTrue(
            lines[-1].startswith("premise: 1 of the above")
            and lines[-1].endswith(": stop"),
            lines,
        )
        self.assertIn(("ours", 7, {"head": "c" * 40}), self.seen)
        self.assertIn(("diff", DEV, SHA), self.seen)
        self.notes.write_text(
            "followup: F1 the base has the same name\n", encoding="utf-8"
        )
        lines, got = self.gate(text)
        self.assertIsNotNone(got)
        self.assertEqual(
            lines,
            [
                "== claims (rkmon_lib/claims.py): no flags; the notes keep F1 as a follow-up on the PR's lines"
            ],
        )

    def test_the_diff_is_read_only_for_a_green_post_with_follow_ups(self):
        lines, got = self.gate(review("🟡", findings=[TestCheck.FOLLOW_UP]))
        self.assertEqual((lines, got is not None), ([], True))
        self.assertIn(("ours", 7, {"head": "c" * 40}), self.seen)
        self.assertNotIn(("diff", DEV, SHA), self.seen)

    def test_nothing_without_a_store(self):
        self.assertEqual(
            premises.claims_premise(
                self.cfg, None, 7, {}, {"text": "x", "sha": SHA, "dev": DEV}
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
