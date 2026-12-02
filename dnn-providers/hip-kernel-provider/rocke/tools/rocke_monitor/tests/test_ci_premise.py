# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""premises.ci_premise, the post gate's CI premise: no green header or Bots / CI row while the CI at the head leaves the
PR uncovered (rkmon_lib/ci_scope.py, on the checks' facts for the head), and no header above red while a test job of
the watched folder fails at the head and known_infra.explain finds no known infrastructure in it. Made-up check runs,
facts and posts; GitHub is faked."""

import contextlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from rkmon_lib import ci_scope, gh, gitops, known_infra, premises  # noqa: E402

SHA, DEV = "a" * 40, "d" * 40
T94 = "Linux / Test gfx94X / Test kit (gfx94X)"
T950 = "Linux / Test gfx950 / Test kit (gfx950)"
BUILD = "Linux / Build gfx94X"


def run(
    name: str, job_id: int, conclusion: str = "success", status: str = "completed"
) -> dict:
    done = status == "completed"
    return {
        "name": name,
        "status": status,
        "conclusion": conclusion if done else "-",
        "started": "2026-01-05T10:00:00Z",
        "completed": "2026-01-05T11:00:00Z" if done else "",
        "url": f"https://github.com/ROCm/r/actions/runs/1/job/{job_id}",
    }


def post(header: str, row: str) -> str:
    return (
        f"## PR #7 — t (dev) — {header} Follow-up: fixes hold\n\n| Prior item | Status |\n|---|---|\n"
        f"| Bots / CI | {row} ran<br>• 9 ✓ |\n"
    )


class TestCiPremise(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = {
            "repo": "o/r",
            "rocke_path": "prov/kit",
            "develop_rocke_job_pattern": "kit",
            "paths": {"working_dir": tmp.name, "repo": f"{tmp.name}/repo"},
        }
        self.logs = {
            3: "Start 1: other_test\n",
            6: "Start 1: kit_unit\n",
        }  # job 6 runs the watched folder's entry
        p = mock.patch.object(gh, "raw", self.raw)
        p.start()
        self.addCleanup(p.stop)

    def raw(self, path: str) -> str:
        job = int(path.split("/jobs/")[1].split("/")[0])
        if job not in self.logs:
            raise gh.GhError("HTTP 404")
        return self.logs[job]

    def facts(self, **changes) -> None:
        """The checks' facts for the head: a PR that changes its project, whose watched folder registers kit_unit."""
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

    def premise(
        self,
        header: str,
        row: str,
        *runs: dict,
        base: str = "develop",
        notes: str = "",
        rows: str = "",
    ) -> list[str]:
        self.ready = {
            "sha": SHA,
            "dev": DEV,
            "base": base,
            "text": post(header, row) + rows,
            "last": {r["name"]: r for r in runs},
        }
        return premises.ci_premise(self.cfg, None, 7, self.ready, notes)

    def stop(self, *a, **kw) -> list[str]:
        with self.assertRaises(premises.Stop) as cm:
            self.premise(*a, **kw)
        return list(cm.exception.args)

    def test_no_green_light_while_the_ci_at_the_head_does_not_cover_the_pr(self):
        self.facts()
        for header, row in (("🟢", "🟡"), ("🟡", "🟢")):
            with self.subTest(header=header, row=row):
                lines = self.stop(header, row, run(T94, 3))
                self.assertIn(
                    "ran none of the watched folder's 1 CTest entries", lines[0]
                )
                self.assertEqual(
                    lines[-1],
                    "premise: the CI at the head does not cover the PR (above): the header and the Bots / CI row stay "
                    "below 🟢 while it stands: stop",
                )
        self.assertEqual(
            self.premise("🟡", "🟡", run(T94, 3)), ["ci scope: 1 coverage item: BASE"]
        )
        self.assertEqual(
            self.premise("🟢", "🟢", run(T94, 6)), ["ci scope: 0 coverage items"]
        )

    def test_an_arch_item_is_a_lead_and_holds_no_light(self):
        self.facts(reach={"gfx950": [["prov/shared/a.hpp", "prov/gfx950/b.cpp"]]})
        self.assertEqual(
            self.premise("🟢", "🟢", run(T94, 6), run(T950, 4, "skipped")),
            ["ci scope: 0 coverage items"],
        )

    def test_coverage_is_not_checked_while_ci_runs_or_without_the_checks_facts(self):
        self.assertEqual(
            self.premise("🟢", "🟢", run(T94, 3)),
            [
                "ci scope: the checks wrote no CI scope facts for this head: coverage not checked"
            ],
        )
        self.facts(head="b" * 40)  # another head's
        self.assertEqual(
            self.premise("🟢", "🟢", run(T94, 3)),
            [
                "ci scope: the checks wrote no CI scope facts for this head: coverage not checked"
            ],
        )
        self.facts()
        self.assertEqual(
            self.premise("🟢", "🟢", run(T94, 3), run(BUILD, 5, status="in_progress")),
            [
                "ci scope: the CI jobs it reads at the head still run (1): coverage not checked (the tick checks "
                "a green review once they have finished)"
            ],
        )
        self.facts(in_scope=False)
        self.assertEqual(
            self.premise("🟢", "🟢", run(T94, 3)),
            ["ci scope: the PR changes nothing in the watched folder's project"],
        )
        self.assertEqual(
            premises.ci_premise(
                self.cfg, None, 7, {"sha": SHA, "text": post("🟢", "🟢"), "last": None}
            ),
            [],
        )

    def failing(
        self,
        why: dict | None,
        header: str = "🟡",
        base: str = "develop",
        git=None,
        notes: str = "",
        rows: str = "",
    ):
        """The premise with T94 failing at the head (its log runs the watched folder's entry), explain answering WHY:
        its result or Stop, and explain's mock."""
        self.facts()
        with mock.patch.object(
            premises.gitops,
            "git",
            git or mock.Mock(return_value=f"{DEV}\n{'c' * 40}\n"),
        ) as g, mock.patch.object(known_infra, "explain", return_value=why) as explain:
            try:
                out = self.premise(
                    header,
                    "🟡",
                    run(T94, 6, "failure"),
                    run(BUILD, 5, "failure"),
                    base=base,
                    notes=notes,
                    rows=rows,
                )
            except premises.Stop as stop:
                out = stop
        return out, explain, g

    def test_a_failure_the_base_does_not_have_keeps_the_header_red(self):
        out, explain, g = self.failing({T94: ""})
        self.assertIsInstance(out, premises.Stop)
        self.assertEqual(
            list(out.args),
            [
                f"   {T94}",
                "premise: 1 watched CI job fails at the head (above), not the same on develop and no known "
                "infrastructure: a header above 🔴 needs it passing (a re-run), or a notes line `ci: <job> WHY` for "
                "each that keeps the light with its reason (the tick reads it again after the post), else the header "
                "is 🔴: stop",
            ],
        )
        g.assert_called_once_with(
            f"{self.cfg['paths']['working_dir']}/repo",
            "rev-list",
            "-n",
            str(known_infra.BASE_COMMITS),
            "--first-parent",
            DEV,
        )
        explain.assert_called_once_with(
            self.cfg, {}, 7, SHA, [T94], base=[DEV, "c" * 40], base_name="develop"
        )

    def test_known_infrastructure_or_a_red_header_lets_it_pass(self):
        out, _, _ = self.failing({T94: "signature `cache`"})
        self.assertEqual(
            out,
            [
                "ci scope: 0 coverage items",
                "watched CI jobs failing at the head: 1, 1 known infrastructure",
            ],
        )
        self.assertNotIn("ci_jobs", self.ready)
        out, explain, _ = self.failing(
            {T94: ""}, header="🔴", rows="| N1 | 🔴 | a.py:3 | a wrong result |\n"
        )
        self.assertEqual(out, ["ci scope: 0 coverage items"])
        explain.assert_not_called()  # red for a finding of its own: nothing for the tick

    def test_a_red_header_the_failing_jobs_alone_hold_is_recorded_for_the_tick(self):
        out, explain, _ = self.failing({T94: ""}, header="🔴")
        self.assertEqual(
            out,
            [
                "ci scope: 0 coverage items",
                "ci jobs: the header is 🔴 for 1 failing watched CI job alone: the tick queues the review again once "
                "it passes",
            ],
        )
        self.assertEqual(self.ready["ci_jobs"], {"kept": [], "forced": [T94]})
        out, _, _ = self.failing({T94: "signature `cache`"}, header="🔴")
        self.assertNotIn(
            "ci_jobs", self.ready
        )  # known infrastructure: nothing to wait for
        out, _, _ = self.failing(None, header="🔴")  # not read: the red post stands
        self.assertEqual(out, ["ci scope: 0 coverage items"])

    def test_a_notes_line_keeps_the_light_over_a_failing_job_with_its_reason(self):
        for notes in (
            f"ci: {T94} flaky allocator test, unrelated to the change",
            f"- ci: `{T94}`: flaky allocator test, unrelated to the change",
            f"ci: {T94} \u2014 flaky allocator test, unrelated to the change",
        ):
            with self.subTest(notes=notes):
                out, _, _ = self.failing({T94: ""}, notes=f"other notes\n{notes}\n")
                self.assertEqual(
                    out[-1],
                    f"ci jobs: the light stays above 🔴 over {T94}: flaky allocator test, unrelated to the change",
                )
                self.assertEqual(self.ready["ci_jobs"], {"kept": [T94], "forced": []})
        for notes in (
            f"ci: {T94}",  # no reason
            f"ci: {T94}:  ",
            "ci: Linux / Test gfx94X flaky",  # not the job's full name
            f"{T94} flaky",  # not a ci: line
        ):
            with self.subTest(notes=notes):
                out, _, _ = self.failing({T94: ""}, notes=notes)
                self.assertIsInstance(out, premises.Stop)

    def test_ci_reasons_names_the_longest_job_a_line_starts_with(self):
        short, long = "Test kit", "Test kit (gfx94X)"
        self.assertEqual(
            premises.ci_reasons(f"ci: {long} flaky", [short, long]), {long: "flaky"}
        )
        self.assertEqual(
            premises.ci_reasons(f"ci: {short}: flaky", [short, long]), {short: "flaky"}
        )
        self.assertEqual(premises.ci_reasons(f"ci: {short}x flaky", [short]), {})
        self.assertEqual(premises.ci_reasons("", [short]), {})

    def test_the_watched_jobs_are_builds_and_tests_alike(self):
        self.facts()
        self.cfg["develop_rocke_job_pattern"] = "gfx94X"
        with mock.patch.object(
            premises.gitops, "git", return_value=DEV
        ), mock.patch.object(
            known_infra, "explain", return_value={BUILD: "", T94: "signature `x`"}
        ):
            lines = self.stop(
                "🟡", "🟡", run(T94, 6, "failure"), run(BUILD, 5, "failure")
            )
        self.assertEqual(lines[0], f"   {BUILD}")
        self.assertTrue(lines[-1].startswith("premise: 1 watched CI job fails"))

    def test_a_pr_on_another_base_and_a_failed_read(self):
        out, explain, _ = self.failing(
            {T94: ""},
            base="feature/x",
            git=mock.Mock(side_effect=gitops.GitError("no such commit")),
        )
        self.assertIn(
            "not the same on the base feature/x and no known infrastructure",
            out.args[-1],
        )
        self.assertEqual(
            explain.call_args.kwargs, {"base": [DEV], "base_name": "the base feature/x"}
        )
        out, _, _ = self.failing(None)
        self.assertEqual(
            list(out.args),
            [
                "premise: the check runs at the head were not read again (a GitHub read failed): run the same "
                "`rk post` again in a few minutes: stop"
            ],
        )


class FakeStore:
    def __init__(self, st: dict):
        self.st, self.saved = st, 0

    @contextlib.contextmanager
    def locked(self, wait: bool = False):
        yield

    def load(self) -> dict:
        return self.st

    def save(self, st: dict) -> None:
        self.saved += 1


class TestCiJobsMark(unittest.TestCase):
    """After the post, the jobs the CI premise let it stand over go on the PR's record for the tick (ci_watch)."""

    def store(self, head: str = SHA) -> FakeStore:
        ours = {"head": head, "at": "2026-01-05T10:30:00Z", "verdict": "🟡"}
        return FakeStore({"prs": {"7": {"head": head, "ours": ours}}})

    def test_kept_and_forced_jobs_are_recorded(self):
        store = self.store()
        lines = premises.ci_jobs_mark(
            store, 7, {"sha": SHA, "ci_jobs": {"kept": [T94], "forced": []}}
        )
        self.assertEqual(len(lines), 1)
        self.assertIn(T94, lines[0])
        mark = store.st["prs"]["7"]["ci_after"]
        self.assertEqual(
            (mark["head"], mark["at"], mark["kept"], mark["forced"]),
            (SHA, "2026-01-05T10:30:00Z", [T94], []),
        )
        self.assertEqual(store.saved, 1)

    def test_nothing_without_jobs_or_with_our_review_elsewhere(self):
        store = self.store()
        self.assertEqual(premises.ci_jobs_mark(store, 7, {"sha": SHA}), [])
        store = self.store(head="b" * 40)
        self.assertEqual(
            premises.ci_jobs_mark(
                store, 7, {"sha": SHA, "ci_jobs": {"kept": [], "forced": [T94]}}
            ),
            [],
        )
        self.assertEqual(store.saved, 0)


if __name__ == "__main__":
    unittest.main()
